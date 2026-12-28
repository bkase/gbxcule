"""Freeze the cold-boot prefix. Distill three additional sparse experts."""

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from gbxcule.rl.haunted_spec import (
    EMBED_GROUPS,
    GELU_LUT,
    HauntedConfig,
    load_checkpoint,
    save_checkpoint,
    tensor_shapes,
)
from tools.haunted_coldboot.train import norm, rounded, ste, ternary

from . import BASE, ROOT, log

CFG = HauntedConfig(128, 160, 6, compact=True)
# Sparse linear discriminants fitted to the return dialogue, successful
# recovery, and badge dialogue vs earlier replay screens. Entries index V2c.
# Frozen scalar embedding + ternary dot + k constant negative input bytes.
CUES = (
    ((0, 1, 11, 60, 70), (43, 53, 54, 80, 99), 2),
    ((33,), (52, 94, 95, 96, 103), 2),
    ((2, 22, 70, 92), (47, 58, 95, 96, 101, 105), 2),
)


def extend():
    _, base = load_checkpoint(BASE)
    out = {
        k: np.zeros(shape, np.uint16 if k.endswith("_scale") else np.int8)
        for k, shape in tensor_shapes(CFG).items()
    }
    for k, v in base.items():
        slices = [slice(0, n) for n in v.shape]
        if k in ("up", "up_scale", "down", "down_scale", "router"):
            slices[1] = slice(3, 6)
        out[k][tuple(slices)] = v
    for j, (positive, negative, k) in enumerate(CUES):
        cell = 120 + j
        out["enc"][cell, list(positive)] = 1
        out["enc"][cell, list(negative)] = -1
        out["enc"][cell, 135 : 135 + k] = -1
        out["enc_scale"][cell] = 32512
        out["state_in"][cell, [107, cell]] = 1
        out["state_in_scale"][cell] = 256
        out["state_out"][cell, cell] = 1
        out["state_out_scale"][cell] = 4096
        # Zero after a write, -127 before. Equal scores choose the most
        # advanced activated expert by the cartridge's first-index tie break.
        out["router"][0, 2 - j, [110, 111]] = 1
        out["router"][0, 2 - j, 120 : cell + 1] = 1
    for i, col in enumerate([95, 96, 97, 98, 100], 123):
        out["enc"][i, col] = 1
        out["enc_scale"][i] = 256
    return out


def features(t, x, e):
    """Encoder at a replay boundary after latching the selected context."""
    v = t["embed"][EMBED_GROUPS, x].astype(np.int32)
    z = v @ t["enc"].astype(np.int32).T
    z = np.clip(z * (t["enc_scale"] // 256), -127, 127)
    z[:, 110:112] = 127
    z[:, 120 : 121 + e] = 127 + z[:, 120 : 121 + e]
    return np.clip(z, -127, 127).astype(np.float32)


class Experts(nn.Module):
    lut: torch.Tensor

    def __init__(self, count=3):
        super().__init__()
        self.up = nn.Parameter(torch.randn(count, 160, 128) * 0.32)
        self.down = nn.Parameter(torch.randn(count, 7, 160) * 0.4)
        self.us = nn.Parameter(torch.full((count, 160), 0.18))
        self.ds = nn.Parameter(torch.full((count, 7), 0.115))
        self.register_buffer("lut", torch.tensor(GELU_LUT, dtype=torch.float32))

    def project(self, x, w, s, hard):
        q = rounded(s.clamp(0.01, 0.5) * 256)
        return rounded(
            (x @ ternary(w, hard).transpose(1, 2)) * (q[:, None, :] / 256)
        ).clamp(-127, 127)

    def forward(self, x, hard):
        y = self.project(norm(x), self.up, self.us, hard)
        h = ste(F.gelu(y * 8 / 127, approximate="tanh") * (127 / 8), self.lut[y.long()])
        z = self.project(h, self.down, self.ds, hard)
        z = (x[:, :, 113:120] + z).clamp(-127, 127)
        return norm(torch.cat((x[:, :, :113], z, x[:, :, 120:]), 2))[:, :, 112:120]

    @torch.no_grad()
    def tensors(self, t, routes=(2, 1, 0)):
        for e, route in enumerate(routes):
            t["up"][0, route] = ternary(self.up[e], True).cpu().numpy()
            t["up_scale"][0, route] = (
                rounded(self.us[e].clamp(0.01, 0.5) * 256).cpu().numpy()
            )
            t["down"][0, route, 113:120] = ternary(self.down[e], True).cpu().numpy()
            t["down_scale"][0, route, 113:120] = (
                rounded(self.ds[e].clamp(0.01, 0.5) * 256).cpu().numpy()
            )
        return t


def prep(t):
    from .critic import history

    x, s, _, _ = history()
    value = np.load(ROOT / "value.npz")
    fight = np.load(ROOT / "arms.npz")
    obs, button, valid = fight["obs"], fight["act"], fight["valid"]
    ids, arm, rewards = fight["ids"], fight["arm"], fight["returns"]
    # Estimate per-context action values from completed stochastic rollouts.
    winners = {}
    for key in np.unique(ids):
        q = [rewards[(ids == key) & (arm == i)].mean() for i in range(4)]
        winners[int(key)] = int(np.argmax(q))
    print("optimal arms", winners, flush=True)
    # Cover advances through dialogue and common modal recoveries.
    box = (x[:, 60] == 124) & (s[:, 4] == 0)
    menu = (x[:, [5, 15, 25, 35]] == 124).all(1)
    misc = x[box | menu]
    target = np.where(menu[box | menu], 2, 1)
    examples = []
    for e, contexts in enumerate(((1047, 2047), (2905, 4559), (12766,))):
        lane = np.zeros(len(ids), bool)
        for key in contexts:
            lane |= (ids == key) & (arm == winners[key])
        use = valid & lane[None, :]
        combat = obs[use]
        actions = button[use]
        cursor = (combat[:, 95:99] == 237).any(1) | (combat[:, 101:105] == 237).any(1)
        focus = (actions != 1) * 4.0 + cursor * 3.0 + 1.0
        vals = value[f"w{e}"]
        data = np.vstack((value[f"x{e}"], combat, misc))
        y = np.r_[value[f"y{e}"], actions, target]
        w = np.r_[
            0.65 * vals / vals.sum(),
            0.27 * focus / focus.sum(),
            np.full(len(misc), 0.08 / len(misc)),
        ]
        examples.append((features(t, data, e), y, w))
    return examples, winners


def update(net, examples, lease, steps, lr, seed, warm):
    rng = torch.Generator(device="cuda").manual_seed(seed)
    match = []
    batches = []
    for x, y, w in examples:
        batches.append(
            (
                torch.tensor(x, device="cuda"),
                torch.tensor(y, dtype=torch.long, device="cuda"),
                torch.tensor(
                    (w / w.sum()).cumsum(), dtype=torch.float32, device="cuda"
                ),
            )
        )
    lease.tick(True)
    opt = torch.optim.AdamW(net.parameters(), lr=lr, fused=True)
    lease.tick(True)
    for step in range(steps):
        hard = step >= warm
        if step == int(0.85 * steps):
            opt.param_groups[0]["lr"] = lr / 6
        opt.zero_grad()
        batch = []
        for x, y, cdf in batches:
            idx = torch.searchsorted(
                cdf, torch.rand(512, device="cuda", generator=rng)
            ).clamp_max(len(x) - 1)
            batch.append((x[idx], y[idx]))
        data, label = (torch.stack(part) for part in zip(*batch, strict=True))
        logits = net(data, hard)
        loss = F.cross_entropy(logits.flatten(0, 1) * 0.21, label.flatten())
        loss.backward()
        opt.step()
        with torch.no_grad():
            net.up.clamp_(-1, 1)
            net.down.clamp_(-1, 1)
            net.us.clamp_(0.025, 0.49)
            net.ds.clamp_(0.02, 0.49)
        if not step % 16:
            lease.tick()
        if not step % 500 or step == steps - 1:
            match = (logits.argmax(2) == label).float().mean(1).tolist()
            print(step, round(loss.detach().item(), 4), match, flush=True)
    lease.tick()
    return match


@torch.enable_grad()
def train(args, lease):
    if args.mode == "eval":
        from .roll import evaluate

        return evaluate(args, lease)
    torch.manual_seed(args.seed)
    with lease.offline():
        t = extend()
        data, winners = prep(t)
        if args.aggregate:
            from .dagger import aggregate

            data = aggregate(t, data, args.aggregate)
        if args.native:
            from .dagger import native_examples

            data = native_examples(
                t, data, args.native, east=args.east, flee=args.flee, rage=args.rage
            )
        if args.conserve:
            from .dagger import conserve

            data = conserve(t, data, args.native)
        if args.refit:
            from .dagger import refit

            data = refit(t, data, args.collisions or args.native)
        if args.rest:
            from .dagger import rest

            data = rest(t, data, detours=args.detours)
        net = Experts()
        if args.resume:
            net.load_state_dict(
                torch.load(
                    ROOT / f"{args.resume}.pt", map_location="cpu", weights_only=True
                )
            )
        frozen = {
            k: v[: 2 if args.east else 1].clone() for k, v in net.named_parameters()
        }
    net = net.cuda()
    lease.tick(True)
    start = lease.seconds
    lr, warm = (0.002, 0.0) if args.resume else (0.009, 0.32)
    match = update(
        net, data, lease, args.updates, lr, args.seed, int(warm * args.updates)
    )
    elapsed = lease.seconds - start
    if args.freeze_first:
        with torch.no_grad():
            for key, param in net.named_parameters():
                param[: len(frozen[key])].copy_(frozen[key])
    net.tensors(t)
    state = {k: v.cpu() for k, v in net.state_dict().items()}
    with lease.offline():
        save_checkpoint(ROOT / args.name, CFG, t)
        torch.save(state, ROOT / f"{args.name}.pt")
        log(
            name=args.name,
            hypothesis="Distill first-arrival Q values and tactical returns",
            seed=args.seed,
            aggregate=args.aggregate,
            updates=args.updates,
            lr=lr,
            native=args.native,
            resume=args.resume,
            freeze_first=args.freeze_first,
            east=args.east,
            flee=args.flee,
            conserve=args.conserve,
            refit=args.refit,
            collisions=args.collisions,
            rest=args.rest,
            rage=args.rage,
            detours=args.detours,
            batch=512,
            optimizer="AdamW",
            warmup=warm,
            hard_match=match,
            arm=winners,
            train_examples_per_second=round(args.updates * 1536 / elapsed),
            peak_hold=lease.longest,
            active_seconds=elapsed,
            nonzeros=np.count_nonzero(t["up"][0], axis=(1, 2)).tolist(),
        )
