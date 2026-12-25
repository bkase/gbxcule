"""Hard prune the largest Wave 1 FFNs with on-policy KL calibration."""

import numpy as np
import torch
from torch.nn import functional as F

from gbxcule.rl.haunted_spec import load_checkpoint, save_checkpoint
from tools.haunted_wave1.student import Experts
from tools.haunted_wave1.student import features as old_features

from . import NORTH, ROOT, log
from .data import OLD, records


def examples(t, j):
    _, old = load_checkpoint(NORTH)
    chunks = []

    def add(r, expert):
        rows = r[r[:, 7] == expert, 8:146]
        chunks.append(rows[:25000].astype("u1"))

    for r in records(
        "r8eval",
        "northLong",
        "northExtra",
        "q6eval",
        "cascadeShift",
        "r6stress",
        "q3stress",
    ):
        add(r, j)
    for name in ("p1", "p2", "p3", "p6"):
        for p in sorted(ROOT.glob(name + "_*.npy")):
            add(np.load(p, mmap_mode="r"), j)
    data = np.vstack(chunks)
    _, index, n = np.unique(data.view("V138"), return_index=True, return_counts=True)
    x = data[index]
    y = old_features(old, x, 2 - j)
    y[:, 115] = 0
    if j == 2:
        y[:, 121:123] = old_features(old, x, 0)[:, 121:123]
    stage = 5 - j
    from .model import encode

    z = encode(t, x)
    z[:, 110:112] = 127
    z[:, 120 : 123 - j] += 127
    z[:, 112:114] += 127
    z[:, 114:120] -= 127
    z[:, 105] -= int(t["state_out_scale"][105]) // 32
    z = np.clip(z, -127, 127).astype("f4")
    # Include rare transient screens without drawing almost all samples at
    # permanent failure states. Combat is a separate route after Boulder.
    weights = np.minimum(n, 50) ** 0.48
    if stage == 5:
        weights[(z[:, 114] < 0) | (z[:, 115] < 0)] *= 0.02
    rng = np.random.default_rng(266)
    ix = rng.choice(len(y), 110000, p=weights / weights.sum())
    return np.stack((y[ix], z[ix])).astype("f4")


def train(args, lease):
    extra = None
    with lease.offline():
        cfg, t = load_checkpoint(ROOT / args.bridge)
        init = torch.load(OLD / "q8.pt", map_location="cpu", weights_only=True)
        ids = [0, 2]
        mentor = Experts(2)
        actor = Experts(2)
        params = {k: v[ids] if k != "lut" else v for k, v in init.items()}
        mentor.load_state_dict(params)
        actor.load_state_dict(params)
        data = np.stack([examples(t, j) for j in (2, 0)])
        if args.cave:
            from .cave import solve

            x1, y1, w1 = solve(t)
            ix = np.random.default_rng(887).choice(len(x1), size=32000, p=w1)
            extra = x1[ix], y1[ix]
    x = torch.from_numpy(data).cuda()
    actor.cuda()
    mentor.cuda()
    lease.tick(True)
    with torch.no_grad():
        y = torch.cat(
            [mentor(x[:, 0, i : i + 4096], True) for i in range(0, x.size(2), 4096)],
            dim=1,
        )
        p = F.softmax(y * 0.145, dim=2)
        if extra is not None:
            x[1, 1, :32000] = torch.from_numpy(extra[0]).cuda()
            p[1, :32000] = F.one_hot(torch.tensor(extra[1], device="cuda"), 8).float()
        mask = actor.up.new_ones(actor.up.shape)
        mask[:, :, 112:120] = 0
        mask[0, :, 120] = 0
        mask[1, :, 120:123] = 0
    lease.tick(True)
    rng = torch.Generator(device="cuda").manual_seed(args.seed)
    opt = torch.optim.AdamW(actor.parameters(), lr=0.0015, fused=True)
    start = lease.seconds
    size = 768
    for step in range(args.updates):
        progress = step / args.updates
        if step % 48 == 0 and progress < 0.6:
            frac = min(1, progress * 2)
            with torch.no_grad():
                for j, old in enumerate([8620, 9790]):
                    keep = int(old * (1 - frac) + 7390 * frac)
                    top = (actor.up[j] * mask[j]).abs().flatten().topk(keep).indices
                    mask[j].zero_().flatten().scatter_(0, top, 1.0)
        ids = torch.randint(x.size(2), (size,), device="cuda", generator=rng)
        with torch.no_grad():
            actor.up.mul_(mask)
        logits = actor(x[:, 1, ids], True)
        loss = F.cross_entropy(logits.flatten(0, 1) * 0.145, p[:, ids].flatten(0, 1))
        opt.param_groups[0]["lr"] = 0.0015 * (
            1 if progress < 0.65 else 0.25 if progress < 0.89 else 0.04
        )
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        if step % 12 == 0:
            lease.tick()
        if step % 500 == 0:
            print(
                step,
                loss.item(),
                (logits.argmax(2) == y[:, ids].argmax(2)).float().mean(1).tolist(),
                flush=True,
            )
    lease.tick(True)
    elapsed = lease.seconds - start
    with torch.no_grad():
        actor.up.mul_(mask)
        actual = torch.cat(
            [actor(x[:, 1, i : i + 4096], True) for i in range(0, x.size(2), 4096)],
            dim=1,
        )
        agreement = (actual.argmax(2) == y.argmax(2)).float().mean(1).tolist()
        keep = {k: t[k][0, 2].copy() for k in ("up", "down", "up_scale", "down_scale")}
        actor.tensors(t, (2, 0))
        if args.cave:
            for k, w in keep.items():
                t[k][0, 2] = w
    with lease.offline():
        save_checkpoint(ROOT / args.name, cfg, t)
        log(
            name=args.name,
            kind="distill",
            hypothesis=(
                "Calibrate the two densest FFNs on actual encountered "
                "states after pruning"
            ),
            config=vars(args),
            sps=args.updates * size * 2 / elapsed,
            peak_hold=lease.longest,
            agreement=agreement,
            terms=np.count_nonzero(t["up"][0], axis=(1, 2)).tolist(),
        )
