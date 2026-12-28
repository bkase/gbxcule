"""Batched sparse QAT. The deployed actor uses the stock SM83 integer ABI."""

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from gbxcule.rl.haunted_spec import GELU_LUT, load_checkpoint, save_checkpoint
from tools.haunted_coldboot.train import norm, rounded, ste, ternary

from . import ROOT, log
from .model import CFG, N, policy

FAN_IN = 41


class Student(nn.Module):
    lut: torch.Tensor
    mask: torch.Tensor

    def __init__(self):
        super().__init__()
        self.up = nn.Parameter(torch.randn(N, CFG.d_ff, 128) * 0.32)
        self.down = nn.Parameter(torch.randn(N, 7, CFG.d_ff) * 0.4)
        self.us = nn.Parameter(torch.full((N, CFG.d_ff), 0.18))
        self.ds = nn.Parameter(torch.full((N, 7), 0.115))
        self.register_buffer("lut", torch.tensor(GELU_LUT, dtype=torch.float32))
        self.register_buffer("mask", torch.ones_like(self.up))

    @torch.no_grad()
    def prune(self, limit):
        keep = self.up.abs().topk(limit, dim=2).indices
        self.mask.zero_().scatter_(2, keep, 1.0)

    def forward(self, x, hard):
        def project(x, w, s):
            q = rounded(s.clamp(0.01, 0.49) * 256)
            return rounded(
                (x @ ternary(w, hard).transpose(1, 2)) * (q[:, None, :] / 256)
            ).clamp(-127, 127)

        y = project(norm(x), self.up * self.mask, self.us)
        h = ste(F.gelu(y * 8 / 127, approximate="tanh") * (127 / 8), self.lut[y.long()])
        z = project(h, self.down, self.ds)
        left = 120 - self.down.shape[1]
        return norm(
            torch.cat(
                (
                    x[:, :, :left],
                    (x[:, :, left:120] + z).clamp(-127, 127),
                    x[:, :, 120:],
                ),
                2,
            )
        )[:, :, 112:120]

    @torch.no_grad()
    def export(self, t):
        for name, value in (
            ("up", self.up * self.mask),
            ("up_scale", self.us),
            ("down", self.down),
            ("down_scale", self.ds),
        ):
            target = t[name][0, ::-1]
            if name.startswith("down"):
                target = target[:, 120 - self.down.shape[1] : 120]
            q = (
                rounded(value.clamp(0.01, 0.49) * 256)
                if "scale" in name
                else ternary(value, True)
            )
            target[:] = q.cpu().numpy()
        return t


def train(args, lease):
    torch.manual_seed(args.seed)
    with lease.offline():
        t = policy()
        net = Student()
        if args.resume:
            net.load_state_dict(
                torch.load(
                    ROOT / f"{args.resume}.pt", map_location="cpu", weights_only=True
                )
            )
        data = np.load(ROOT / f"{args.data}.npz")
        stages = args.routes or list(range(N))
        batches = [data[f"d{j}"] for j in stages]
        counts = list(map(len, batches))
        print("examples", counts, flush=True)
        cdf = np.ones((len(stages), max(counts)), np.float32)
        for i, b in enumerate(batches):
            s = b[:, -1].astype(float).cumsum()
            cdf[i, : len(s)] = s / s[-1]
        array = np.vstack(batches)[:, :-1].copy()
    rng = torch.Generator(device="cuda").manual_seed(args.seed)
    offsets = torch.tensor(np.r_[0, np.cumsum(counts)[:-1]], device="cuda")[:, None]
    cdf = torch.from_numpy(cdf).cuda()
    array = torch.from_numpy(array).cuda()
    net = net.cuda()
    frozen = {k: v.detach().clone() for k, v in net.named_parameters()}
    keep = [i for i in range(N) if i not in stages]
    lease.tick(True)
    lr = 0.002 if args.resume else 0.01
    opt = torch.optim.AdamW(net.parameters(), lr=lr, fused=True)
    size = 384
    acc = []
    start = lease.seconds
    for i in range(args.updates):
        fraction = i / args.updates
        if not args.resume and (
            (i % 50 == 0 and fraction < 0.81) or i == args.updates - 1
        ):
            net.prune(max(FAN_IN, int(96 - 100 * fraction)))
        hard = args.resume is not None or fraction >= 0.28
        opt.param_groups[0]["lr"] = lr * (
            1 if fraction < 0.75 else 0.25 if fraction < 0.92 else 0.05
        )
        idx = offsets + torch.searchsorted(
            cdf, torch.rand((len(stages), size), generator=rng, device="cuda")
        )
        batch = array[idx]
        x, y = batch[:, :, :128], batch[:, :, 128:]
        full = x.new_zeros((N, size, 128))
        full[stages] = x
        logits = net(full, hard)[stages]
        loss = F.cross_entropy(logits.flatten(0, 1) * 0.19, y.flatten(0, 1))
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        with torch.no_grad():
            net.up.clamp_(-1, 1)
            net.down.clamp_(-1, 1)
            net.us.clamp_(0.025, 0.49)
            net.ds.clamp_(0.02, 0.49)
        if i % 12 == 0:
            lease.tick()
        if i % 500 == 0 or i == args.updates - 1:
            acc = (logits.argmax(2) == y.argmax(2)).float().mean(1).tolist()
            print(i, round(loss.item(), 3), np.round(acc, 3), flush=True)
    with torch.no_grad():
        for k, p in net.named_parameters():
            p[keep] = frozen[k][keep]
    lease.tick(True)
    elapsed = lease.seconds - start
    net.export(t)
    state = {k: v.cpu() for k, v in net.state_dict().items()}
    lease.tick()
    with lease.offline():
        cfg = CFG
        if args.bridge:
            from .bridge import ORDER

            cfg, merged = load_checkpoint(ROOT / args.bridge)
            for stage in stages:
                for k in ("up", "up_scale", "down", "down_scale"):
                    w = t[k][0, N - stage - 1]
                    v = merged[k][0, ORDER[stage]]
                    v[:] = 0
                    v[tuple(slice(n) for n in w.shape)] = w
            t = merged
        save_checkpoint(ROOT / args.name, cfg, t)
        torch.save(state, ROOT / f"{args.name}.pt")
        log(
            name=args.name,
            kind="train",
            hypothesis=(
                "Distill first-arrival values and visible PP "
                "switching under a bounded fan-in"
            ),
            config=vars(args),
            sps=args.updates * len(stages) * size / elapsed,
            peak_hold=lease.longest,
            batch=size,
            hard_match=acc,
            examples=counts,
            nonzeros=(
                np.count_nonzero(t["up"][0], axis=(1, 2))
                + np.count_nonzero(t["down"][0], axis=(1, 2))
            )[::-1].tolist(),
        )
