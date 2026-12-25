"""Fit unused units in the outbound expert on takeover-induced failures."""

import argparse
import time
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from gbxcule.rl.haunted_spec import load_checkpoint, save_checkpoint
from tools.haunted_coldboot.train import norm, ternary

from . import ROOT, log
from .student import features


def fit(x, label):
    """Learn a ternary separating plane, with a margin for the GELU tail."""
    batch = torch.from_numpy(x)
    f = norm(batch)
    pos, neg = f[label], f[~label]
    if not len(pos) or not len(neg):
        raise ValueError("Recovery requires both failures and ordinary play")
    w = torch.nn.Parameter(torch.zeros(128))
    opt = torch.optim.Adam([w], lr=0.035)
    best = None
    for i in range(750):
        opt.zero_grad()
        v = ternary(w, i >= 120)
        lhs, rhs = pos @ v, neg @ v
        loss = F.relu(34 - lhs).mean() + F.relu(28 + rhs).topk(12).values.mean()
        loss = loss + 0.01 * v.abs().sum()
        loss.backward()
        opt.step()
        with torch.no_grad():
            w.clamp_(-1, 1)
            q = w.round()
            hits, misses = pos @ q, neg @ q
            score = min(hits.min().item(), -misses.max().item())
            if best is None or score > best[0]:
                best = (score, q.clone().numpy())
            if score >= 24:
                break
    assert best is not None
    print("margin", best[0], "screens", len(pos), len(neg), flush=True)
    if best[0] < 3:
        raise ValueError("No separation from ordinary play")
    return best


def main():
    p = argparse.ArgumentParser()
    p.add_argument("checkpoint", type=Path)
    p.add_argument("--name", required=True)
    p.add_argument("--data", nargs="+", default=["q3stress", "q3eval"])
    args = p.parse_args()
    torch.set_num_threads(1)
    t0 = time.monotonic()
    cfg, t = load_checkpoint(args.checkpoint)
    traces = [
        np.load(path)
        for name in args.data
        for path in sorted(ROOT.glob(f"{name}_*.npy"))
    ]
    rows = np.vstack(traces)
    rows = rows[rows[:, 7] == 4]
    x = rows[:, 8:].astype(np.uint8)
    # Cluster repeated outdoor A loops with visible player sprite and no
    # dialogue. Suppress the unproductive action to restore exploration.
    uniq, i, counts = np.unique(x, axis=0, return_index=True, return_counts=True)
    loop = (
        (counts >= 500)
        & (rows[i, 4] == 0)
        & (rows[i, 6] == 1)
        & (uniq[:, 110] == 9)
        & (uniq[:, 60] != 124)
    )
    # Include cursor and animation variants of the same static background.
    for view in uniq[loop, :90]:
        loop |= (uniq[:, :90] == view).all(1)
    party = np.isin(uniq[:, 0], [236, 237])
    menu = (uniq[:, [5, 15, 25, 35]] == 124).all(1)
    data = features(t, uniq, -1)
    data[:, 111] = 0
    free = np.flatnonzero(~np.any(t["down"][0, 4], axis=0))
    results = []
    for j, label in enumerate((party, menu, loop)):
        if not label.any():
            continue
        margin, w = fit(data, label)
        ids = free[5 * j : 5 * j + 5]
        assert len(ids) == 5
        t["up"][0, 4, ids] = w
        t["up_scale"][0, 4, ids] = int(256 * min(64, 128 / margin))
        t["down"][0, 4, 113, ids] = -1
        if j != 2:
            t["down"][0, 4, 114, ids] = 1
        results.append(dict(group=j, margin=margin, count=int(label.sum())))
    save_checkpoint(ROOT / args.name, cfg, t)
    log(
        name=args.name,
        hypothesis="Learn to cancel party menus and suppress stalled A loops",
        config=vars(args) | {"checkpoint": str(args.checkpoint)},
        groups=results,
        screens=len(uniq),
        seconds=time.monotonic() - t0,
        optimizer="Adam",
        lr=0.035,
        warmup=120,
        updates_max=750,
    )


if __name__ == "__main__":
    main()
