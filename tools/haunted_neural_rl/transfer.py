"""Consolidate a successful interaction without moving other attractors."""

import argparse

import numpy as np
import torch

from . import ROOT
from .gpu import experiment
from .model import BASE, trits, update
from .replay import address


def fit_gate(lease, before, after):
    with lease.slice():
        h = torch.tensor(before, device="cuda").float()
        y = torch.tensor(after, device="cuda").float()
        weights = torch.zeros_like(y, requires_grad=True)
        for _ in range(4):
            error = ((update(h, trits(weights)) - y) ** 2).sum()
            grad = torch.autograd.grad(error, weights)[0]
            weights = weights - 0.1 * grad
        assert torch.equal(update(h, trits(weights)), y)
        return trits(weights.detach()).cpu().numpy()


def transfer(args):
    w = dict(np.load(ROOT / f"{args.base}.npz"))
    trajectory = np.load(ROOT / f"{args.demo}.npy")
    if args.protect:
        # Native timelines include the state of the badge register for
        # offline supervision. No such signal enters the deployed actor.
        win = np.flatnonzero((trajectory[:, 146] & 4) != 0)[0]
        protect = np.load(ROOT / f"{args.protect}.npy")
        locked = {address(w, r) for r in protect if r[7] >= BASE}
        lo, hi = win, len(trajectory)
        pairs = [address(w, r) if r[7] >= BASE else None for r in trajectory]
    else:
        locked = set()
        lo, hi = args.window
        pairs = []
        for r in trajectory[:hi]:
            e = r[10] - BASE
            if e < 0:
                pairs.append(None)
            else:
                j = (w["keys"][e] == r[14:][w["cols"][e]]).sum(1).argmax()
                pairs.append((int(e), int(j)))
    active = (
        {pair for pair in pairs[lo:] if pair is not None} - set(pairs[:lo]) - locked
    )
    if not active:
        raise ValueError("All candidate writes would affect earlier states")
    groups = sorted(np.unique(w["context"], axis=0, return_index=True)[1])
    with experiment(
        args.name, "STE write consolidation on isolated successful interactions"
    ) as (lease, result):
        for pair in active:
            i, j = pair
            w["gate"][i, j] = fit_gate(
                lease, w["context"][i], w["context"][groups[args.goal]]
            )
        result.update(
            sps=4 * len(active) / lease.total, config=vars(args), changed=sorted(active)
        )
        np.savez_compressed(ROOT / f"{args.name}.npz", **w)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("name")
    p.add_argument("--demo", default="east2")
    p.add_argument("--base", default="east2")
    p.add_argument("--window", type=int, nargs=2, default=[3626, 3629])
    p.add_argument("--protect")
    p.add_argument("--goal", type=int, default=5)
    transfer(p.parse_args())
