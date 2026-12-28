"""Vector quantization and straight-through optimization of sparse experts."""

import argparse

import numpy as np
import torch
from torch.nn import functional as F

from . import ROOT
from .critic import build, dictionary
from .east import curriculum, merge
from .gpu import experiment
from .model import Experts, pack

# Tile grid, compact HUD and first OAM entry. Choose supported coordinates
# from variation within each cluster. No position has a hard-coded meaning.
WIDTH = 113
ROWS = 64
FINE = 70


def cluster(x, mass, size):
    """Weighted farthest-first vector quantization in the categorical basis."""
    centers = [int(mass.argmax())]
    dist = np.full(len(x), x.shape[1] + 1)
    for _ in range(1, size):
        dist = np.minimum(dist, (x != x[centers[-1]]).sum(1))
        centers.append(int((dist * mass**0.15).argmax()))
    return x[centers]


def nearest(x, keys):
    return np.concatenate(
        [
            (u[:, None, :] == keys).sum(-1).argmax(1)
            for u in np.array_split(x, max(1, len(x) // 512))
        ]
    )


def prepare(data, sizes=(14, 8, 6, 6), second=False, codes=None):
    x, ctx, y, weight, future = data
    if codes is None:
        codes = dictionary()
    if second:
        codes = codes.copy()
        codes[:, 0] = 1
    x = x[:, :WIDTH]
    n = len(x)
    coarse_cols = np.linspace(0, WIDTH - 1, 40, dtype="i4")
    groups = []
    for c, size in enumerate(sizes):
        idx = np.flatnonzero(ctx == c)
        z = x[idx][:, coarse_cols]
        seeds = cluster(z, weight[idx], size)
        # Refine by splitting overloaded clusters into distant modes.
        membership = nearest(z, seeds)
        for _ in range(5):
            occupancy = np.bincount(membership, minlength=size)
            big = occupancy.argmax()
            small = occupancy.argmin()
            if occupancy[big] <= ROWS:
                break
            members = z[membership == big]
            seeds[small] = members[(members != seeds[big]).sum(1).argmax()]
            membership = nearest(z, seeds)
        for j, center in enumerate(seeds):
            rows = idx[membership == j]
            if not len(rows):
                continue
            patch = x[rows]
            # Learned dictionary support. Mix coverage with the most
            # discriminative dimensions in each neighborhood.
            entropy = np.array(
                [1.0 - np.square(np.bincount(col) / len(col)).sum() for col in patch.T]
            )
            cols = np.sort(np.argsort(-entropy, kind="stable")[:FINE])
            keys = cluster(patch[:, cols], weight[rows], ROWS)
            win = nearest(patch[:, cols], keys)
            scores = np.zeros((ROWS, 8))
            target = np.zeros((ROWS, len(codes)))
            np.add.at(scores, win, weight[rows, None] * y[rows])
            np.add.at(target, (win, future[rows]), weight[rows])
            target[:, c] += 1e-4
            groups.append(
                (center, codes[c], cols, keys, scores, codes[target.argmax(1)])
            )
    coarse, context, cols, keys, counts, future_bits = map(
        np.stack, zip(*groups, strict=True)
    )
    probs = counts / np.maximum(counts.sum(2, keepdims=True), 1e-8)
    bank = dict(
        coarse_cols=coarse_cols,
        coarse=coarse,
        context=context,
        cols=cols.astype("i4"),
        keys=keys,
        initial=np.array(pack(codes[0])),
    )
    used = int(np.count_nonzero(counts.sum(2)))
    return (
        bank,
        probs.astype("f4"),
        future_bits,
        dict(samples=n, occupied=used, experts=len(groups)),
    )


def optimize(args, bank, probs, future, lease, result):
    torch.default_generator.manual_seed(args.seed)
    model = Experts(*probs.shape[:2])
    opt = torch.optim.Adam(model.parameters(), lr=0.031)
    with lease.slice():
        model.cuda()
        initial = torch.tensor(bank["context"], device="cuda").float()[:, None]
        target = torch.tensor(future, device="cuda").float()
        p = torch.tensor(probs, device="cuda")
    start = lease.total
    updates = 0
    while updates < args.updates:
        with lease.slice():
            while updates < args.updates:
                y, bits = model(initial)
                loss = -(p * F.log_softmax(y * 0.17, dim=-1)).sum(-1).mean()
                loss = loss + ((bits - target) ** 2).mean()
                opt.zero_grad(set_to_none=True)
                loss.backward()
                opt.step()
                updates += 1
                if updates % 8 == 0 and lease.due():
                    break
    elapsed = lease.total - start
    with lease.slice(), torch.no_grad():
        y, bits = model(initial)
        live = p.sum(-1) > 0
        agree = (y.argmax(-1) == p.argmax(-1))[live].float().mean().item()
        errors = int((bits != target).sum().item())
        result.update(
            sps=updates * int(live.sum().item()) / elapsed,
            agreement=agree,
            gate_errors=errors,
        )
        bank.update(model.export())
    if errors:
        raise RuntimeError("Unconsolidated memory bits")


def train(args):
    if args.extend:
        data, nav = curriculum(args)
        bank, probs, future, details = prepare(data, (10, 6, 12, 8), True)
    else:
        data, nav = build(args.rollout)
        bank, probs, future, details = prepare(data)
    hypothesis = "Fit gated experts on empirical returns and replay"
    with experiment(args.name, hypothesis) as (lease, result):
        result.update(**details, states=nav, config=vars(args))
        optimize(args, bank, probs, future, lease, result)
        if args.freeze:
            # Physical isolation: copy every tensor, including keys and gates.
            # Since each context has a 48-point advantage over the others,
            # updates in the remaining contexts cannot reroute these queries.
            old = np.load(ROOT / f"{args.freeze}.npz")
            for key in (
                "keys",
                "context",
                "coarse",
                "cols",
                "value",
                "up",
                "head",
                "gate",
            ):
                bank[key][: args.frozen] = old[key][: args.frozen]
        if args.extend:
            bank = merge(args, bank, lease)
        np.savez_compressed(ROOT / f"{args.name}.npz", **bank)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("name")
    p.add_argument("--rollout", nargs="+", default=["explore"])
    p.add_argument("--updates", type=int, default=360)
    p.add_argument("--freeze")
    p.add_argument("--frozen", type=int, default=14)
    p.add_argument("--extend")
    p.add_argument("--keep")
    p.add_argument("--demonstration", default="elite404")
    p.add_argument("--corrections", nargs="*", default=[])
    p.add_argument("--seed", type=int, default=713)
    train(p.parse_args())
