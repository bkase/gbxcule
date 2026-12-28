"""Supervise flight from native wild encounters with a fitted opponent projection."""

import argparse

import numpy as np

from . import ROOT
from .gpu import experiment
from .train import nearest, optimize


def train(args):
    w = dict(np.load(ROOT / f"{args.base}.npz"))
    e = args.expert - 14
    runs = np.vstack([np.load(ROOT / f"{n}.npy") for n in args.traces])
    b = runs[(runs[:, 7] == args.expert) & np.isin(runs[:, 4], [1, 2])]
    menu = nearest(b[:, 8 + w["cols"][e]], w["keys"][e]) == 0
    examples = b[menu, 8:146].astype("u1")
    labels = b[menu, 4] - 1
    quality = []
    for col in examples[:, :110].T:
        counts = np.zeros((256, 2))
        np.add.at(counts, (col, labels), 1)
        quality.append(counts.max(1).sum())
    support = np.argsort(quality)[-args.dim :]
    features, order, count = np.unique(
        examples[:, support], axis=0, return_index=True, return_counts=True
    )
    chosen = np.argsort(-count)[: args.limit]
    # Remove trailing Cut combinations duplicating the nonempty class.
    # Keep both single-zero controls so a non-zero digit always wins ties.
    prev = w["keys"][e].copy()
    cols = w["cols"][e].copy()
    pp = w["cols"][70, :2]
    digits = np.array([np.flatnonzero(cols == i)[0] for i in pp])
    keep = np.ones(64, bool)
    product = prev[7:47][:, digits]
    empty = product == product[0]
    keep[7:47] = empty.any(1)
    retained = np.flatnonzero(keep)[1:]
    # Train flight logits on clusters, mixing in a small mass on fighting
    # to avoid infinite retries when a trainer matches a wild prototype.
    n = len(chosen)
    assert n + len(retained) <= 64
    keys = np.vstack((np.repeat(prev[:1], n, axis=0), prev[retained]))
    target = np.zeros((64, 8), "f4")
    predictions = []
    for j, idx in enumerate(chosen):
        trainer = labels[(examples[:, support] == features[idx]).all(1)].mean()
        fly = (1 - trainer) * args.escape + trainer * 0.015
        target[j, [1, 7]] = [1 - fly, fly]
        predictions.append([int(count[idx]), float(trainer)])
    # Additional opponent information competes only between the fitted
    # rows. The three other menu directions use repeated cursor features.
    replace = np.arange(len(support))
    cols[replace] = support
    keys[:, replace] = features[chosen[0]]
    keys[:n, replace] = features[chosen]
    for i, j in enumerate(retained, n):
        if j == 1:
            target[i, 5] = 1
        elif j == 2:
            target[i, 4] = 1
        elif j == 3:
            target[i, [1, 6]] = [0.72, 0.28]
        elif j in (4, 7):
            target[i, 5] = 1
        elif j == 6:
            target[i, 4] = 1
        elif j < 47:
            target[i, 1] = 1
        elif j < 52:
            target[i, 2] = 1
        else:
            target[i, [1, 2]] = [0.36, 0.64]
    target[len(keys) :] = target[-1 if len(keys) == 64 else len(keys) - 1]
    w["keys"][e] = np.resize(keys, (64, 70))
    w["cols"][e] = cols
    bank = {"context": w["context"][e : e + 1]}
    with experiment(
        args.name, "Flight on wild encounters with a learned opponent projection"
    ) as (lease, result):
        result.update(config=vars(args), support=support.tolist(), clusters=predictions)
        optimize(
            args,
            bank,
            target[None],
            np.tile(w["context"][e], (1, 64, 1)),
            lease,
            result,
        )
        for k in ("value", "up", "head"):
            w[k][e] = bank[k][0]
        np.savez_compressed(ROOT / f"{args.name}.npz", **w)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("name")
    p.add_argument("base")
    p.add_argument(
        "--traces",
        nargs="+",
        default=["guide2P", "guide2B", "guide3P", "guide3B", "evade1P", "evade1B"],
    )
    p.add_argument("--dim", type=int, default=4)
    p.add_argument("--expert", type=int, default=122)
    p.add_argument("--limit", type=int, default=25)
    p.add_argument("--seed", type=int, default=617)
    p.add_argument("--escape", type=float, default=0.98)
    p.add_argument("--updates", type=int, default=460)
    train(p.parse_args())
