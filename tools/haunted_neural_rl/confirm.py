"""Consolidate directory transitions against off-policy false recalls."""

import argparse

import numpy as np

from . import ROOT, log
from .critic import archive
from .model import BASE, recall
from .replay import address


def fit(args):
    w = dict(np.load(ROOT / f"{args.base}.npz"))
    # The first hop uses a compressed screen. When two different commands
    # still alias, select an additional feature from the full observation
    # that minimizes the conditional false-positive rate.
    writes = np.flatnonzero(w["gate"][:, :, 0].any(1))
    e = writes.item()
    active = np.flatnonzero(w["gate"][e].any(1))
    confirmation = np.zeros((*w["keys"].shape[:2], 2), "u1")
    proof = []
    for name in args.protect:
        r = np.load(ROOT / f"{name}.npy")
        proof.extend(
            row for row in r if row[7] == e + BASE and address(w, row)[1] in active
        )
    x = archive()[0][slice(*args.window)]
    prior = w["context"][e]
    x = x[[recall(w, v, prior)[1] == e + BASE for v in x]]
    closest = (x[:, None, w["cols"][e]] == w["keys"][e]).sum(-1).argmax(-1)
    counts = []
    for j in active:
        pos = np.stack([row[8:146] for row in proof if address(w, row)[1] == j])
        neg = x[closest == j]
        support = (pos == pos[0]).all(0) & (pos[0] != 0) & (neg != pos[0]).all(0)
        if not support.any():
            raise ValueError("No separating associative feature")
        col = int(np.flatnonzero(support)[0])
        confirmation[e, j] = [col, pos[0, col]]
        counts.append([int(j), len(pos), len(neg), col])
    w["confirm"] = confirmation
    np.savez_compressed(ROOT / f"{args.name}.npz", **w)
    log(
        args.name,
        "Disambiguate early victory writes with conditional hard negatives",
        config=vars(args),
        expert=e + BASE,
        positives_negatives_feature=counts,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("name")
    parser.add_argument("--base", default="victory")
    parser.add_argument("--window", type=int, nargs=2, default=[27164, 28990])
    parser.add_argument(
        "--protect", nargs="+", default=["victoryB_hold18", "victoryP_hold22"]
    )
    fit(parser.parse_args())
