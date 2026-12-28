"""Distill a second Fuchsia heal and fit the new exits to protect poisoned runs."""

import argparse

import numpy as np

from . import ROOT
from .critic import archive
from .garden import append, balanced
from .gpu import experiment
from .model import unpack
from .replay import address, fit
from .train import prepare
from .transfer import fit_gate


def train(args):
    w = dict(np.load(ROOT / f"{args.base}.npz"))
    r = np.load(ROOT / "soul6P.npy")
    z = np.load(ROOT / "zone6P.npy")
    e, j = address(w, z[349])
    rows = np.r_[785:836, 787, 786, 785]
    stage = (
        np.arange(len(rows)) >= int(np.flatnonzero(r[rows, 158] == 132)[0]) + 1
    ).astype(int)
    labels = np.r_[stage[1:], 2]
    a = r[rows, 6].copy()
    a[-3:] = [5, 5, 7]
    x = r[rows, 8:146].astype("u1")
    x[-1] = x[0] = z[350, 8:146]
    codes = unpack([134, 135, 133])
    # Include both interrupted approaches. A release can skip the entire
    # street segment or move the player away from the counter.
    r2 = np.load(ROOT / "zone7B.npy")
    r3 = np.load(ROOT / "zone7P.npy")
    y = np.r_[r2[104:105, 8:146], z[351:355, 8:146], r3[364:365, 8:146]]
    x0, s0, *_ = archive()
    subset = np.arange(52318, 52586)
    corridor = subset[
        (np.rint(255 * s0[subset, 2]) == 3) & (np.rint(255 * s0[subset, 1]) > 3)
    ]
    y = np.vstack([y, x0[corridor]])
    m = len(y)
    x = np.vstack((x, y)).astype("u1")
    a = np.r_[a, np.full(m, 6)]
    stage = np.r_[stage, np.zeros(m, int)]
    labels = np.r_[labels, np.zeros(m, int)]
    data = (x, stage, np.eye(8)[a], np.ones(len(x)), labels)
    bank, prob, future, details = prepare(data, (1, 1), codes=codes)
    n = len(w["keys"])
    for key in ("up", "head", "value", "gate", "confirm"):
        bank[key] = np.zeros_like(w[key][:2])
    append(w, bank)
    with experiment(
        args.name, "Recover poison HP using the second Fuchsia clinic visit"
    ) as (lease, result):
        w["gate"][e, j] = fit_gate(lease, unpack(133), codes[0])
        other = address(w, r2[104])
        w["gate"][other] = w["gate"][e, j]
        w["value"][other] = fit(w, other[0], np.eye(8)[6], args.seed)
        for i in range(2):
            balanced(w, dict(np.load(ROOT / "sharp.npz")), n + i, prob[i].argmax(1))
            mask = (future[i] == codes[i + 1]).all(1)
            assert mask.any()
            w["gate"][n + i, mask] = fit_gate(lease, codes[i], codes[i + 1])
        result.update(config=vars(args), group=details, sps=12 / lease.total)
        np.savez_compressed(ROOT / f"{args.name}.npz", **w)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("name")
    p.add_argument("base")
    p.add_argument("--seed", type=int, default=453)
    train(p.parse_args())
