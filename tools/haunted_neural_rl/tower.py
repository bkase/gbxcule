"""Fit the return through Celadon and the approach to the tower on real screens."""

import argparse

import numpy as np

from . import ROOT
from .critic import archive
from .garden import route
from .gpu import experiment
from .model import unpack
from .promotion import clone, directory, promote
from .transfer import fit_gate


def train(args):
    w = dict(np.load(ROOT / f"{args.base}.npz"))
    x = archive()[0]
    runs = [np.load(ROOT / f"car6{n}.npy") for n in "PB"]
    first = [np.flatnonzero((r[:, 8:118] == x[43707, :110]).all(1))[0] for r in runs]
    a, b, c, d, f = args.codes
    stages = []
    # The same elevator has a new destination after the second bag reward.
    stages.append(
        directory(
            w,
            6,
            a,
            [(43707, 43841)],
            ["base2"],
            [
                (np.arange(43707, 43717), 2),
                (np.array([43841, 43842, 43843, 43844, 43845]), 1),
            ],
            args.seed,
        )
    )
    stages.append(
        directory(
            w,
            12,
            b,
            [(43859, 44251)],
            ["spirit", "base2"],
            [(np.array([43846, 43855]), 5)],
            args.seed,
        )
    )
    clone(w, 241, b)
    nurse = clone(w, 141, c)
    stages.append(directory(w, 16, d, [(44495, 44751)], ["spirit"], [], args.seed))
    clone(w, 148, d)
    clone(w, 241, d)
    stages.append(
        directory(
            w,
            18,
            f,
            [(44753, 47921)],
            ["spirit"],
            [
                (np.arange(47851, 47861), 1),
                (np.arange(47865, 47886), 1),
                (np.arange(47922, 47973), 1),
            ],
            args.seed,
        )
    )
    clone(w, 241, f)
    with experiment(
        args.name, "Learn the Scope reward, return lift, heal and Tower directories"
    ) as (lease, result):
        transfer = promote(w, runs, unpack(a), lease, first)
        edges = []
        for i, src, dst in [(43845, a, b), (44250, b, c), (44750, d, f)]:
            e, j = route(w, x[i : i + 1], src)
            w["gate"][e, j] = fit_gate(lease, unpack(src), unpack(dst))
            edges.append([int(e[0]), int(j[0])])
        w["gate"][nurse, w["gate"][141].any(1)] = fit_gate(lease, unpack(c), unpack(d))
        result.update(
            config=vars(args),
            trigger=transfer,
            stages=stages,
            edges=edges,
            sps=20 / lease.total,
        )
        np.savez_compressed(ROOT / f"{args.name}.npz", **w)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("name")
    p.add_argument("base")
    p.add_argument("--codes", type=int, nargs=5, default=[110, 111, 112, 113, 114])
    p.add_argument("--seed", type=int, default=406)
    train(p.parse_args())
