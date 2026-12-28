"""Fit a protected badge transfer and an approach to the Safari Zone."""

import argparse

import numpy as np

from . import ROOT
from .gpu import experiment
from .model import unpack
from .promotion import directory, promote


def train(args):
    w = dict(np.load(ROOT / f"{args.base}.npz"))
    runs = [np.load(ROOT / f"soul6{n}.npy") for n in "PB"]
    code = 133
    stage = directory(
        w,
        args.size,
        code,
        [(54766, 55968), (55970, 56076)],
        ["zone"],
        [(np.arange(54766, 54769), 2), (np.arange(56028, 56057, 2), 1)],
        args.seed,
    )
    with experiment(
        args.name, "Fit the Soul Badge transfer and Safari admission from observations"
    ) as (lease, result):
        transfer = promote(w, runs, unpack(code), lease, badge=16)
        result.update(
            config=vars(args), transfer=transfer, stage=stage, sps=4 / lease.total
        )
        np.savez_compressed(ROOT / f"{args.name}.npz", **w)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("name")
    p.add_argument("base")
    p.add_argument("--seed", type=int, default=541)
    p.add_argument("--size", type=int, default=9)
    train(p.parse_args())
