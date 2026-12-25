"""Learn to return the Gold Teeth after the Safari Zone expires."""

import argparse

import numpy as np

from . import ROOT
from .gpu import experiment
from .model import unpack
from .promotion import directory, promote


def train(args):
    w = dict(np.load(ROOT / f"{args.base}.npz"))
    runs = [np.load(ROOT / f"park5{n}.npy") for n in "PB"]
    stage = directory(
        w,
        args.size,
        138,
        [(56869, 57048)],
        ["zone"],
        [
            (np.arange(56871, 56876), 2),
            (np.arange(57048, 57056), 7),
            (np.arange(57056, 57099), 1),
        ],
        args.seed,
    )
    with experiment(args.name, "Fit return dialogue and the warden handoff") as (
        lease,
        result,
    ):
        transfer = promote(w, runs, unpack(138), lease, [2090, 1579])
        result.update(
            config=vars(args), transfer=transfer, stage=stage, sps=4 / lease.total
        )
        np.savez_compressed(ROOT / f"{args.name}.npz", **w)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("name")
    p.add_argument("base")
    p.add_argument("--seed", type=int, default=571)
    p.add_argument("--size", type=int, default=10)
    train(p.parse_args())
