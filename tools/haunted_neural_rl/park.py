"""Fit last-exit behavior in the Safari Zone on the finite admission budget."""

import argparse

import numpy as np

from . import ROOT
from .gpu import experiment
from .model import unpack
from .promotion import directory, promote
from .replay import address


def train(args):
    w = dict(np.load(ROOT / f"{args.base}.npz"))
    # Retire the false second handoff on the path returning from the clinic.
    original = np.load(ROOT / "zone6.npz")
    negative = address(w, np.load(ROOT / "zone10B.npy")[1469])
    for field in ("gate", "value"):
        w[field][negative] = original[field][negative]
    runs = [np.load(ROOT / f"zone6{n}.npy") for n in "PB"]
    stage = directory(
        w,
        args.size,
        136,
        [(56076, 56699), (56708, 56740)],
        ["zone"],
        [
            (np.arange(56699, 56702), 5),
            (np.arange(56702, 56707), 1),
            (np.arange(56739, 56741), 7),
            (np.arange(56741, 56786), 1),
        ],
        args.seed,
    )
    with experiment(
        args.name, "Learn the paid admission and the path to Gold Teeth"
    ) as (lease, result):
        transfer = promote(w, runs, unpack(136), lease, [546, 293])
        result.update(
            config=vars(args), transfer=transfer, stage=stage, sps=4 / lease.total
        )
        np.savez_compressed(ROOT / f"{args.name}.npz", **w)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("name")
    p.add_argument("base")
    p.add_argument("--seed", type=int, default=571)
    p.add_argument("--size", type=int, default=13)
    train(p.parse_args())
