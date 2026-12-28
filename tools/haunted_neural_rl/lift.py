"""Transfer on observed Lift Key acquisition and fit the second hideout directory."""

import argparse

import numpy as np

from . import ROOT
from .critic import archive
from .gpu import experiment
from .model import unpack
from .promotion import clone, directory, promote


def build(args):
    w = dict(np.load(ROOT / f"{args.base}.npz"))
    x = archive()[0]
    runs = [np.load(ROOT / f"key13{n}.npy") for n in "PB"]
    # Find the first matching frames for the independently observed
    # change to bag contents. Take the static screen as the target.
    first = [np.flatnonzero((r[:, 8:118] == x[42314, :110]).all(1))[0] for r in runs]
    c = args.code
    stats = directory(
        w,
        13,
        c,
        [(42314, 43707)],
        ["base2"],
        [
            (np.arange(42314, 42321), 2),
            (np.arange(43488, 43489), 5),
            (np.arange(43499, 43505), 1),
            (np.arange(43699, 43706), 7),
            (np.arange(43706, 43710), 1),
        ],
        args.seed,
    )
    combat = clone(w, 227, c)
    with experiment(
        args.name, "Train isolated Lift Key reward and post-acquisition exit"
    ) as (lease, result):
        trigger = promote(w, runs, unpack(c), lease, first)
        result.update(
            config=vars(args),
            trigger=trigger,
            stats=stats,
            combat=combat,
            sps=4 / lease.total,
        )
        np.savez_compressed(ROOT / f"{args.name}.npz", **w)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("name")
    p.add_argument("base")
    p.add_argument("--seed", type=int, default=607)
    p.add_argument("--code", type=int, default=197)
    build(p.parse_args())
