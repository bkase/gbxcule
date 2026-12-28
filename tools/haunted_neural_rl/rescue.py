"""Train the compulsory encounter, the rescue and the return to the house."""

import argparse

import numpy as np

from . import ROOT
from .critic import archive
from .garden import route
from .gpu import experiment
from .model import unpack
from .promotion import clone, directory
from .transfer import fit_gate


def train(args):
    w = dict(np.load(ROOT / f"{args.base}.npz"))
    x = archive()[0]
    stage = directory(
        w,
        6,
        args.code,
        [(46859, 47921), (47922, 47943)],
        ["spirit"],
        [
            (np.arange(47851, 47861), 1),
            (np.arange(47870, 47920, 3), 2),
            (np.arange(47943, 47955), 1),
            (np.arange(47955, 47995, 3), 2),
        ],
        args.seed,
    )
    e = clone(w, 301, args.code)
    # Replace flight with the learned attack values for mandatory battles.
    w["value"][e, :4] = w["value"][302, :4]
    w["value"][e, 10] = w["value"][302, 10]
    w["value"][e, 62:] = w["value"][e, 61]
    h, j = route(w, x[46956:46957], 114)
    with experiment(
        args.name, "Fit a mandatory battle and the rescue demonstrations"
    ) as (lease, result):
        w["gate"][h, j] = fit_gate(lease, unpack(114), unpack(args.code))
        result.update(config=vars(args), stage=stage, sps=4 / lease.total)
        np.savez_compressed(ROOT / f"{args.name}.npz", **w)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("name")
    p.add_argument("base")
    p.add_argument("--code", type=int, default=121)
    p.add_argument("--seed", type=int, default=475)
    train(p.parse_args())
