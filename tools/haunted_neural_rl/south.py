"""Fit the return to Lavender's clinic and the approach to Snorlax."""

import argparse

import numpy as np

from . import ROOT
from .critic import archive
from .garden import route
from .gpu import experiment
from .model import unpack
from .promotion import clone, directory
from .replay import address
from .transfer import fit_gate


def train(args):
    w = dict(np.load(ROOT / f"{args.base}.npz"))
    x = archive()[0]
    runs = [np.load(ROOT / f"fuji2{n}.npy") for n in "PB"]
    first = [480, 5457]
    a, b, c = 122, 123, 124
    stages = []
    stages.append(
        directory(
            w,
            3,
            a,
            [(47999, 48046)],
            ["spirit"],
            [(np.arange(47975, 47998), 2)],
            args.seed,
        )
    )
    nurse = clone(w, 141, b)
    stages.append(directory(w, 9, c, [(48232, 49359)], ["cycling"], [], args.seed))
    clone(w, 148, c)
    clone(w, 314, c)
    with experiment(
        args.name,
        "Teach the departure after receiving the flute and the southbound path",
    ) as (lease, result):
        transfer = address(w, runs[0][first[0]])
        assert transfer == address(w, runs[1][first[1]])
        w["gate"][transfer] = fit_gate(lease, unpack(121), unpack(a))
        e, j = route(w, x[48045:48046], a)
        w["gate"][e, j] = fit_gate(lease, unpack(a), unpack(b))
        w["gate"][nurse, w["gate"][141].any(1)] = fit_gate(lease, unpack(b), unpack(c))
        result.update(
            config=vars(args), transfer=transfer, stages=stages, sps=12 / lease.total
        )
        np.savez_compressed(ROOT / f"{args.name}.npz", **w)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("name")
    p.add_argument("base")
    p.add_argument("--seed", type=int, default=486)
    train(p.parse_args())
