"""Transfer a failed-flight expert and refit its two gates in a later directory."""

import argparse

import numpy as np

from . import ROOT
from .gpu import experiment
from .model import unpack
from .promotion import clone
from .transfer import fit_gate


def train(args):
    w = dict(np.load(ROOT / f"{args.base}.npz"))
    e = args.expert
    retry = clone(w, e, args.code)
    assert np.array_equal(w["cols"][e], w["cols"][108])
    # Reuse both trained move and dialogue representations. Preserve
    # the new PP centroids and restore the flight cursor and failure text.
    for h, source in [(e, 108), (retry, 179)]:
        for k in ("value", "keys"):
            w[k][h, :4] = w[k][source, :4]
            w[k][h, 62:] = w[k][source, 62:]
    with experiment(
        args.name, "Transfer escape and fit the temporary attack state"
    ) as (lease, result):
        w["gate"][e, 62:] = fit_gate(lease, w["context"][e], unpack(args.code))
        w["gate"][retry, 4:52] = fit_gate(lease, unpack(args.code), w["context"][e])
        w["gate"][retry, 60] = w["gate"][retry, 5]
        w["value"][retry, 10] = w["value"][retry, 4]
        result.update(config=vars(args), sps=8 / lease.total)
        np.savez_compressed(ROOT / f"{args.name}.npz", **w)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("name")
    p.add_argument("base")
    p.add_argument("--code", type=int, default=115)
    p.add_argument("--expert", type=int, default=301)
    train(p.parse_args())
