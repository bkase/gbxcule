"""Transfer escape after the last Rocket and train the Fuchsia gym approach."""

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
    runs = [np.load(ROOT / f"wake3{n}.npy") for n in "PB"]
    # The last trainer has been defeated in both replays. Clone the
    # trained retrieval bank with the original wild encounter readout.
    transfer = address(w, runs[0][2579])
    assert transfer == address(w, runs[1][5145])
    copies = [clone(w, h, 130) for h in range(308, 314)]
    clone(w, 301, 130)
    nurse = clone(w, 141, 131)
    stage = directory(
        w, 8, 132, [(52586, 54766)], ["gym5"], [(np.arange(54204, 54216), 1)], args.seed
    )
    clone(w, 148, 132)
    clone(w, 314, 132)
    with experiment(
        args.name, "Learn the late Tower escape and the Fuchsia handoffs"
    ) as (lease, result):
        w["gate"][transfer] = fit_gate(lease, unpack(121), unpack(130))
        w["gate"][copies[1], w["gate"][309].any(1)] = fit_gate(
            lease, unpack(130), unpack(122)
        )
        e, j = route(w, x[52317:52318], 129)
        w["gate"][e, j] = fit_gate(lease, unpack(129), unpack(131))
        w["gate"][nurse, w["gate"][141].any(1)] = fit_gate(
            lease, unpack(131), unpack(132)
        )
        result.update(
            config=vars(args),
            stage=stage,
            entry=[int(e[0]), int(j[0])],
            sps=16 / lease.total,
        )
        np.savez_compressed(ROOT / f"{args.name}.npz", **w)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("name")
    p.add_argument("base")
    p.add_argument("--seed", type=int, default=530)
    train(p.parse_args())
