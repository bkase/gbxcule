"""Imitate a SELECT bag demonstration and learn the road to Fuchsia."""

import argparse

import numpy as np

from . import HERE, ROOT
from .garden import append, balanced
from .gpu import experiment
from .model import unpack
from .promotion import clone, directory
from .replay import address
from .train import prepare
from .transfer import fit_gate


def train(args):
    w = dict(np.load(ROOT / f"{args.base}.npz"))
    r = np.load(ROOT / "south4P.npy")
    demo = np.load(HERE / "demos" / "flute_demo.npz")
    x, a = demo["x"][:17].copy(), demo["a"][:17]
    x[0] = r[1209, 8:146]
    codes = unpack([126, 127, 128, 129])
    stage = np.searchsorted([2, 3], np.arange(len(x)), side="right")
    data = (x, stage, np.eye(8)[a], np.ones(len(x)), np.r_[stage[1:], 3])
    bank, prob, future, details = prepare(data, (1, 1, 1), codes=codes)
    bank["confirm"] = np.zeros((*bank["keys"].shape[:2], 2), "u1")
    n = len(w["keys"])
    for key in ("up", "head", "value", "gate"):
        bank[key] = np.zeros_like(w[key][:3])
    append(w, bank)
    road = directory(
        w,
        args.size,
        129,
        [(49359, 52318)],
        ["cycling"],
        [(np.arange(49760, 49781), 2)],
        args.seed,
    )
    battle = clone(w, 314, 129)
    w["value"][battle, 10] = w["value"][battle, 5]
    entry = address(w, r[1208])
    with experiment(
        args.name, "Train Snorlax interaction and Route 12 through Route 15"
    ) as (lease, result):
        w["gate"][entry] = fit_gate(lease, unpack(124), codes[0])
        for i in range(3):
            basis = dict(np.load(ROOT / ("sharp.npz" if i else "balanced.npz")))
            balanced(w, basis, n + i, prob[i].argmax(1))
            rows = (future[i] == codes[i + 1]).all(1)
            w["gate"][n + i, rows] = fit_gate(lease, codes[i], codes[i + 1])
        result.update(config=vars(args), group=details, road=road, sps=16 / lease.total)
        np.savez_compressed(ROOT / f"{args.name}.npz", **w)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("name")
    p.add_argument("base")
    p.add_argument("--seed", type=int, default=507)
    p.add_argument("--size", type=int, default=19)
    train(p.parse_args())
