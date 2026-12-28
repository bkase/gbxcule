"""Learn to conserve Safari Balls from cursor and wild-encounter contrasts."""

import argparse

import numpy as np

from . import HERE, ROOT, log
from .garden import balanced
from .promotion import clone
from .train import cluster


def train(args):
    w = dict(np.load(ROOT / f"{args.base}.npz"))
    r = np.load(ROOT / "park2P.npy")
    demo = np.load(HERE / "demos" / "park_demo.npz")
    x, a = demo["x"][:3], demo["a"][:3]
    e = clone(w, 301, 136)
    cols = np.flatnonzero((x[1:, :110] != x[0, :110]).any(0))
    assert len(cols) == 2
    col = np.r_[np.arange(60, 110), np.resize(cols, 20)]
    w["coarse"][e] = r[693, 8 + w["coarse_cols"]]
    w["cols"][e] = col
    pos = x[:, col]
    z = r[r[:, 4] == 1, 8:146][:, col]
    z = z[(z[:, None] != pos).sum(2).min(1) > 6]
    neg = cluster(z, np.ones(len(z)), 64 - len(pos))
    w["keys"][e] = np.vstack((pos, neg))
    balanced(w, dict(np.load(ROOT / "sharp.npz")), e, np.r_[a, np.full(len(neg), 2)])
    np.savez_compressed(ROOT / f"{args.name}.npz", **w)
    log(
        args.name,
        "Learn escape on a Safari menu from a three-action SELECT demonstration",
        config=vars(args),
        support=cols.tolist(),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("name")
    p.add_argument("base")
    train(p.parse_args())
