"""Fit a second move fallback from the exhausted Ember replay."""

import argparse

import numpy as np

from . import ROOT, log
from .model import BASE
from .replay import address, fit


def train(args):
    w = dict(np.load(ROOT / f"{args.base}.npz"))
    r = np.load(ROOT / "retry4P.npy")
    e, move = address(w, r[-1])
    retry, _ = address(w, r[618])
    # Learn the two-glyph support by contrasting adjacent PP readings.
    q = np.load(ROOT / "cave3.npz")
    pp = q["cols"][70, :2]
    col = w["cols"][e]
    observed = r[(r[:, 7] == e + BASE) | (r[:, 7] == retry + BASE)]
    idx = (observed[:, 8 + col][:, None] == w["keys"][e]).sum(2).argmax(1)
    moves = observed[idx == move, 8:146]
    pairs = np.unique(moves[:, pp], axis=0)
    # Only additional one-digit examples sharing a glyph with empty
    # need centroids. Preserve the rest of the learned cursor codebook.
    empty = moves[-1, pp]
    pairs = pairs[(pairs == empty).any(1)]
    after = w["gate"][e, -1].copy()
    leave = w["gate"][retry, move].copy()
    for h in [e, retry]:
        w["value"][h, 4] = fit(w, h, np.eye(8)[1 if h == retry else 5], args.seed)
        for j, pair in enumerate(pairs, 32):
            target = moves[-1].copy()
            target[pp] = pair
            w["keys"][h, j] = target[col]
            exhausted = np.array_equal(pair, empty)
            w["value"][h, j] = fit(w, h, np.eye(8)[4 if exhausted else 1], args.seed)
            w["gate"][h, j] = (
                (after if h == e else 0) if exhausted else (0 if h == e else leave)
            )
    np.savez_compressed(ROOT / f"{args.name}.npz", **w)
    log(
        args.name,
        "Fit a temporary Bide fallback for exhausted Ember",
        config=vars(args),
        support=pp.tolist(),
        pairs=pairs.tolist(),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("name")
    p.add_argument("base")
    p.add_argument("--seed", type=int, default=42)
    train(p.parse_args())
