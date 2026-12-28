"""Project hard native failures into value embeddings with frozen readouts."""

import argparse

import numpy as np

from . import ROOT, log
from .model import BASE, GAIN


def address(w, r):
    e = int(r[7]) - BASE
    assert e >= 0
    j = (r[8:146][w["cols"][e]] == w["keys"][e]).sum(1).argmax()
    return e, int(j)


def fit(w, e, p, seed):
    # Integer coordinate descent with multiple restarts and an exact
    # fixed-point readout. This never edits a shared expert or its layout.
    value = w["value"][e]
    v = np.random.default_rng(seed).integers(-1, 2, (256, value.shape[1]), dtype="i1")
    ids = np.arange(len(v))
    loss = None
    for _ in range(8):
        for i in range(v.shape[1]):
            variants = np.repeat(v[:, None], 3, axis=1)
            variants[:, :, i] = [-1, 0, 1]
            hidden = (variants @ w["up"][e] >= 0).astype("i2")
            y = (hidden @ w["head"][e]) * (GAIN * 0.17)
            loss = np.log(np.exp(y).sum(-1)) - (y * p).sum(-1)
            v = variants[ids, loss.argmin(1)].copy()
    assert loss is not None
    return v[loss.min(1).argmin()]


def correct(args):
    w = dict(np.load(ROOT / f"{args.base}.npz"))
    replay = np.load(ROOT / f"{args.failed}.npy")
    protected = np.load(ROOT / f"{args.protect}.npy")
    if protected.shape[1] == 152:
        # A branched trajectory stores the expert in column 10.
        protected = np.column_stack(
            (protected[:, :7], protected[:, 10], protected[:, 14:])
        )
    locked = {address(w, r) for r in protected if r[7] >= BASE}
    pairs = {address(w, r) for r in replay[-args.window :]} - locked
    if not pairs:
        raise ValueError("No isolated memory rows for the rejected actions")
    p = np.zeros(8)
    p[[1, 2, 4]] = [0.03, 0.93, 0.04]
    results = []
    for e, j in sorted(pairs):
        w["value"][e, j] = fit(w, e, p, args.seed)
        h = (w["value"][e, j] @ w["up"][e] >= 0).astype("i2")
        results.append([e, j, (GAIN * (h @ w["head"][e])).tolist()])
    np.savez_compressed(ROOT / f"{args.name}.npz", **w)
    log(
        args.name,
        "DAgger on stalled inventory with all successful prefix rows locked",
        locked=len(locked),
        rows=results,
        config=vars(args),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("name")
    p.add_argument("--base", default="elite191")
    p.add_argument("--failed", default="binaryB_hold18")
    p.add_argument("--protect", default="binaryP_hold22")
    p.add_argument("--window", type=int, default=3000)
    p.add_argument("--seed", type=int, default=42)
    correct(p.parse_args())
