"""DAgger projection of interactions observed after the second crossing."""

import argparse

import numpy as np

from . import ROOT, log
from .replay import address, fit


def relabel(args):
    w = dict(np.load(ROOT / f"{args.base}.npz"))
    r = np.load(ROOT / f"{args.demo}.npy")
    samples = np.column_stack((r[:, :7], r[:, 10], r[:, 14:]))
    locked = {address(w, row) for row in samples[: args.start] if row[7] >= 14}
    changes = []
    # Repeated menus have identical critic state even when the selected
    # item changes. Train a retry distribution on the negative returns.
    for label in args.labels:
        i, kind = label.split("/")
        e, j = address(w, samples[int(i)])
        if (e, j) in locked:
            continue
        p = np.zeros(8)
        target = {
            "dismiss": {1: 0.015, 2: 0.985},
            "retry": {1: 0.36, 2: 0.08, 4: 0.25, 5: 0.31},
            "face": {3: 0.20, 5: 0.80},
            "attack": {0: 0.05, 1: 0.84, 2: 0.04, 4: 0.07},
        }[kind]
        for button, value in target.items():
            p[button] = value
        w["value"][e, j] = fit(w, e, p, args.seed)
        h = (w["value"][e, j] @ w["up"][e] >= 0).astype("i2")
        changes.append([e, j, (h @ w["head"][e] * 3).tolist()])
    np.savez_compressed(ROOT / f"{args.name}.npz", **w)
    log(
        args.name,
        "Retry stalled menu commands after the Underground Path",
        config=vars(args),
        changes=changes,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("name")
    p.add_argument("--base", default="east4")
    p.add_argument("--demo", default="east4")
    p.add_argument("--start", type=int, default=4519)
    p.add_argument("--seed", type=int, default=713)
    p.add_argument("labels", nargs="+")
    relabel(p.parse_args())
