"""Aggregate rejected decisions into the new directories by integer fitting."""

import argparse

import numpy as np

from . import ROOT, log
from .model import BASE, GAIN
from .replay import address, fit


def correct(args):
    w = dict(np.load(ROOT / f"{args.base}.npz"))
    changes = []
    seen = set()
    for label in args.targets:
        demo, idx, choices = label.split("/")
        r = np.load(ROOT / f"{demo}.npy", mmap_mode="r")
        row = r[int(idx)]
        e, j = address(w, row)
        if choices.startswith("+"):
            # Replay aggregation. Allocate a free centroid, protecting earlier
            # observations in the rollout and every learned transfer.
            choices = choices[1:]
            pool = r[r[:, 7] == e + BASE, 8:146][:, w["cols"][e]]
            used = (pool[:, None] == w["keys"][e]).sum(-1).argmax(-1)
            dist = (row[8:146][w["cols"][e]] == w["keys"][e]).sum(1)
            if dist[j] < len(w["cols"][e]):
                free = np.flatnonzero(
                    ~(np.isin(np.arange(len(dist)), used) | w["gate"][e].any(-1))
                )
                free = [i for i in free if (e, i) not in seen]
                j = int(free[-1])
                w["keys"][e, j] = row[8:146][w["cols"][e]]
        if e < args.frozen or w["gate"][e, j].any():
            raise ValueError(f"Frozen or switching expert {e} row {j}")
        if (e, j) in seen:
            continue
        seen.add((e, j))
        before = r[:, 7] == e + BASE
        earlier = r[: int(idx)][before[: int(idx)]]
        count = (
            int(
                (
                    (earlier[:, 8:146][:, None, w["cols"][e]] == w["keys"][e])
                    .sum(-1)
                    .argmax(-1)
                    == j
                ).sum()
            )
            if len(earlier)
            else 0
        )
        p = np.bincount([".ABSUDLR".index(i) for i in choices], minlength=8) / len(
            choices
        )
        w["value"][e, j] = fit(w, e, p, args.seed)
        h = (w["value"][e, j] @ w["up"][e] >= 0).astype("i2")
        changes.append([e, j, count, (h @ w["head"][e] * GAIN).tolist()])
    np.savez_compressed(ROOT / f"{args.name}.npz", **w)
    log(
        args.name,
        "Fit replay corrections with original experts locked",
        config=vars(args),
        rows=changes,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("name")
    parser.add_argument("base")
    parser.add_argument("targets", nargs="+")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--frozen", type=int, default=71)
    correct(parser.parse_args())
