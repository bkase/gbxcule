"""Package growth independently of the frozen 85-expert checkpoint."""

import argparse

import numpy as np

from . import CHECKPOINT, ROOT

SHARED = ("initial", "coarse_cols")
DELTAS = ("extension.npz", "frontier.npz", "league.npz")


def load_memory(checkpoint, *, frontier=True, league=True):
    count = 1 + int(frontier) + int(frontier and league)
    return _load(checkpoint, DELTAS[:count])


def _load(checkpoint, deltas):
    with np.load(checkpoint / "memory.npz") as source:
        w = dict(source)
    for filename in deltas:
        extra = checkpoint / filename
        if not extra.is_file():
            break
        with np.load(extra) as delta:
            e, j = delta["address"]
            w["gate"][e, j] = delta["transfer"]
            for key in w:
                if key not in SHARED:
                    w[key] = np.concatenate((w[key], delta[key]))
    return w


def export(name, checkpoint=CHECKPOINT, *, frontier=False, league=False):
    stage = 2 if league else int(frontier)
    w = _load(checkpoint, DELTAS[:stage])
    n = len(w["context"])
    with np.load(ROOT / f"{name}.npz") as merged:
        different = (merged["gate"][:n] != w["gate"]).any(-1)
        ((e, j),) = np.argwhere(different)
        w["gate"][e, j] = merged["gate"][e, j]
        data = {}
        for key, base in w.items():
            full = merged[key]
            np.testing.assert_array_equal(base, full if key in SHARED else full[:n])
            if key not in SHARED:
                data[key] = full[n:]
        np.savez_compressed(
            checkpoint / DELTAS[stage],
            address=[e, j],
            transfer=w["gate"][e, j],
            **data,
        )
        for key, value in _load(checkpoint, DELTAS[: stage + 1]).items():
            np.testing.assert_array_equal(value, merged[key])


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("name")
    target = parser.add_mutually_exclusive_group()
    target.add_argument("--frontier", action="store_true")
    target.add_argument("--league", action="store_true")
    args = parser.parse_args()
    export(args.name, frontier=args.frontier, league=args.league)
