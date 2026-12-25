"""Package growth independently of the frozen 85-expert checkpoint."""

import argparse

import numpy as np

from . import CHECKPOINT, ROOT

SHARED = ("initial", "coarse_cols")


def load_memory(checkpoint, *, frontier=True):
    with np.load(checkpoint / "memory.npz") as source:
        w = dict(source)
    for filename in ("extension.npz", "frontier.npz"):
        extra = checkpoint / filename
        if not extra.is_file() or (filename == "frontier.npz" and not frontier):
            break
        with np.load(extra) as delta:
            e, j = delta["address"]
            w["gate"][e, j] = delta["transfer"]
            for key in w:
                if key not in SHARED:
                    w[key] = np.concatenate((w[key], delta[key]))
    return w


def export(name, checkpoint=CHECKPOINT, *, frontier=False):
    if frontier:
        w = load_memory(checkpoint, frontier=False)
    else:
        with np.load(checkpoint / "memory.npz") as source:
            w = dict(source)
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
            checkpoint / ("frontier.npz" if frontier else "extension.npz"),
            address=[e, j],
            transfer=w["gate"][e, j],
            **data,
        )
        for key, value in load_memory(checkpoint, frontier=frontier).items():
            np.testing.assert_array_equal(value, merged[key])


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("name")
    parser.add_argument("--frontier", action="store_true")
    args = parser.parse_args()
    export(args.name, frontier=args.frontier)
