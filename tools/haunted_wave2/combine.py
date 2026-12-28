"""Assemble independently trained banks before linking, never while playing."""

import argparse

import numpy as np

from gbxcule.rl.haunted_spec import load_checkpoint, save_checkpoint

from . import ROOT, log
from .model import CFG, N, policy


def combine(name, sources):
    t = policy()
    seen = set()
    for src in sources:
        model, lo, hi = src.split(",")
        cfg, weights = load_checkpoint(ROOT / model)
        assert cfg == CFG
        for stage in range(int(lo), int(hi) + 1):
            route = N - stage - 1
            for k in ("up", "up_scale", "down", "down_scale"):
                t[k][0, route] = weights[k][0, route]
            seen.add(stage)
    assert seen == set(range(N))
    save_checkpoint(ROOT / name, CFG, t)
    log(
        name=name,
        kind="combine",
        hypothesis=(
            "Retain successful earlier experts while updating the downstream policy"
        ),
        sources=sources,
        active_trits=np.count_nonzero(t["up"][0], axis=(1, 2)).tolist(),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("name")
    p.add_argument("sources", nargs="+")
    args = p.parse_args()
    combine(args.name, args.sources)
