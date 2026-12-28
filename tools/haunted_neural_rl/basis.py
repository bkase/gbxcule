"""Quantization-aware pre-training for a reusable action repertoire."""

import argparse

import numpy as np

from . import ROOT
from .gpu import experiment
from .train import optimize

if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("name")
    p.add_argument("--seed", type=int, default=511)
    p.add_argument("--updates", type=int, default=320)
    p.add_argument("--sharp", action="store_true")
    args = p.parse_args()
    # Balanced vertices and a grid of two-action mixtures. A local expert
    # trained on few classes otherwise cannot express some corrections.
    targets = np.tile(np.eye(8), (8, 1))
    for i in range(8):
        for j in range(8):
            if i != j:
                targets[8 * i + j, i] = 0.5
                targets[8 * i + j, j] = 0.5
    targets[:8] = np.eye(8)
    targets[8:16] = np.eye(8)
    if args.sharp:
        targets = np.eye(8)[np.resize(np.array([1, 2, 4, 5, 6, 7]), 64)]
    with experiment(
        args.name, "Balance all action logits before embedding recovery labels"
    ) as (lease, result):
        bank = {"context": np.zeros((1, 16), "i1")}
        optimize(
            args,
            bank,
            targets[None].astype("f4"),
            np.zeros((1, 64, 16), "i1"),
            lease,
            result,
        )
        result.update(config=vars(args))
        np.savez_compressed(ROOT / f"{args.name}.npz", **bank)
