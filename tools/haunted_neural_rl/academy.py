"""Fit a complete action repertoire and a reusable latch command dictionary."""

import argparse

import numpy as np
import torch

from . import ROOT
from .gpu import experiment
from .model import LATCHES, trits, update
from .train import optimize


def learn(args):
    bank = {"context": np.zeros((1, LATCHES), "i1")}
    labels = np.tile(np.eye(8), (8, 1))
    with experiment(
        args.name,
        "Ternary QAT on balanced action labels and four binary latch transfers",
    ) as (lease, result):
        optimize(
            args, bank, labels[None], np.zeros((1, 64, LATCHES), "i1"), lease, result
        )
        with lease.slice():
            initial = torch.tensor([0.0, 0.0, 1.0, 1.0], device="cuda")[:, None].expand(
                4, LATCHES
            )
            target = initial[[0, 2, 1, 3]]
            weights = torch.zeros_like(initial, requires_grad=True)
            for _ in range(4):
                loss = (update(initial, trits(weights)) - target).square().sum()
                weights = weights - 0.1 * torch.autograd.grad(loss, weights)[0]
            assert torch.equal(update(initial, trits(weights)), target)
            bank["commands"] = trits(weights.detach()).cpu().numpy().astype("i1")
        result.update(config=vars(args))
    np.savez_compressed(ROOT / f"{args.name}.npz", **bank)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("name")
    p.add_argument("--updates", type=int, default=440)
    p.add_argument("--seed", type=int, default=123)
    learn(p.parse_args())
