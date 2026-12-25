"""Distill elite returns from paired GB10 rollouts into isolated combat experts."""

import argparse

import numpy as np
import torch
from torch.nn.functional import log_softmax

from . import ROOT
from .gpu import experiment
from .model import BASE, Experts


def consolidate(args):
    base = dict(np.load(ROOT / f"{args.base}.npz"))
    donor = np.load(ROOT / f"{args.gym}.npz")
    split = args.frozen
    for key in ("keys", "context", "coarse", "cols", "value", "up", "head", "gate"):
        base[key][split:] = donor[key][split:]
    live = np.load(ROOT / f"{args.live}.npz")
    s = live["s"]
    success = (s[:, :, 5].astype(int) & 4) != 0
    # Mean time in the successful absorbing state rewards fast victories.
    # Pair the return across the noise strata before selecting the elite.
    score = success.mean(0).reshape(3, -1).mean(0)
    probs = live["probabilities"][: len(score)]
    selected = score.argsort()[::-1][: args.elite]
    if not score[selected].max():
        raise ValueError("No positive returns")
    teacher = np.average(probs[selected], axis=0, weights=score[selected])
    indices = np.asarray(args.experts) - BASE
    torch.default_generator.manual_seed(args.seed)
    model = Experts(len(indices), base["keys"].shape[1])
    opt = torch.optim.Adam(model.parameters(), lr=0.029)
    hypothesis = "Distill elite Thunder returns into combat experts"
    with experiment(args.name, hypothesis) as (lease, result):
        result.update(
            config=vars(args), wins=int(success.any(0).sum()), target=teacher.tolist()
        )
        with lease.slice():
            model.cuda()
            p = torch.tensor(teacher, dtype=torch.float32, device="cuda")
            h = torch.zeros_like(model.gate)
        start = lease.total
        i = 0
        while i < args.updates:
            with lease.slice():
                while i < args.updates:
                    logits, _ = model(h)
                    loss = -(log_softmax(0.17 * logits, -1) * p).sum(-1).mean()
                    opt.zero_grad(set_to_none=True)
                    loss.backward()
                    opt.step()
                    i += 1
                    if i % 8 == 0 and lease.due():
                        break
        result.update(
            sps=i * len(indices) * model.value.shape[1] / (lease.total - start)
        )
        with lease.slice():
            export = model.export()
        for key in ("value", "up", "head"):
            base[key][indices] = export[key]
        np.savez_compressed(ROOT / f"{args.name}.npz", **base)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("name")
    p.add_argument("--base", default="binary")
    p.add_argument("--gym", default="bag2")
    p.add_argument("--frozen", type=int, default=22)
    p.add_argument("--live", default="fight")
    p.add_argument("--elite", type=int, default=16)
    p.add_argument("--experts", nargs="+", type=int, default=[42, 43, 44, 46])
    p.add_argument("--updates", type=int, default=240)
    p.add_argument("--seed", type=int, default=1337)
    consolidate(p.parse_args())
