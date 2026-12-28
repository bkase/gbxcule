"""Learn a temporary binary context from real failed flight observations."""

import argparse

import numpy as np

from . import ROOT
from .gpu import experiment
from .model import BASE, unpack
from .train import nearest
from .transfer import fit_gate


def train(args):
    w = dict(np.load(ROOT / f"{args.base}.npz"))
    src = dict(np.load(ROOT / "evade1.npz"))
    replay = np.load(ROOT / "guide6B.npy")
    window = replay[4800:4820]
    e = int(np.bincount(window[:, 7]).argmax()) - BASE
    sharp = np.load(ROOT / "sharp.npz")
    for k in ("up", "head", "value"):
        w[k][e] = sharp[k][0]
    for k in ("cols", "keys"):
        w[k][e] = src[k][e]
    col = w["cols"][e]
    # Add both halves of the failed escape to the codebook. The four
    # balanced menu directions are supervised by the cursor contrasts.
    before = w["context"][e]
    after = unpack(args.code)
    assert not (w["context"] == after).all(1).any()
    w["keys"][e, -2:] = replay[[4801, 4812], 8:146][:, col]
    old = (src["value"][e] @ src["up"][e] >= 0).astype(int) @ src["head"][e]
    action = old.argmax(1)
    action[:7] = [7, 5, 4, 1, 5, 1, 4]
    action[47:] = 2
    # Fit the discrete values by exact cross-entropy over the trained basis.
    value = sharp["value"][0]
    logits = (value @ w["up"][e] >= 0).astype(int) @ w["head"][e] * 0.51
    best = (logits - np.log(np.exp(logits).sum(1))[:, None]).argmax(0)
    w["value"][e] = value[best[action]]
    branch = {
        k: w[k][e].copy()
        for k in (
            "up",
            "head",
            "value",
            "gate",
            "context",
            "coarse",
            "keys",
            "cols",
            "confirm",
        )
    }
    branch["context"] = after
    action[:4] = [1, 6, 4, 6]
    branch["value"] = value[best[action]]
    with experiment(
        args.name,
        "Fit a temporary attack latch from failed flight text",
    ) as (lease, result):
        enter = fit_gate(lease, before, after)
        leave = fit_gate(lease, after, before)
        w["gate"][e, -2:] = enter
        # Move choice is the end of the intervention. Escaping the party
        # menu is also supervised as a return to the prior context.
        branch["gate"][4:52] = leave
        for k, v in branch.items():
            w[k] = np.concatenate((w[k], v[None]))
        v = replay[replay[:, 7] == e + BASE]
        active = nearest(v[:, 8 + col], w["keys"][e]) >= 62
        result.update(
            config=vars(args),
            sps=8 / lease.total,
            writes=np.bincount(v[active, 4]).tolist(),
            expert=e + BASE,
        )
        np.savez_compressed(ROOT / f"{args.name}.npz", **w)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("name")
    p.add_argument("base")
    p.add_argument("--code", type=int, default=63)
    train(p.parse_args())
