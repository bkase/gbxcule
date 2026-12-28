"""Use observed trainer versus wild frequencies to price an attempted escape."""

import argparse
import json

import numpy as np

from gbxcule.rl.haunted_spec import (
    HauntedConfig,
    load_checkpoint,
    save_checkpoint,
    tensor_shapes,
)

from . import HERE, ROOT, log
from .bridge import features
from .data import records, unique_obs


def extend(t):
    cfg = HauntedConfig(128, 160, 14, compact=True)
    new = {
        k: np.zeros(shape, dtype=t[k].dtype) for k, shape in tensor_shapes(cfg).items()
    }
    for k, a in t.items():
        new[k][tuple(slice(n) for n in a.shape)] = a
    # The ship separator moves to another channel, sharing its inverse
    # offset with the newly fitted Fight/Run separator.
    new["enc"][103] = new["enc"][113]
    new["enc_scale"][103] = 32512
    new["state_in"][101, 113] = 0
    new["state_in"][101, 103] = 1
    new["state_out"][103, 115] = 1
    new["state_out_scale"][103] = 4096
    new["up"][0, :6, :, 103] = 0
    p, n, k = json.loads((HERE / "cues.json").read_text())["battle"][:3]
    new["enc"][113] = 0
    new["enc"][113, p] = 1
    new["enc"][113, n] = -1
    new["enc"][113, 135 : 135 + k] = -1
    new["router"][0, 13] = new["router"][0, 0]
    new["router"][0, 13, 112] = -1
    new["router"][0, 13, 113] = 1
    return cfg, new


def samples(t, retry=False):
    parts = []

    def add(x, b):
        use = (x[:, 105] == 133) & (x[:, 106] == 136) & np.isin(b, [1, 2])
        parts.append(np.c_[x[use], b[use]].astype("u1"))

    x, s, a, g = np.load(ROOT / "hist.npz").values()
    add(x, s[:, 4])
    for r in records(
        "northLong", "r6stress", "q6eval", "r8eval", "northExtra", "cascadeShift"
    ):
        add(r[:, 8:], r[:, 4])
    for f in sorted(ROOT.glob("p[123]_*.npy")):
        r = np.load(f)
        add(r[:, 8:146], r[:, 4])
    views = np.vstack(parts)

    def code(z):
        return np.ascontiguousarray(z[:, 90:94]).view("<u4").ravel()

    x = unique_obs(views[:, :138])
    seen = code(views)
    wild = views[:, 138] == 1
    rates = {
        k: (wild[seen == k].mean(), int((seen == k).sum())) for k in np.unique(seen)
    }
    # A trainer may own the same species. Leave a nonzero attack
    # probability even when no trainer match has yet been observed.
    chance = np.array(
        [
            (
                0.90
                if rates[k][0] > 0.89
                else 0.64
                if rates[k][0] > 0.55
                else 0.39
                if rates[k][0] > 0.46
                else 0.035
            )
            for k in code(x)
        ]
    )
    rng = np.random.default_rng(124)
    data = []
    for j in range(4):
        z = x.copy()
        z[:, 101:105] = 127
        z[:, 101 + j] = 237
        attack = [1, 6, 4, 6][j]
        leave = [7, 5, 7, 1][j]
        goal = np.zeros((len(z), 8))
        depart = chance if j == 0 else 0.65 + 0.32 * chance
        if retry:
            # First arrival at Run after a directional move is distinct
            # from a denied attempt followed by dismissing the message.
            z[:, 134] = rng.choice([1, 4, 5, 6, 7], len(z))
            if j == 0:
                depart = np.where(
                    z[:, 134] == 4, 0.005, np.where(chance > 0.30, 0.988, 0.018)
                )
            elif j == 1:
                depart = np.full(len(z), 0.99)
            elif j == 2:
                depart = np.full(len(z), 0.018)
            else:
                depart = np.where(z[:, 134] == 1, 0.018, 0.985)
        goal[:, 4 if j == 3 and not retry else attack] = 1 - depart
        goal[:, leave] = depart
        stage = rng.choice([5, 6, 7, 10], len(z), p=[0.70, 0.1, 0.15, 0.05])
        proj = np.empty((len(z), 128), np.float32)
        for i in np.unique(stage):
            proj[stage == i] = features(t, z[stage == i], i, -127)
        data.append(np.column_stack((proj, goal, np.ones(len(z)))).astype("f4"))
    return np.vstack(data)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("name")
    p.add_argument("base")
    args = p.parse_args()
    _, t = load_checkpoint(ROOT / args.base)
    cfg, t = extend(t)
    save_checkpoint(ROOT / args.name, cfg, t)
    a = samples(t)
    np.savez(ROOT / f"{args.name}.npz", d13=a)
    log(
        name=args.name,
        kind="specialist",
        hypothesis=(
            "Conserve PP on frequent wild encounters with a "
            "non-absorbing probability of fighting"
        ),
        base=args.base,
        rows=len(a),
    )
