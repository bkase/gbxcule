"""Separate high-frequency movement and the visually distinct PP box."""

import numpy as np

from gbxcule.rl.haunted_spec import (
    HauntedConfig,
    load_checkpoint,
    save_checkpoint,
    tensor_shapes,
)

from . import ROOT, log
from .bridge import features
from .data import records, unique_obs


def widen(t):
    cfg = HauntedConfig(128, 160, 13, compact=True)
    new = {
        k: np.zeros(shape, dtype=t[k].dtype) for k, shape in tensor_shapes(cfg).items()
    }
    for k, a in t.items():
        new[k][tuple(slice(n) for n in a.shape)] = a
    # A separating hyperplane fitted to all four cursors. Fires at the
    # PP box, then clears on the next observation. This is not a latch.
    new["enc"][114] = 0
    new["enc"][114, [33, 50, 62, 70, 72]] = -1
    new["enc"][114, 135:137] = 1
    new["router"][0, 12] = new["router"][0, 0]
    new["router"][0, 12, [112, 114]] = -1
    return cfg, new


def samples(t):
    parts = []

    def add(x):
        use = (x[:, 62] == 124) & (x[:, 72] == 124) & (x[:, 95:99] == 237).any(1)
        parts.append(x[use])

    add(np.load(ROOT / "hist.npz")["x"])
    for r in records("northLong", "r6stress", "q6eval", "r8eval", "northExtra"):
        add(r[:, 8:].astype(np.uint8))
    for n in ("riverLive", "lakeLive"):
        add(np.load(ROOT / f"{n}.npz")["obs"].reshape(-1, 138)[::4])
    x = unique_obs(np.vstack(parts))
    rng = np.random.default_rng(124)
    data = []
    for j in range(4):
        pos = x[(x[:, 100] != 227) | (j < 3)]
        if j == 2:
            pos = pos[pos[:, 73] != 227]
        z = pos[rng.integers(len(pos), size=45000)].copy()
        z[:, 95:99] = 127
        z[:, 95 + j] = 237
        # Pair zero with its hard negatives (10, 20, 30, 40 and one digit).
        pp = rng.integers(0, 41, size=len(z))
        pp[:8000] = 0
        pp[8000:16000] = rng.integers(1, 5, 8000) * 10
        z[:, 94] = np.where(pp < 10, 127, 246 + pp // 10)
        z[:, 53] = 246 + pp % 10
        fire = z[:, 73] == 132
        plant = (z[:, 73] == 139) & (z[:, 100] == 149)
        use = np.where(
            plant,
            j == 3,
            ((j == 0) & (z[:, 63] != 145)) | ((j == 2) & (fire | (z[:, 73] == 130))),
        )
        # Fallback if the only strong move has no PP. Use Bide or Rage,
        # with some exploration on status moves for Struggle.
        backup = np.where(
            (j == 0) & (z[:, 63] == 129),
            0.25,
            np.where((j == 0) & (z[:, 63] == 145), 0.04, 0.018),
        )
        # Rage consumes just one PP to start a sequence. Prefer it when
        # Ember is unreliable, and spend status PP when trapped.
        use |= (j == 0) & (z[:, 63] == 145)
        backup = np.where(plant, backup, 0.12)
        if j == 0:
            use &= ~((z[:, 100] == 227) & fire)
            backup = np.where(fire & (z[:, 100] == 227), 0.10, backup)
        accept = np.where(pp > 0, np.where(use, 0.9995, backup), 0.0)
        goal = np.zeros((len(z), 8))
        goal[:, 1] = accept
        goal[:, 5] = 1 - accept
        stage = rng.choice(
            [3, 4, 5, 6, 7, 10], len(z), p=[0.1, 0.1, 0.42, 0.12, 0.19, 0.07]
        )
        proj = np.empty((len(z), 128), np.float32)
        for i in np.unique(stage):
            proj[stage == i] = features(t, z[stage == i], i, -127)
        proj[stage == 3, 121] = -127
        proj[stage < 5, 122] = -127
        data.append(
            np.column_stack((proj, goal, np.where(pp == 0, 6.0, 1.0))).astype("f4")
        )
    return np.vstack(data)


if __name__ == "__main__":
    import argparse

    p = argparse.ArgumentParser()
    p.add_argument("name")
    p.add_argument("base")
    args = p.parse_args()
    _, t = load_checkpoint(ROOT / args.base)
    cfg, t = widen(t)
    save_checkpoint(ROOT / args.name, cfg, t)
    a = samples(t)
    np.savez(ROOT / f"{args.name}.npz", d12=a)
    log(
        name=args.name,
        kind="specialist",
        hypothesis=(
            "Separate a learned PP-box detector from progression "
            "and fit the tens and units together"
        ),
        base=args.base,
        rows=len(a),
    )
