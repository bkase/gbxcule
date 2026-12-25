"""Fit short-return recovery policies around successful demonstration windows."""

import argparse

import numpy as np

from tools.haunted_wave1.critic import Value, location

from . import ROOT, log
from .critic import archive, unique
from .growth import walks
from .model import GAIN
from .train import cluster, nearest


def anchors(k, a, lo, goal):
    # Last-exit imitation suppresses moves in unsuccessful detours. Derive
    # labels from real displacement, including motion that ends on release.
    tail = {k[t]: t for t in range(lo, goal)}
    ids = []
    actions = []
    delta = [-1, 1, -256, 256]
    i = lo
    while i < goal:
        i = tail[k[i]]
        step = k[i + 1] - k[i]
        if k[i] >> 16 != k[i + 1] >> 16:
            act = a[i]
        elif step in delta:
            act = delta.index(step) + 4
        else:
            act = 0
        if act >= 4:
            ids.append(i)
            actions.append(act)
        i += 1
    return np.array(ids), np.array(actions)


def memory(w, code, obs, act, mass, exclude, seed, basis):
    # Fine prototypes are fit within the original learned routing cells.
    candidates = np.flatnonzero((w["context"] @ (1 << np.arange(16))) == code)
    # Equal tokens leave routing invariant to sprite phase on approach.
    w["coarse"][np.ix_(candidates, w["coarse_cols"] >= 110)] = 0
    expert = candidates[nearest(obs[:, w["coarse_cols"]], w["coarse"][candidates])]
    rng = np.random.default_rng(seed)
    changed = []
    for e in np.unique(expert):
        if e in exclude or w["gate"][e].any():
            continue
        rows = np.flatnonzero(expert == e)
        if not np.any(mass[rows] >= 10):
            continue
        order = rows[np.argsort(-mass[rows], kind="stable")]
        u = obs[order, :135]
        # Fit feature support by the number of different labels separated,
        # upweighting conflicts on the demonstration manifold.
        major = u[mass[order] >= 10]
        labels = act[order][mass[order] >= 10]
        freq = np.array(
            [1 - (np.bincount(c) / len(u) @ (np.bincount(c) / len(u))) for c in u.T]
        )
        cols = []
        if len(major) > 1:
            diff = (major[None] != major[:, None]).reshape(-1, 135)
            weight = (labels[None] != labels[:, None]).ravel().astype("f4")
            for _ in range(32):
                score = weight @ diff + freq * 0.01
                score[cols] = -1
                i = score.argmax()
                cols.append(i)
                weight *= np.where(diff[:, i], 0.05, 1)
        cols = np.sort(
            np.array((cols + [int(t) for t in np.argsort(-freq) if t not in cols])[:70])
        )
        w["cols"][e] = cols
        inp = u[:, cols]
        keys = cluster(inp, mass[order], 64)
        w["keys"][e] = keys
        j = nearest(inp, keys)
        counts = np.zeros((64, 8))
        np.add.at(counts, (j, act[order]), mass[order])
        good = counts.sum(1) > 0
        # Integer codebook search against a frozen ternary 24x32x8 readout.
        if basis:
            for name in ("up", "head", "value"):
                w[name][e] = basis[name][0]
        values = np.vstack([w["value"][e], rng.integers(-1, 2, (4096, 24), dtype="i1")])
        y = (values @ w["up"][e] >= 0).astype("i2") @ w["head"][e] * (GAIN * 0.17)
        logp = y - np.log(np.exp(y).sum(1, keepdims=True))
        win = (counts[good] @ logp.T).argmax(1)
        w["value"][e, good] = values[win]
        changed.append(int(e))
    chosen = w["cols"][expert]
    rows = (
        (np.take_along_axis(obs, chosen, axis=1)[:, None] == w["keys"][expert])
        .sum(2)
        .argmax(1)
    )
    y = (w["value"][expert, rows, None] @ w["up"][expert] >= 0).astype(int) @ w["head"][
        expert
    ]
    return changed, int((y[mass >= 1000, 0].argmax(1) == act[mass >= 1000]).sum())


def fit(args):
    w = dict(np.load(ROOT / f"{args.base}.npz"))
    x, s, a, _ = archive()
    k = location(s)
    lo, hi = args.window
    ids, labels = anchors(k, a, lo, hi)
    if args.end:
        ids = np.r_[ids, hi]
        labels = np.r_[labels, args.end]
    obs, steps = walks(args.walks)
    keys = k[ids]
    # Return to *any* rewarded demonstration state. Do not accidentally
    # treat a staircase observed in the opposite direction as a shortcut.
    exits = np.column_stack((keys, np.ones(len(keys), int), np.full(len(keys), -1)))
    value = Value(np.vstack((steps, exits)), -1)
    action = value.labels(steps[:, 0]).argmax(1)
    mapping = dict(zip(keys, labels, strict=True))
    action = np.array(
        [mapping.get(p, b) for p, b in zip(steps[:, 0], action, strict=True)]
    )
    rows = np.flatnonzero(action >= 4)
    rows = rows[unique(obs[rows, :90])]
    v, t = obs[rows], action[rows]
    # Supervise dialogue interruptions with an overlay sampled from actual
    # failed interactions. Only use training views. Never read a game map.
    failures = np.vstack([np.load(ROOT / f"{d}.npy")[-1, 8:146] for d in args.dialogue])
    dialog = x[ids].copy()
    dialog[:, 60:110] = failures[np.arange(len(ids)) % len(failures), 60:110]
    screens = np.vstack((x[ids], v, dialog)).astype("u1")
    buttons = np.r_[labels, t, np.full(len(ids), 2)]
    mass = np.r_[np.full(len(ids), 10000), np.ones(len(v)), np.full(len(ids), 15)]
    changed, hits = memory(
        w,
        args.code,
        screens,
        buttons,
        mass,
        args.exclude,
        args.seed,
        dict(np.load(ROOT / f"{args.basis}.npz")) if args.basis else None,
    )
    np.savez_compressed(ROOT / f"{args.name}.npz", **w)
    log(
        args.name,
        "Last-exit imitation with fitted return to observed demonstration states",
        config=vars(args),
        changed=changed,
        hits=hits,
        total=len(ids),
        recoveries=len(v),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("name")
    p.add_argument("base")
    p.add_argument("--code", type=int, default=137)
    p.add_argument("--walks", nargs="+", default=["field", "rock_walk", "west"])
    p.add_argument("--window", type=int, nargs=2, default=[31802, 35764])
    p.add_argument("--dialogue", nargs="+", default=["cave2P", "cave1P"])
    p.add_argument("--end", type=int, default=4)
    p.add_argument("--exclude", nargs="*", type=int, default=[108])
    p.add_argument("--basis")
    p.add_argument("--seed", type=int, default=817)
    fit(p.parse_args())
