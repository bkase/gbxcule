"""Fit a margin-separated transfer key on post-badge native replays."""

import argparse

import numpy as np

from tools.haunted_wave1.critic import Value, location

from . import ROOT
from .anchor import anchors, memory
from .critic import archive, unique
from .garden import append, balanced, route
from .gpu import experiment
from .growth import walks
from .model import BASE, unpack
from .replay import fit
from .train import prepare
from .transfer import fit_gate


def promote(w, runs, goal, lease, first=None, badge=8):
    # Mine shared positive views during the first follow-up dialogue.
    if first is None:
        first = [np.flatnonzero(r[:, 146] & badge)[0] for r in runs]
        windows = [r[i + 1 : i + 15] for i, r in zip(first, runs, strict=True)]
    else:
        windows = [r[i : i + 1] for i, r in zip(first, runs, strict=True)]
    e = int(np.bincount(np.vstack(windows)[:, 7]).argmax()) - BASE
    cols = w["cols"][e]
    neg = np.vstack(
        [r[:i][r[:i, 7] == e + BASE, 8:146] for r, i in zip(runs, first, strict=True)]
    )[:, cols]
    v = [z[z[:, 7] == e + BASE, 8:146][:, cols] for z in windows]
    both = v[0][(v[0][:, None] == v[1]).all(2).any(1)]
    old = w["keys"][e]
    prior = (neg[:, None] == old).sum(-1)
    used = np.unique(prior.argmax(1))
    slot = int(np.setdiff1d(np.arange(len(old)), used)[-1])
    threshold = prior.max(1)
    positive_margin = len(cols) - (both[:, None] == old).sum(-1).max(1)
    negative_margin = (neg[:, None] == both).sum(-1) - threshold[:, None]
    best = int(np.argmax(positive_margin - negative_margin.max(0)))
    key = both[best].copy()
    # Penalize features shared by the hardest negatives until no earlier
    # screen can activate the write. Use unseen categories as dropouts.
    cost = negative_margin[:, best]
    for _ in range(70):
        if cost.max() < 0:
            break
        matches = neg == key
        j = int((np.exp(cost / 3) @ matches).argmax())
        key[j] = np.setdiff1d(np.arange(256), np.r_[neg[:, j], both[:, j]])[0]
        cost -= matches[:, j]
    assert (
        cost.max() < 0 and (key == both[best]).sum() > (both[best] == old).sum(-1).max()
    )
    w["keys"][e, slot] = key
    w["gate"][e, slot] = fit_gate(lease, w["context"][e], goal)
    chosen = (old == both[best]).sum(1).argmax()
    assert chosen == slot
    w["value"][e, slot] = w["value"][e, prior.argmax(1)[-1]]
    return [e, slot, len(neg), int(cost.max())]


def clone(w, source, code):
    fields = (
        "up",
        "head",
        "value",
        "gate",
        "keys",
        "coarse",
        "context",
        "cols",
        "confirm",
    )
    bank = {k: w[k][source : source + 1].copy() for k in fields}
    bank["context"][0] = unpack(code)
    bank["gate"].fill(0)
    append(w, bank)
    return len(w["context"]) - 1


def directory(w, size, code, slices, walk, replays, seed):
    x, s, a, _ = archive()
    k = location(s)
    i, t = [
        np.concatenate(series)
        for series in zip(*(anchors(k, a, lo, hi) for lo, hi in slices), strict=True)
    ]
    obs, edges = walks(walk)
    pos = k[i]
    value = Value(
        np.vstack(
            (edges, np.column_stack([pos, np.ones_like(pos), np.full_like(pos, -1)]))
        ),
        -1,
    )
    action = value.labels(edges[:, 0]).argmax(1)
    r = np.flatnonzero(action >= 4)
    r = r[unique(obs[r, :90])]
    dialog = x[i].copy()
    dialog[:, 60:110] = np.load(ROOT / "retry3P.npy")[-1, 68:118]
    screens = np.vstack((x[i], obs[r], dialog, *[x[idx] for idx, _ in replays])).astype(
        "u1"
    )
    act = np.concatenate(
        [
            t,
            action[r],
            np.full(len(i), 2),
            *[np.full(len(idx), y) for idx, y in replays],
        ]
    )
    mass = np.repeat(
        [10000, 1, 15, 10000],
        [len(i), len(r), len(i), sum(len(idx) for idx, _ in replays)],
    )
    ctx = np.zeros(len(screens), int)
    bank, _, _, _ = prepare(
        (screens, ctx, np.eye(8)[act], mass, ctx), (size,), codes=unpack([code])
    )
    n = len(bank["keys"])
    for name in ("up", "head", "gate", "value", "confirm"):
        bank[name] = np.zeros_like(w[name][:n])
    append(w, bank)
    sharp = dict(np.load(ROOT / "sharp.npz"))
    changed, hits = memory(w, code, screens, act, mass, [], seed, sharp)
    return [n, hits, int((mass >= 1000).sum()), len(changed)]


def build(args):
    w = dict(np.load(ROOT / f"{args.base}.npz"))
    runs = [np.load(ROOT / f"garden5{n}.npy") for n in "PB"]
    x = archive()[0]
    a, b, c, d = args.codes
    # Learn a fourth Cut transfer in its own code to preserve the three
    # earlier return destinations and their instruction timings.
    cut = clone(w, 200, a)
    indices = np.r_[40609, 40623, 40288, 40322, 40289, 40315:40322, 40610:40618]
    inputs = x[indices, :110]
    entropy = np.sum(inputs[1:] != inputs[:-1], 0)
    contrast = (
        (inputs[0] != inputs[1]) | (inputs[2] != inputs[3]) | (inputs[4] != inputs[5])
    )
    cols = np.sort(np.argsort(-(contrast * 1000 + entropy), kind="stable")[:70])
    w["cols"][cut] = cols
    w["keys"][cut] = np.resize(inputs[:, cols], (64, 70))
    target = np.ones(64, int)
    target[:5] = [3, 4, 3, 6, 5]
    balanced(w, dict(np.load(ROOT / "balanced.npz")), cut, target)
    # Recovery views after a takeover and the first step beyond a tree
    # both belong to the departure directory, even if Cut got interrupted.
    exits = np.vstack(
        (
            np.load(ROOT / "key2P.npy")[46, 8:146],
            np.load(ROOT / "key2B.npy")[7899, 8:146],
            x[40624],
        )
    )
    w["keys"][cut, 61:] = exits[:, cols]
    for i, action in enumerate([6, 6, 4], 61):
        w["value"][cut, i] = fit(w, cut, np.eye(8)[action], args.seed)
    # The post-gym agent must leave after receiving the reward. Keep its
    # dialogue embeddings separate from the earlier approach and battle.
    s1 = directory(
        w, 9, b, [(40237, 40698)], ["corner"], [(np.arange(40608, 40610), 4)], args.seed
    )
    clinic = clone(w, 141, c)
    s2 = directory(
        w,
        14,
        d,
        [(40878, 41142), (41350, 42314)],
        ["corner", "base1"],
        [
            (np.array([41142, 41143, 41144, 41145]), 1),
            (np.array([41327, 41329]), 4),
            (np.array([41332, 41335, 41337]), 1),
            (np.arange(42306, 42314), 1),
        ],
        args.seed,
    )
    heal = clone(w, 148, d)
    combat = clone(w, 108, d)
    # Train the move switch on the previously consolidated menu keys.
    actions = (
        (w["value"][combat] @ w["up"][combat] >= 0).astype(int) @ w["head"][combat]
    ).argmax(1)
    actions[:4] = [1, 6, 4, 6]
    balanced(w, dict(np.load(ROOT / "sharp.npz")), combat, actions)
    with experiment(
        args.name,
        "Isolate post-Rainbow dialogue and fit return, recovery and hideout approaches",
    ) as (lease, result):
        trigger = promote(w, runs, unpack(b), lease)
        connect = []
        for t, dst in [(40288, a), (40609, a), (40697, c)]:
            e, j = route(w, x[t : t + 1], b)
            w["gate"][e, j] = fit_gate(lease, unpack(b), unpack(dst))
            connect.append([int(e[0]), int(j[0])])
        w["gate"][cut, [1, 3, 61, 62, 63]] = fit_gate(lease, unpack(a), unpack(b))
        w["gate"][clinic, w["gate"][141].any(1)] = fit_gate(lease, unpack(c), unpack(d))
        result.update(
            config=vars(args),
            trigger=trigger,
            connect=connect,
            approaches=[s1, s2],
            heal=heal,
            combat=combat,
            sps=20 / lease.total,
        )
        np.savez_compressed(ROOT / f"{args.name}.npz", **w)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("name")
    p.add_argument("base")
    p.add_argument("--seed", type=int, default=607)
    p.add_argument("--codes", type=int, nargs=4, default=[194, 222, 86, 191])
    build(p.parse_args())
