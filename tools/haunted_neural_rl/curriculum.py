"""Consolidate archive and GB10 trajectories into isolated learned directories.

Location, map transitions and manually selected demonstration windows are
offline supervision only. There are no game-state tests in the actor.
"""

from functools import lru_cache

import numpy as np

from tools.haunted_wave1.critic import Value, location

from . import ROOT, log
from .anchor import anchors
from .critic import archive, unique
from .garden import append, route
from .growth import walks
from .model import unpack
from .promotion import clone
from .train import cluster, nearest

BUTTONS = ".ABSUDLR"


@lru_cache(None)
def corpus():
    x, s, a, _ = archive()
    return x, location(s), a


@lru_cache(None)
def dictionary():
    with np.load(ROOT / "focus.npz") as src:
        d = dict(src)
    val = d["value"][0]
    y = (val @ d["up"][0] >= 0).astype(int) @ d["head"][0] * 0.51
    win = (y - np.log(np.exp(y).sum(1, keepdims=True))).argmax(0)
    assert np.array_equal(y[win].argmax(1), np.arange(8))
    return d, val[win]


def write(w, where, dest):
    e, j = where
    before = w["context"][e]
    target = unpack(dest)
    w["gate"][e, j] = dictionary()[0]["commands"][2 * before + target, np.arange(16)]


def train(w, code, obs, labels, mass, size):
    obs = np.asarray(obs, dtype="u1")
    labels = np.asarray(labels, dtype=int)
    mass = np.asarray(mass, dtype=float)
    cols = w["coarse_cols"]
    coarse = obs[:, cols].copy()
    coarse[:, cols >= 110] = 0
    seeds = cluster(coarse, mass, size)
    best = nearest(coarse, seeds)
    # Give heavily loaded neighborhoods their own center.
    for _ in range(8):
        count = np.bincount(best[mass >= 100], minlength=len(seeds))
        if count.max() <= 52 or len(seeds) >= 39:
            break
        group = np.flatnonzero((best == count.argmax()) & (mass >= 100))
        d = (coarse[group] != seeds[count.argmax()]).sum(1)
        if not d.max():
            break
        seeds = np.vstack([seeds, coarse[group[d.argmax()]]])
        best = nearest(coarse, seeds)
    basis, values = dictionary()
    n = len(seeds)
    bank = {
        key: np.zeros_like(w[key][:n])
        for key in ("gate", "keys", "value", "confirm", "cols")
    }
    bank.update(context=unpack(np.full(n, code)), coarse=seeds)
    for key in ("up", "head"):
        bank[key] = np.repeat(basis[key], n, axis=0)
    for e in range(n):
        ids = np.flatnonzero(best == e)
        if not len(ids):
            continue
        z = obs[ids, :110]
        y = labels[ids]
        wt = mass[ids]
        # Select coordinates for variation, then for between-class separation.
        ent = np.array(
            [
                1 - (np.bincount(col) / len(z)) @ (np.bincount(col) / len(z))
                for col in z.T
            ]
        )
        top = np.flatnonzero(wt >= 100)
        support = []
        if len(top) > 1:
            diff = (z[top, None] != z[None, top]).reshape(-1, 110)
            cost = (y[top, None] != y[None, top]).astype(float).ravel()
            for _ in range(18):
                score = cost @ diff + ent / 1000
                score[support] = -1
                j = int(score.argmax())
                cost *= np.where(diff[:, j], 0.1, 1)
                support.append(j)
        chosen = np.sort(
            (support + [i for i in np.argsort(-ent) if i not in support])[:70]
        )
        bank["cols"][e] = chosen
        patch = z[:, chosen]
        keys = cluster(patch, wt, 64)
        bank["keys"][e] = keys
        counts = np.zeros((64, 8))
        np.add.at(counts, (nearest(patch, keys), y), wt)
        bank["value"][e] = values[counts.argmax(1)]
    start = len(w["keys"])
    append(w, bank)
    sel = mass >= 100
    e, j = route(w, obs[sel], code)
    correct = (w["value"][e, j] == values[labels[sel]]).all(1)
    log(
        f"directory_{code}",
        "Fit last-exit labels, screen corrections and discounted live recoveries",
        experts=n,
        start=start,
        samples=len(obs),
        primary=len(correct),
        correct=int(correct.sum()),
    )
    return start


def stage(w, code, slices, size, walk=(), examples=(), combat=(), dialogue=True):
    x, k, a = corpus()
    idx, labels = [
        np.concatenate(col)
        for col in zip(*(anchors(k, a, lo, hi) for lo, hi in slices), strict=True)
    ]
    samples = [x[idx]]
    buttons = [labels]
    weights = [np.full(len(idx), 10000)]
    if walk:
        screens, edges = walks(walk)
        pos = k[idx]
        exits = np.column_stack([pos, np.ones_like(pos), np.full_like(pos, -1)])
        value = Value(np.vstack([edges, exits]), -1)
        act = value.labels(edges[:, 0]).argmax(1)
        good = np.flatnonzero(act >= 4)
        keep = good[unique(screens[good, :90])]
        samples.append(screens[keep])
        buttons.append(act[keep])
        weights.append(np.ones(len(keep)))
    if dialogue:
        text = x[idx].copy()
        # A real dialogue overlay from the earlier warden interaction.
        text[:, 60:110] = np.load(ROOT / "compactP_hold22.npy", mmap_mode="r")[
            78166, 68:118
        ]
        samples.append(text)
        buttons.append(np.full(len(text), 2))
        weights.append(np.full(len(text), 15))
    for source, label in examples:
        z = x[np.atleast_1d(source)] if np.ndim(source) < 2 else source
        samples.append(z)
        buttons.append(
            np.full(len(z), BUTTONS.index(label)) if isinstance(label, str) else label
        )
        weights.append(np.full(len(z), 100000))
    start = train(
        w,
        code,
        np.vstack(samples),
        np.concatenate(buttons),
        np.concatenate(weights),
        size,
    )
    for e in combat:
        clone(w, e, code)
    return start
