"""Fitted first passage values for Mt. Moon, including the fossil interaction."""

from collections import Counter

import numpy as np

from tools.haunted_wave1.critic import dynamics, location, modal

from . import ROOT, log
from .bridge import features
from .data import Graph, compress, records


def transitions(r):
    x = r[:, 8:146].astype(np.uint8)
    s = np.zeros((len(r), 5))
    s[:, :3] = r[:, 1:4] / 255
    s[:, 4] = r[:, 4]
    return x, s, r[:-1, 6]


def solve(t):
    x, s, a, g = np.load(ROOT / "hist.npz").values()
    # The first successful A interaction after the last ladder leads to
    # the fossil. Use the next map reached, after the cave, as terminal.
    floor = location(s) >> 16
    landing = np.flatnonzero(floor == 61)[0]
    leave = landing + np.flatnonzero(~np.isin(floor[landing:], [59, 60, 61]))[0]
    trigger = (a == 1) & (s[:-1, 4] == 0) & ~modal(x[:-1]) & (x[1:, 60] == 124)
    item = landing + np.flatnonzero(trigger[landing:leave])[0]
    entry = np.flatnonzero(floor == 59)[0]
    loc = location(s)
    # A map warp can expose the new map ID with stale coordinates.
    # Back up from its actual observed destination, not a later step.
    edges0 = dynamics(s[entry : leave + 12], a[entry : leave + 11])
    into = ((edges0[:, 2] >> 16) == floor[leave]) & (
        edges0[:, 0] >> 16 == floor[leave - 1]
    )
    target = edges0[into, 2][-1]
    sources = list(
        records("northLong", "northExtra", "r8eval", "cascadeShift", "q6eval")
    )
    for n in ("p1", "p2", "p3", "p6", "p8", "p9"):
        sources.extend(
            np.load(f, mmap_mode="r") for f in sorted(ROOT.glob(n + "_*.npy"))
        )
    edges = []
    views = []
    states = []
    fail = Counter()
    good = Counter()

    def ingest(obs, st, act):
        k = location(st)
        candidates = (
            (st[:-1, 4] == 0)
            & np.isin(k[:-1] >> 16, [59, 60, 61])
            & ~modal(obs[: len(act)])
        )
        keep = candidates & (act >= 4)
        e = dynamics(st, act)
        edges.append(
            e[
                np.isin(e[:, 0] >> 16, [59, 60, 61])
                & np.isin(e[:, 2] >> 16, [15, 59, 60, 61])
            ]
        )
        for src, dest, button in zip(k[:-1][keep], k[1:][keep], act[keep], strict=True):
            (good if src != dest else fail)[(src, button)] += 1
        views.append(obs[: len(act)][candidates])
        states.append(k[:-1][candidates])

    ingest(x[entry : leave + 12], s[entry : leave + 12], a[entry : leave + 11])
    for r in sources:
        if 61 in r[:, 1]:
            ingest(*transitions(r))
    for n in ("riverLive", "lakeLive", "pulseLive"):
        d = np.load(ROOT / f"{n}.npz")
        use = np.flatnonzero(np.isin(d["ids"], [8641, 9189, 11818]))
        obs = d["obs"]
        st = d["s"]
        act = d["act"]
        for i in use:
            ingest(obs[:, i], st[:, i], act[:, i])
    costs = {k: min(30, int(7 * v / (good[k] + 1))) for k, v in fail.items() if v > 5}
    all_edges = np.vstack(edges)
    critic = Graph(all_edges, costs)
    # Preserve the observed interaction at the one action-dependent
    # obstruction, then allow traversal after the sprite is gone.
    route = critic.actions(target)
    obs = np.vstack(views)
    k = np.concatenate(states)
    y = np.array([route.get(n, 0) for n in k])
    chosen = y > 0
    print("graph", len(route), target, chosen.mean(), flush=True)
    assert chosen.mean() > 0.75, "No connected path to observed exit"
    priority = np.array(
        [
            1.0 + min(6, (sum(fail[q, b] for b in range(4, 8)) / 50) ** 0.45)
            for q in np.unique(k)
        ]
    )
    w = priority[np.searchsorted(np.unique(k), k)]
    xx, yy, ww = compress((obs[chosen], y[chosen], w[chosen]))
    interact = k == loc[item]
    step = int(
        a[
            item
            + np.flatnonzero(
                (a[item:leave] >= 4) & (loc[item:leave] != loc[item + 1 : leave + 1])
            )[0]
        ]
    )
    n = int(interact.sum())
    pick = compress(
        (
            np.tile(obs[interact], (2, 1)),
            np.repeat([1, step], n),
            np.repeat([0.45, 0.55], n),
        )
    )
    xx = np.vstack([xx, pick[0]])
    yy = np.r_[yy, pick[1]]
    ww = np.r_[ww / ww.sum(), 0.017 * pick[2] / pick[2].sum()]
    print(
        "cave",
        len(route),
        len(k),
        len(xx),
        int(interact.sum()),
        "reach",
        chosen.mean(),
        flush=True,
    )
    log(
        name="cave2",
        kind="critic",
        hypothesis=(
            "Revalue observed cave collisions with empirical "
            "rejected-action costs and confirmed warps"
        ),
        edges=len(all_edges),
        terminals=[int(target), int(item)],
        train=len(xx),
        coverage=chosen.mean(),
    )
    return features(t, xx, 5, -1), yy, ww / ww.sum()
