"""Grow an isolated second associative directory from real post-Thunder transitions."""

import numpy as np

from tools.haunted_wave1.critic import Value, dynamics, location

from . import ROOT
from .critic import archive, unique
from .model import BASE
from .transfer import fit_gate


def merge(args, bank, lease):
    base = dict(np.load(ROOT / f"{args.extend}.npz"))
    run = np.load(ROOT / f"{args.demonstration}.npy")
    # Positive supervision window between the end of the winning fight
    # and the badge award. Exclude any row active earlier in the replay.
    win = np.where((run[:, 5] & 4) > 0)[0][0]
    active = np.arange(len(run))
    end = active[(run[:, 4] == 2) & (active < win)][-1]
    pairs = []
    for row in run[: win + 1]:
        e = int(row[10]) - BASE
        if e < 0:
            pairs.append(None)
            continue
        j = (base["keys"][e] == row[14:][base["cols"][e]]).sum(-1).argmax()
        pairs.append((e, int(j)))
    positives = set(pairs[end + 1 :]) - set(pairs[: end + 1])
    if not positives:
        raise ValueError("No isolated victory examples")
    for pair in positives:
        assert pair is not None
        e, j = pair
        base["gate"][e, j] = fit_gate(lease, base["context"][e], bank["context"][0])
    for key in ("context", "coarse", "cols", "keys", "value", "up", "gate", "head"):
        base[key] = np.concatenate([base[key], bank[key]])
    if args.keep:
        prior = np.load(ROOT / f"{args.keep}.npz")
        for key in ("context", "coarse", "cols", "keys", "value", "up", "gate", "head"):
            base[key][: args.frozen] = prior[key][: args.frozen]
    return base


def curriculum(args):
    x, s, a, _ = archive()
    run = np.load(ROOT / f"{args.demonstration}.npy")
    k = location(s)
    d = np.load(ROOT / "route9.npz")
    z, st, act = d["obs"], d["s"], d["act"]
    keys = location(st)
    free = (keys[:-1] != keys[1:]) & (st[:-1, :, 4] == 0) & (act >= 4)
    edge = dynamics(st, act)
    src, btn, dst = edge.T
    local = ((src >> 16) == (dst >> 16)) & (
        (dst - src) == np.take([0, 0, 0, 0, -1, 1, -256, 256], btn)
    )
    batches = []
    counts = []

    def add(obs, c, label, mass=1.0, new=None):
        y = np.zeros((len(obs), 8), np.float32)
        if isinstance(label, dict):
            for i, p in label.items():
                y[:, i] = p
        else:
            y[np.arange(len(obs)), label] = 1
        batches.append(
            (
                obs.astype("u1"),
                np.full(len(obs), c),
                y,
                np.full(len(obs), mass),
                np.full(len(obs), c if new is None else new),
            )
        )

    def nav(c, lo, hi, goal, button):
        maps = np.unique(k[lo:hi] >> 16)
        demo = dynamics(s[lo:hi], a[lo : hi - 1])
        more = edge[local & np.isin(src >> 16, maps)]
        value = Value(np.vstack([demo, more]), k[goal])
        counts.append(len(value.keys))

        def label(v, p, mass):
            y = value.labels(p).argmax(1)
            use = y >= 4
            add(v[use], c, y[use], mass)
            add(v[p == k[goal]], c, button, mass)

        ids = lo + np.flatnonzero(
            (s[lo:hi, 4] == 0) & (a[lo:hi] >= 4) & (k[lo:hi] != k[lo + 1 : hi + 1])
        )
        label(x[ids], k[ids], 12)
        mask = free & np.isin(keys[:-1] >> 16, maps)
        v, p = z[mask], keys[:-1][mask]
        idx = unique(v[:, :90])
        label(v[idx], p[idx], 1)
        # Keep observed approach turns for states with no outgoing value.
        act0 = value.labels(k[ids]).argmax(1)
        ids = ids[act0 < 4]
        add(x[ids], c, a[ids], 5)

    # Dialogue and movement are supervised on disjoint recorded windows.
    # Interaction distributions tolerate missing cursor rows in OBS_V2c.
    win = np.where((run[:, 5] & 4) != 0)[0][0]
    add(run[win - 18 : win, 14:], 0, {1: 0.44, 2: 0.56}, 10)
    add(x[29018:29054], 0, {1: 0.32, 2: 0.68}, 8)
    nav(0, 29054, 29169, 29168, {4: 0.4, 3: 0.6})
    add(x[29167:29169], 0, {4: 0.45, 3: 0.55}, 40)
    add(x[29169:29171], 0, {4: 0.35, 5: 0.12, 1: 0.5, 2: 0.03}, 20)
    add(x[29171:29174], 0, {1: 0.92, 2: 0.08}, 36)
    add(x[29174:29175], 0, 1, 24, 1)
    add(x[27118:27128], 0, {1: 0.93, 2: 0.07}, 6)
    add(x[27128:27131], 0, 1, 35, 1)
    add(x[29175:29185], 1, 4, 20)
    nav(1, 29184, 29353, 29345, 6)
    add(x[29341:29347], 1, 6, 12, 2)
    nav(2, 29343, 29651, 29650, {7: 0.6, 3: 0.4})
    add(x[29648:29651], 2, {7: 0.65, 3: 0.35}, 40)
    add(x[29651:29653], 2, {4: 0.35, 5: 0.12, 1: 0.5, 2: 0.03}, 20)
    add(x[29739:29747], 2, {4: 0.36, 1: 0.64}, 40)
    add(x[29747:29748], 2, 1, 75, 3)
    add(x[29748:29760], 3, 7, 42)
    add(run[1923:1924, 14:], 2, 1, 90, 3)
    add(x[29171:29174], 2, 1, 36)
    add(x[29174:29175], 2, 1, 36, 3)
    add(x[27128:27131], 2, 1, 36, 3)
    nav(3, 29650, 31865, 31805, 5)
    combat = z[st[:-1, :, 4] == 2]
    idx = unique(combat[:, :110])
    for c in (1, 2, 3):
        add(combat[idx][::5], c, {0: 0.075, 1: 0.78, 2: 0.045, 4: 0.085, 5: 0.015}, 1)
    # Distill the previously successful inventory interaction as a teacher
    # for later contexts. Associate menu outcomes with new gate targets.
    for c in (0, 2):
        add(run[1919:1923, 14:], c, {1: 0.64, 4: 0.29, 2: 0.07}, 40)
        add(run[1924:1925, 14:], c, 1, 70, c + 1)
        add(x[27064:27112], c, 2, 15)
    if (ROOT / "east2.npy").exists():
        crossing = np.load(ROOT / "east2.npy")[3627:3631, 14:]
        add(crossing, 0, 4, 90, 1)
        add(crossing, 1, 4, 90)
    for name in args.corrections:
        replay = np.load(ROOT / f"{name}.npy")
        last = replay[-800:, 14:].astype("u1")
        last = last[unique(last[:, :90])]
        dist = (last[:, None, :90] != x[29167:29176, :90]).sum(-1).min(1)
        for c in (0, 2):
            add(last[dist > 11], c, 2, 30)
    return tuple(np.concatenate(v) for v in zip(*batches, strict=True)), counts
