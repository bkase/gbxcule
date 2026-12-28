"""Asymmetric fitted first-arrival values and replay aggregation.

Only offline labels see map, position, pose, battle, HP or inventory.
The candidate actions are emulator transitions, including failed actions.
"""

import os
from pathlib import Path

import numpy as np

from tools.haunted_wave1.critic import Value, dynamics, location

from . import ROOT
from .model import unpack


def archive():
    return tuple(np.load(Path(os.environ["W2"]) / "hist.npz").values())


def contexts():
    # Equidistant binary teacher codes (simplex code with a common carrier).
    rng = np.random.default_rng(571)
    return unpack(rng.integers(65536))


def dictionary():
    code = contexts()
    return np.stack(
        [
            code ^ np.array([(i & j).bit_count() % 2 for j in range(16)])
            for i in (0, 1, 2, 4)
        ]
    ).astype("i1")


def unique(a):
    return np.unique(np.ascontiguousarray(a).view(f"V{a.shape[1]}"), return_index=True)[
        1
    ]


def build(rollouts):
    x, s, a, _ = archive()
    k = location(s)
    batches = []
    edges = []
    replay = []
    for name in rollouts:
        d = np.load(ROOT / f"{name}.npz")
        states, actions = d["s"], d["act"]
        moves = dynamics(states, actions)
        # Retain local edges. The archive supplies confirmed cross-map
        # transitions and their stable destinations, including both stairs.
        src, button, dst = moves.T
        good = ((src >> 16) == (dst >> 16)) & (
            (dst - src) == np.take([0, 0, 0, 0, -1, 1, -256, 256], button)
        )
        edges.append((2, moves[good]))
        before = d["ids"] < 27057
        moves = dynamics(states[:, before], actions[:, before])
        src, button, dst = moves.T
        good = ((src >> 16) == (dst >> 16)) & (
            (dst - src) == np.take([0, 0, 0, 0, -1, 1, -256, 256], button)
        )
        edges.append((1, moves[good]))
        k0 = location(states)
        keep = (
            (states[:-1, :, 4] == 0)
            & (k0[:-1] != k0[1:])
            & (actions >= 4)
            & ((k0[:-1] >> 16) == (k0[1:] >> 16))
        )
        view = d["obs"][keep]
        pos = location(states[:-1])[keep]
        idx = unique(view[:, :90])
        replay.append((view[idx], pos[idx]))

    def add(view, context, labels, weight=1.0, next_context=None):
        n = len(view)
        target = np.zeros((n, 8), np.float32)
        if isinstance(labels, dict):
            for act, p in labels.items():
                target[:, act] = p
        elif isinstance(labels, np.ndarray) and labels.ndim == 2:
            target = labels
        else:
            target[np.arange(n), labels] = 1.0
        batches.append(
            (
                view,
                np.full(n, context),
                target,
                np.full(n, weight),
                np.full(n, context if next_context is None else next_context),
            )
        )

    def examples(lo, hi, ctx, goal, weight=3.0, new=None):
        add(x[lo:hi], ctx, goal, weight, new)

    def navigate(ctx, start, stop, goal, at):
        # Story windows refer to rewarded demonstration transitions. No
        # coordinates, path edges or labels survive in the cartridge.
        demo = dynamics(s[start:stop], a[start : stop - 1])
        maps = np.unique(k[start:stop] >> 16)
        terminal = k[goal]
        routes = [demo]
        for phase, e in edges:
            if phase != max(ctx, 1):
                continue
            use = np.isin(e[:, 0] >> 16, maps)
            routes.append(e[use])
        critic = Value(np.vstack(routes), terminal)

        def label(view, pos, weight):
            q = critic.labels(pos)
            act = q.argmax(1)
            use = (act >= 4) & (pos != terminal)
            add(view[use], ctx, act[use], weight)
            add(view[pos == terminal], ctx, at, weight)

        ids = start + np.flatnonzero(
            (s[start:stop, 4] == 0)
            & (a[start:stop] >= 4)
            & (k[start:stop] != k[start + 1 : stop + 1])
        )
        label(x[ids], k[ids], 5.0)
        for view, pos in replay:
            use = np.isin(pos >> 16, maps)
            label(view[use], pos[use], 1.0)
        return len(critic.keys)

    # Supervision from post-teaching menus, then the HP and PP reward.
    examples(26426, 26459, 0, {2: 0.94, 1: 0.06})
    # Aggregate the demonstration actor's failures to close its inventory.
    # At a fixed location many distinct menus share a single critic value.
    # Only the free-movement appearance occurs on successful departures.
    for run in ("cutP_hold22", "cutB_hold18", "cutP_18"):
        d = np.load(Path(os.environ["W2"]) / f"{run}.npy")
        post = d[(d[:, 153:157] == 15).any(1)]
        z = post[:, 8:146].astype("u1")
        # Nearby interactions with the captain show a text window. Avoid
        # assigning a navigation target to the bag or the confirmation.
        z = z[unique(z[:, :110])]
        candidates = np.vstack([u for u, p in replay])
        menu = z[(z[:, None, :90] != candidates[None, :, :90]).sum(2).min(1) > 10]
        add(menu, 0, {2: 0.97, 1: 0.03}, 60.0)
    nav = [
        navigate(0, 26426, 26640, 26588, 4),
        navigate(0, 26644, 26799, 26799, {4: 0.47, 1: 0.53}),
    ]
    examples(26588, 26643, 0, {4: 0.7, 2: 0.3})
    examples(26783, 26785, 0, {4: 0.42, 1: 0.58}, 20)
    examples(26785, 26798, 0, 1, 20)
    examples(26798, 26809, 0, 1, 20, 1)
    examples(26785, 26825, 1, 1, 20)
    nav.append(navigate(1, 26825, 27131, 27057, {7: 0.48, 3: 0.52}))
    # Train on actual interaction windows. The failed bag trial supplies
    # negative examples for the Start menu. Randomness covers hidden cursors.
    examples(27057, 27058, 1, {7: 0.42, 3: 0.58}, 12)
    examples(27058, 27064, 1, {4: 0.50, 1: 0.4, 5: 0.1}, 12)
    examples(27064, 27112, 1, 2, 12)
    examples(27112, 27118, 1, {4: 0.50, 1: 0.4, 5: 0.1}, 12)
    examples(27118, 27131, 1, {1: 0.95, 4: 0.05}, 12)
    examples(27128, 27131, 1, 1, 24, 2)
    examples(27131, 27133, 2, 7, 32)
    nav.append(navigate(2, 27131, 27425, 27410, 4))
    # Aggregate failed native visits to the menu with a strong cancel
    # target and successful on-policy movement labels from the live actor.
    d = np.load(ROOT / "binaryB_hold18.npy")
    rejected = d[-3000:, 8:146].astype("u1")
    add(rejected[unique(rejected[:, :110])], 1, 2, 80)
    rejected = np.load(ROOT / "search.npy")[-1600:, 14:].astype("u1")
    z = rejected[unique(rejected[:, :90])]
    delta = (z[:, None, :90] != x[27057:27133, :90]).sum(2).min(1)
    add(z[delta > 12], 1, 2, 12)
    live = np.load(ROOT / "live1.npz")
    z = live["obs"]
    pos = location(live["s"])
    free = (pos[1:] != pos[:-1]) & (live["act"] >= 4)
    for c, goal, lo, hi in [(1, 27057, 26825, 27131), (2, 27410, 27131, 27425)]:
        demo = dynamics(s[lo:hi], a[lo : hi - 1])
        values = Value(np.vstack([demo] + [e for p, e in edges if p == c]), k[goal])
        mask = free & (pos[:-1] >> 16 == 5)
        v = z[mask]
        places = pos[:-1][mask]
        acts = values.labels(places).argmax(1)
        idx = unique(v[:, :90])
        idx = idx[acts[idx] >= 4]
        add(v[idx], c, acts[idx], 14)
    examples(27405, 27418, 2, 4, 42, 3)
    nav.append(gym(add, x, s, a))
    return tuple(np.concatenate(v) for v in zip(*batches, strict=True)), nav


def gym(add, x, s, a):
    d = np.load(ROOT / "gymset.npz")
    z, st, act = d["obs"], d["s"], d["act"]
    loc = location(st)
    game = loc[:-1] >> 16 == 92
    still = loc[1:] == loc[:-1]
    free = game & (st[:-1, :, 4] == 0)
    move = free & ~still & (act >= 4)
    pos = loc[:-1][move]
    grid = z[move]
    # Estimate interaction affordances from stationary A presses producing
    # a new text window. Remove returns from text with a reference bank
    # learned from successful moves at each position.
    reference = {p: q for p, q in zip(pos, grid, strict=True)}
    t, j = np.where(free[:-1] & still[:-1] & (act[:-1] == 1))
    before = z[t, j, :90]
    after = z[t + 1, j, :90]
    base = np.array([reference.get(q, np.zeros(138))[:90] for q in loc[t, j]])
    changed = ((before != base).sum(1) < 4) & ((after != base).sum(1) > 18)
    gestures = set(zip(loc[t, j][changed], st[t, j, 3][changed], strict=True))
    # A high-entropy policy keeps revisiting the uncertain switches. Favor
    # empirically useful turns and keep an exit from every local optimum.
    ii, jj = np.where(move)
    hit = np.array(
        [(p, f) in gestures for p, f in zip(pos, st[ii, jj, 3], strict=True)]
    )
    labels = np.zeros((len(pos), 8))
    labels[:, 4:] = 1.0
    for facing, btn in enumerate([5, 4, 6, 7]):
        labels[:, btn] += np.array([(p, facing) in gestures for p in pos]) * 1.4
    labels[hit, 1] = 15
    labels[~hit, 1] = 0.15
    labels /= labels.sum(1, keepdims=True)
    idx = unique(grid[:, :113])
    add(grid[idx], 3, labels[idx], 3)
    # Contrast the closed barrier with the successful post-switch approach.
    # Only teach the latter on visually distinguishable states.
    approach = np.arange(28529, 28621)
    approach = approach[location(s)[approach] != location(s)[approach + 1]]
    dist = (x[approach, None, :90] != grid[idx][None, :, :90]).sum(2).min(1)
    approach = approach[dist > 0]
    route = Value(dynamics(s[27404:28625], a[27404:28624]), location(s)[28621])
    y = route.labels(location(s)[approach]).argmax(1)
    add(x[approach], 3, y, 30)
    # Positive evidence for continuing into the room instead of leaving.
    entry = location(s)[27406:27413]
    add(grid[idx][np.isin(pos[idx], entry)], 3, 4, 14)
    # Pool the actual new text windows and combat screens, including
    # experiences of the previously deployed student.
    add(z[t[changed] + 1, j[changed]][::8], 3, {1: 0.48, 2: 0.52}, 3)
    for lo, hi in [(27550, 27567), (27575, 27585), (27808, 27819)]:
        add(x[lo:hi], 3, {1: 0.48, 2: 0.52}, 12)
    add(x[28621:28660], 3, {1: 0.8, 4: 0.2}, 16)
    for name in ["live1", "gymset"]:
        run = np.load(ROOT / f"{name}.npz")
        bat = run["s"][:-1, :, 4] > 0
        b = run["obs"][bat]
        b = b[unique(b[:, :110])]
        add(b, 3, {1: 0.84, 2: 0.07, 5: 0.09}, 4)
    return len(gestures)
