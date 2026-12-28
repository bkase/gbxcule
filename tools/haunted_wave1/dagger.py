"""Relabel student-visited screens between rounds, never during evaluation."""

import numpy as np

from . import ROOT
from .critic import history, location, modal
from .student import features


def interaction(s, x, a, goal):
    # Fit a distribution over turns at successful interaction screens.
    # Resolve aliasing of an identical background viewed while facing away.
    key = location(s)
    mask = (key[:-1] == key[goal]) & (s[:-1, 4] == 0) & (a == 1) & ~modal(x[:-1])
    pose = np.bincount(s[:-1, 3][mask].astype(int)).argmax()
    return int(pose), int([5, 4, 6, 7][pose])


def movement(rows, states, head, critic, pose):
    keys = location(states)
    lookup = critic[f"keys{head}"]
    i = np.searchsorted(lookup, keys).clip(max=len(lookup) - 1)
    q = critic[f"q{head}"][i]
    y = q.argmax(1)
    end = y == 1
    direction, turn = pose
    y[end & (states[:, 3] != direction)] = turn
    use = (lookup[i] == keys) & (q.max(1) > 0) & ~modal(rows) & (states[:, 4] == 0)
    return rows[use], y[use], np.where(end[use], 15.0, 1.0)


def menus(rows, head):
    # Fit complete visible menu cycles, including outcomes absent from the
    # original replay. The mentor sees the selected PP and cursor, never WRAM.
    x = rows
    mark = x[:, 95:99] == 237
    move = mark.any(1) & (x[:, 62] == 124) & (x[:, 72] == 124)
    main = (x[:, 105] == 133) & (x[:, 106] == 136)
    fight = (x[:, 101:105] == 237).argmax(1)
    slot = mark.argmax(1)
    empty = (x[:, 53] == 246) & (x[:, 94] == 127)
    party = np.isin(x[:, 0], [236, 237]) | ((x[:, 1:4] == [36, 22, 8]).all(1))
    start = (x[:, [5, 15, 25, 35]] == 124).all(1)
    options = (x[:, 1:5] == [132, 147, 146, 132]).all(1)
    cancel = party | start | options
    slots = 2 + (x[:, 73] == 139).astype(int) + (x[:, 100] == 149)
    # Arm 3, which won the four-slot return comparison, prefers Vine Whip.
    # In three-slot fights switch to the damaging drain if Tackle is empty.
    goal = np.where((slots == 4) & (head != 0), 3, 0)
    goal = np.where(empty & (slot == goal), np.where(slot == 0, slots - 1, 0), goal)
    dist = (goal - slot) % slots
    command = np.where(dist == 0, 1, np.where(dist * 2 <= slots, 5, 4))
    y = np.where(main, np.take([1, 6, 4, 6], fight), np.where(move, command, 2))
    # Preserve the contextual bandit's Leech Seed/Growl/Tackle mix against
    # three-slot opponents rather than majority-voting all attacks to Tackle.
    use = main | cancel | (move & (empty | (slots == 4) | (head == 0)))
    w = np.where(cancel, 4.0, np.where(move, 5.0, 1.0))
    return x[use], y[use], w[use]


def compress(part):
    x, y, w = part
    data = (
        np.column_stack((x[:, :113], x[:, 134], y))
        .astype(np.uint8)
        .view("V115")
        .ravel()
    )
    _, idx, counts = np.unique(data, axis=0, return_index=True, return_counts=True)
    return x[idx], y[idx], w[idx] * counts.clip(max=16) ** 0.35


def aggregate(t, examples, paths):
    from .roll import private

    x, s, a, goals = history()
    critic = dict(np.load(ROOT / "value.npz"))
    poses = [interaction(s, x, a, g) for g in goals]
    groups = [[] for _ in range(3)]
    # Train new interaction preferences even when the student has yet to
    # discover a particular terminal pose in its own trajectories.
    for e, g in enumerate(goals):
        ids = np.flatnonzero(location(s) == location(s[g]))
        groups[e].append(movement(x[ids], s[ids], e, critic, poses[e]))
    for path in paths:
        data = np.load(ROOT / f"{path}.npz")
        obs = data["obs"]
        sts = data["s"][:-1]
        valid = data["active"]
        ids = data["ids"]
        # A newer visual latch can be re-evaluated over the old screen
        # histories without leaking any game state into the student router.
        start = private(t, x)[ids - 1, 2:]
        from .student import CUES

        hit = np.stack(
            [
                (
                    t["embed"][0, obs[:, :, list(cols)]].sum(2)
                    - t["embed"][0, obs[:, :, list(neg)]].sum(2)
                    >= k * 127
                )
                for cols, neg, k in CUES
            ],
            2,
        )
        phase = (
            np.maximum.accumulate(hit & valid[:, :, None], axis=0) | start
        ).cumprod(2).sum(2) - 1
        for e in range(3):
            use = (phase == e) & valid
            rows = obs[use]
            groups[e].append(movement(rows, sts[use], e, critic, poses[e]))
            groups[e].append(menus(rows, e))
    # An anchor may never have seen the fourth move. Include the visible
    # four-slot menus from later live battles to learn the same fallback.
    for e in range(3):
        groups[e].append(menus(x, e))
    result = []
    for e, group in enumerate(groups):
        xx, yy, ww = examples[e]
        parts = [compress(part) for part in group if len(part[0])]
        more = np.vstack([p[0] for p in parts])
        target = np.concatenate([p[1] for p in parts])
        weights = np.concatenate([p[2] / p[2].sum() / len(parts) for p in parts])
        print("DAgger", e, len(more), poses[e], flush=True)
        result.append(
            (
                np.vstack((xx, features(t, more, e))),
                np.r_[yy, target],
                np.r_[0.58 * ww, 0.42 * weights],
            )
        )
    return result


def native_examples(t, examples, names, *, east=False, flee=False, rage=False):
    """Add actions for move lists and party screens seen only on cartridge."""
    traces = [
        np.load(path)[:, 8:].astype(np.uint8)
        for name in names
        for path in sorted(ROOT.glob(f"{name}_*.npy"))
    ]
    if not traces:
        raise ValueError("Use native --record before native aggregation")
    x = np.vstack(traces)
    mark = x[:, 95:99] == 237
    move = mark.any(1) & (x[:, 62] == 124) & (x[:, 72] == 124)
    # Scratch/Growl/Ember(/Leer) differs from the archive starter. Counter
    # persistent PP depletion without asking the game for a move ID or PP.
    fire = move & (x[:, 73] == 132) & (x[:, 63] == 146)
    if rage:
        # Scratch becomes Rage after a move-learning prompt.
        fire |= move & (x[:, 73] == 132) & (x[:, 63] == 145)
    source = x[fire]
    slot = mark[fire].argmax(1)
    size = np.where(source[:, 100] == 139, 4, 3)
    empty = (source[:, 53] == 246) & (source[:, 94] == 127)
    target = np.where((slot == 2) & empty, 0, 2)
    dist = (target - slot) % size
    y = np.where(dist == 0, 1, np.where(dist * 2 <= size, 5, 4))
    # Generalize to the other cursor positions for the same visible list.
    # Mask out PP bits on these variants to avoid labeling exhausted moves.
    views = [source]
    labels = [y]
    for j in range(4):
        choose = (size > j) & ~empty
        view = source[choose].copy()
        view[:, 95:99] = 127
        view[:, 95 + j] = 237
        views.append(view)
        d = (2 - j) % size[choose]
        labels.append(np.where(d == 0, 1, np.where(2 * d <= size[choose], 5, 4)))
    tactics = compress(
        (np.vstack(views), np.concatenate(labels), np.ones(sum(map(len, views))))
    )
    result = []
    for e, (xx, yy, ww) in enumerate(examples):
        other = compress(menus(x[~fire], e))
        if east and e == 2:
            # Prefer either attack to cycling endlessly between two
            # non-attacking moves. If the current attack is empty, make a
            # single clockwise turn. The intermediate slot continues it.
            turns = np.where(np.isin(slot, [0, 2]) & ~empty, 1, 5)
            nav = [source]
            lab = [turns]
            for j in range(4):
                pick = (size > j) & ~empty
                view = source[pick].copy()
                view[:, 95:99] = 127
                view[:, 95 + j] = 237
                nav.append(view)
                lab.append(np.full(len(view), 1 if j in (0, 2) else 5))
            tactics = compress(
                (
                    np.vstack(nav),
                    np.concatenate(lab),
                    np.r_[np.where(empty, 8.0, 1.0), np.ones(sum(map(len, nav[1:])))],
                )
            )
            # Relabel costly wild encounters using the conditional frequency
            # of trainer vs wild fights for each visible opponent prefix.
            if flee:
                other = escape(x, other)
        more = np.vstack((other[0], tactics[0]))
        target = np.r_[other[1], tactics[1]]
        weights = np.r_[
            0.06 * other[2] / other[2].sum(), 0.18 * tactics[2] / tactics[2].sum()
        ]
        result.append(
            (
                np.vstack((xx, features(t, more, e))),
                np.r_[yy, target],
                np.r_[0.76 * ww, weights],
            )
        )
    return result


def escape(x, other):
    archive, states, _, _ = history()
    main = (x[:, 105] == 133) & (x[:, 106] == 136)
    fight = x[main]
    # A recurring opponent at the start of a wild encounter can also
    # appear in a trainer fight. Keep a nonzero probability of Fight.
    code = np.ascontiguousarray(archive[:, 90:94]).view("<u4").ravel()
    ids, count = np.unique(code[states[:, 4] == 1], return_counts=True)
    candidates = np.ascontiguousarray(fight[:, 90:94]).view("<u4").ravel()
    valid = np.isin(candidates, ids[count > 70])
    run = fight[valid]
    if not len(run):
        return other
    cursor = (run[:, 101:105] == 237).argmax(1)
    leave = np.take([7, 5, 7, 1], cursor)
    # Include rare cursor positions so sampled turns can actually reach RUN.
    views = [run]
    labels = [leave]
    for i, button in enumerate([7, 5, 7, 1]):
        view = run.copy()
        view[:, 101:105] = 127
        view[:, 101 + i] = 237
        views.append(view)
        labels.append(np.full(len(view), button))
    a, b, c = compress(
        (np.vstack(views), np.concatenate(labels), np.ones(sum(map(len, views))))
    )
    return np.vstack((other[0], a)), np.r_[other[1], b], np.r_[other[2], c * 12]


def conserve(t, examples, names):
    """Estimate a stochastic response to aliased wild and trainer screens.

    Use battle type only in the offline labeler. Even a species usually
    encountered in the wild can belong to a trainer. Split the training
    weight to retain Fight even if no trainer of this type was sampled.
    """
    paths = [p for name in names for p in sorted(ROOT.glob(f"{name}_*.npy"))]
    rows = np.vstack([np.load(p) for p in paths])
    x = rows[:, 8:].astype(np.uint8)
    menu = (rows[:, 7] == 0) & (x[:, 105] == 133) & (x[:, 106] == 136)
    x, battle = x[menu], rows[menu, 4]
    views = []
    for i in range(4):
        view = x.copy()
        view[:, 101:105] = 127
        view[:, i + 101] = 237
        views.append(view)
    leave = np.repeat([7, 5, 7, 1], len(x))
    stay = np.repeat([1, 6, 4, 6], len(x))
    wild = np.tile(battle == 1, 4)
    # A held-out clash between a wild sprite and a trainer must not make
    # either choice absorbing. Escape conserves PP on long horizons.
    z = np.vstack(views)
    evasion = compress((z[wild], leave[wild], np.ones(wild.sum())))
    attack = compress((z, stay, np.ones(len(z))))
    x, s, a, g = history()
    # Include successful A interactions excluded by movement-only values,
    # retaining competing navigation labels after the object disappears.
    use = (
        (np.arange(len(a)) > g[1])
        & (s[:-1, 4] == 0)
        & (a == 1)
        & ~modal(x[:-1])
        & (x[1:, 60] == 124)
    )
    ids = np.flatnonzero(use)
    assert len(ids)
    here = location(s)
    group = np.flatnonzero(np.isin(here, here[ids]) & ~modal(x) & (s[:, 4] == 0))
    target = np.ones(len(group), dtype=int)
    for k in ids:
        turn = (here[group] == here[k]) & (s[group, 3] != s[k, 3])
        target[turn] = [5, 4, 6, 7][int(s[k, 3])]
    xx, yy, ww = examples[2]
    parts = [
        (evasion, 0.055),
        (attack, 0.035),
        (compress((x[group], target, np.ones(len(group)))), 0.015),
    ]
    for (v, y, w), mass in parts:
        xx = np.vstack((xx, features(t, v, 2)))
        yy = np.r_[yy, y]
        ww = np.r_[ww, mass * w / w.sum()]
    examples[2] = (xx, yy, ww)
    return examples


def refit(t, examples, names):
    """Estimate action costs from actual failed transitions on cartridge."""
    from .critic import Value, dynamics

    x, s, a, g = history()
    walk = np.load(ROOT / "walk.npz")
    edges = np.vstack((dynamics(s, a), dynamics(walk["s"], walk["act"])))
    files = [p for name in names for p in sorted(ROOT.glob(f"{name}_*.npy"))]
    samples, blocked = [], []
    for path in files:
        d = np.load(path)
        obs = d[:-1, 8:].astype(np.uint8)
        k = location(d[:, 1:4] / 255)
        take = (d[:-1, 7] == 0) & (d[:-1, 4] == 0) & ~modal(obs)
        stalled = take & (k[:-1] == k[1:]) & (d[:-1, 6] >= 4)
        blocked.append(np.column_stack((k[:-1][stalled], d[:-1, 6][stalled])))
        samples.append((obs[take], k[:-1][take]))
    costs, count = np.unique(np.vstack(blocked), axis=0, return_counts=True)
    costly = costs[count >= 20]
    # Downweight arrivals at previous traps. The teacher still needs an
    # observed outgoing edge to assign a nonzero value to an escape.
    critic = Value(edges, location(s)[g[2]], costly)
    here = location(s)
    group = (np.arange(len(a)) > g[1]) & (s[:-1, 4] == 0) & ~modal(x[:-1]) & (a >= 4)
    views = np.vstack([x[:-1][group], *[r for r, _ in samples]])
    keys = np.concatenate([here[:-1][group], *[k for _, k in samples]])
    q = critic.labels(keys)
    use = (q.max(1) > 0) & (q.argmax(1) != 1)
    # Extra mass near traps, including previously unvisited headings.
    old = np.load(ROOT / "value.npz")
    lookup = old["keys2"]
    old_q = old["q2"][np.searchsorted(lookup, keys).clip(max=len(lookup) - 1)]
    changed = (old_q.argmax(1) != q.argmax(1)) | np.isin(keys, costly[:, 0])
    v, y, w = compress(
        (views[use], q[use].argmax(1), np.where(changed[use], 10.0, 1.0))
    )
    print("refit", len(costly), "blocked", changed[use].sum(), "changed", flush=True)
    xx, yy, ww = examples[2]
    examples[2] = (
        np.vstack((xx, features(t, v, 2))),
        np.r_[yy, y],
        np.r_[0.70 * ww / ww.sum(), 0.30 * w / w.sum()],
    )
    return examples


def rest(t, examples, *, detours=False):
    """Value healing as a checkpoint before the second badge attempt.

    The arrival and departure observations can alias on a static tile grid.
    Distill both behaviors, keeping player pose and the previous command.
    """
    from .critic import Value, dynamics

    x, s, a, goals = history()
    restored = (
        (s[1:, 7] == s[1:, 8])
        & (s[:-1, 7] < s[1:, 7])
        & (s[1:, 8] == s[:-1, 8])
        & (s[1:, 4] == 0)
    )
    last = np.flatnonzero(restored)[-1] + 1
    m = s[:, 0]
    enter = np.flatnonzero(m[:last] != m[last])[-1] + 1
    leave = np.flatnonzero(m[last:] != m[last])[0] + last
    before = np.flatnonzero(m[: enter - 1] != m[enter - 1])[-1] + 1
    after = np.flatnonzero(m[leave + 1 :] != m[leave + 1])[0] + leave + 1
    walk = np.load(ROOT / "walk.npz")
    edges = np.vstack((dynamics(s, a), dynamics(walk["s"], walk["act"])))
    loc = location(s)
    q = Value(edges, loc[last])
    pose = interaction(s, x, a, last)
    # Include the observed return to the field so that the same network
    # learns to leave the Center. Avoid drawing labels from unrelated rooms.
    ids = np.arange(before, last)
    ids = ids[(m[ids] != m[last]) | (x[ids, 134] != 5)]
    source = {"keys2": q.keys, "q2": q.q}
    v, y, _ = movement(x[ids], s[ids], 2, source, pose)
    ids = np.arange(last, after)
    ids = ids[(a[ids] >= 4) & ~modal(x[ids]) & (s[ids, 4] == 0)]
    views = np.vstack((v, x[ids]))
    target = np.r_[y, a[ids]]
    v, y, w = compress((views, target, np.where(target == 1, 2.0, 1.0)))
    xx, yy, ww = examples[2]
    examples[2] = (
        np.vstack((xx, features(t, v, 2))),
        np.r_[yy, y],
        np.r_[ww, 0.075 * w / w.sum()],
    )
    if detours:
        # Re-label actual detours in the healing room. The return journey
        # begins facing away from the nurse, with a different sprite tile.
        # Use the direction observed on departure to partition the samples.
        z = walk["s"][:-1]
        o = walk["obs"]
        inside = z[:, :, 0] == m[last]
        away = int(s[leave - 1, 3])
        inbound = inside & (z[:, :, 3] != away)
        outbound = inside & ~inbound
        exit_q = Value(edges, loc[goals[2]])
        leave_source = {"keys2": exit_q.keys, "q2": exit_q.q}
        more = [
            movement(o[inbound], z[inbound], 2, source, pose),
            movement(o[outbound], z[outbound], 2, leave_source, pose),
        ]
        xx, yy, ww = examples[2]
        for part in more:
            u, a2, w2 = compress(part)
            # Keep departure a possible alternative once the dialogue ends.
            xx = np.vstack((xx, features(t, u, 2)))
            yy = np.r_[yy, a2]
            ww = np.r_[ww, 0.045 * np.sqrt(w2) / np.sqrt(w2).sum()]
        examples[2] = xx, yy, ww
    print("recovery", goals, last, len(v), pose, flush=True)
    return examples
