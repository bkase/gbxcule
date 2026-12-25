"""Offline matched comparisons. State advances only through the C.1 encoder."""

from __future__ import annotations

import numpy as np

from gbxcule.rl.haunted_spec import MT4_DECAY_RAWS, MT4_SLOW_RAWS
from tools.haunted_scaling.audit import bands, score

from .data import CENTERS, HERE, Trace, fit_mask
from .kernels import attractor, execute, hebb, mt4, relax, update
from .model import Memory, Net, attend, bipolar, pack, replay, step
from .train import (
    centers,
    challenges,
    corrupt,
    distances,
    fit_row,
    milestone,
    responses,
)


def count(x):
    return int(np.count_nonzero(x))


def actor(net: Net, z: np.ndarray, value: np.ndarray):
    route = (z.astype(np.float32) @ net.router.astype(np.float32).T).argmax(1)
    logits = value + (z[:, net.bits : -4] > 0) @ net.residual
    for i in np.unique(route):
        use = route == i
        logits[use] += z[use] @ net.expert[i].T + net.bias[i]
    return route, logits.argmax(1)


def memories(net: Net, t: Trace):
    h, gates, write = net.split(net.project(t.x))
    d = distances(h, write, net.slots)
    ctx = net.classify(d)
    state = replay(gates)
    return h, gates, state, ctx, write, d


def rates(n, slow=False):
    raw = MT4_SLOW_RAWS if slow else MT4_DECAY_RAWS
    # Give the three milestone channels the *longest* retention.
    return np.repeat(raw[::-1], n // 4)


def aliases(t: Trace, matches, empty, nets):
    standard = bands(t.x[:, :90])
    slow = bands(t.x[:, :90], (1, 3, 5, 7))
    states = {"none": t.x[:, :0], "h3_standard": standard, "h3_slow": slow}
    for net in nets:
        n = net.latches
        h, gates, state, ctx, _, d = memories(net, t)
        for mode in (False, True):
            r = rates(n, mode)
            q = mt4(gates, r)
            k = "slow" if mode else "standard"
            states[f"{k}{n}"] = q
            states[f"{k}{n}_strong"] = pack(q.astype(int) - 64)
            # Ties-away arithmetic preserves the sign even at small magnitude.
            np.testing.assert_array_equal(pack(q), pack(state))
            if not mode:
                for label, source, rr in (("latch", state, None), ("leaky", q, r)):
                    old = np.vstack((np.full(n, -1 if rr is None else 0), source[:-1]))
                    inputs = np.column_stack((old, gates))
                    result = execute(update(n, rr), inputs[:4096], source[:4096])
                    yield dict(kind="pulse_kernel", mode=label, latches=n, **result)
        states[f"latch{n}"] = pack(state)
        states[f"latch{n}_episode"] = np.column_stack(
            (pack(state), ctx.astype(np.uint8))
        )
        states[f"latch{n}_slow"] = np.column_stack((pack(state), slow.view(np.uint8)))
        yield dict(
            kind="state",
            latches=n,
            bits=h.shape[1],
            distinct_latches=len(np.unique(pack(state), axis=0)),
            context=np.bincount(ctx, minlength=4).tolist(),
            mean_distances=d.mean(0).tolist(),
        )
    areas = {
        "all": np.ones(len(t.x), bool),
        "empty": empty,
        "centers": np.isin(t.area, CENTERS),
        "cabin": t.area == 101,
        "anne": np.isin(t.area, np.arange(95, 105)),
    }
    for name, state in states.items():
        keys = np.column_stack((t.x, state.view(np.uint8)))
        for key, use in areas.items():
            yield dict(
                kind="aliases",
                model=name,
                area=key,
                **score(keys[use], t.action[use], matches[use]),
            )
    # One isolated signed write, followed by no further evidence.
    pulse = np.zeros((100002, 16), np.int8)
    pulse[0] = 1
    latched = replay(pulse)
    for mode in (False, True):
        q = mt4(pulse, rates(16, mode))
        yield dict(
            kind="retention",
            raw=rates(16, mode)[::4].tolist(),
            quiet_steps=len(pulse) - 1,
            hard=latched[-1, ::4].tolist(),
            mt4=q[-1, ::4].tolist(),
            first_at_most_64=(q[:, ::4] <= 64).argmax(0).tolist(),
        )


def phases(t: Trace, signal: np.ndarray):
    post, pre, exits = [], [], []
    for i in np.flatnonzero(t.heal):
        end = i
        while end + 1 < len(t.area) and t.area[end + 1] == t.area[i]:
            end += 1
        exits.append(end)
        pre.append(bool(signal[i - 2, 0]))
        post.extend(signal[i : end + 1, 0])
    cabin = t.area == 101
    before, after = cabin & ~t.cut, cabin & t.cut
    # Count post-event rows whose *same C.1 key* occurred before teaching.
    data = np.ascontiguousarray(t.x).view("V138").ravel()
    overlap = after & np.isin(data, data[before])
    return dict(
        heals=len(exits),
        early=count(pre),
        post_heal=count(post),
        post_heal_n=len(post),
        set_at_exit=count(signal[exits, 0]),
        pp_set=count(signal[t.depleted, 1]),
        pp_empty=count(t.depleted),
        pp_false=count(signal[t.menu & ~t.depleted, 1]),
        pp_nonempty=count(t.menu & ~t.depleted),
        cut_set=count(signal[after, 2]),
        cut_n=count(after),
        cut_early=count(signal[before, 2]),
        cut_pre=count(before),
        global_premature=count(signal[~t.cut, 2]),
        alias_n=count(overlap),
        alias_set=count(signal[overlap, 2]),
    )


def compare_gates(net, t, aux, traces):
    # Ablate neutral weights for unseen tokens. Fit on the same two successes.
    use = fit_mask(len(t.x))
    x = np.vstack((aux.x, t.x[use]))
    times = np.r_[
        np.diff(aux.cut.astype(int), prepend=0) > 0,
        (np.diff(t.cut.astype(int), prepend=0) > 0)[use],
    ]
    closed = milestone(x, times, 14, neutral=False)
    for name, s in traces.items():
        _, gates, _ = net.split(net.project(s.x))
        old = gates.copy()
        old[:, 2] = responses(s.x, closed) >= closed[2]
        yield dict(
            kind="phase", trace=name, model="closed", **phases(s, replay(old) > 0)
        )
        yield dict(
            kind="phase", trace=name, model="latch", **phases(s, replay(gates) > 0)
        )
        for mode in (False, True):
            q = mt4(gates, rates(net.latches, mode))
            for threshold in (0, 64):
                yield dict(
                    kind="phase",
                    trace=name,
                    model="slow" if mode else "standard",
                    above=threshold,
                    **phases(s, q > threshold),
                )


def policies(net, model, t, matches=None, name="kanto"):
    h, gates, state, ctx, write, d = memories(net, t)
    z = np.column_stack((h, state, bipolar(ctx[:, None] == np.arange(4))))
    idx, v = attend(h, net.keys, net.values, net.top)
    leaky = mt4(gates, rates(net.latches))
    weak = z.copy()
    weak[:, net.bits : -4] = bipolar(leaky > 64)
    no_latch = z.copy()
    no_latch[:, net.bits : -4] = 0
    no_episode = z.copy()
    no_episode[:, -4:] = 0
    variants = [("full", z, v), ("no_latch", no_latch, v), ("leaky", weak, v)]
    if matches is not None:
        variants.extend(
            [
                ("no_ring", no_episode, v),
                ("no_rom", z, np.zeros_like(v)),
                (
                    f"top{3 - net.top}",
                    z,
                    attend(h, net.keys, net.values, 3 - net.top)[1],
                ),
            ]
        )
    # Independent outcome metrics on the demonstration. Score both the
    # entire departure and the last action inside each restored Center.
    post = np.zeros(len(t.x), bool)
    exits = np.zeros_like(post)
    for i in np.flatnonzero(t.heal):
        end = i
        while end + 1 < len(t.area) and t.area[end + 1] == t.area[i]:
            end += 1
        post[i : end + 1] = True
        if end + 1 < len(t.area):
            exits[end] = True
    for mode, inputs, residual in variants:
        e, action = actor(net, inputs, residual)
        details = {}
        if matches is not None:
            use = ~fit_mask(len(action))
            equiv = matches[np.arange(len(action)), action]
            details = dict(
                hold_n=count(use),
                hold_match=count(equiv[use]),
                hold_actions=count(action[use] == t.action[use]),
                full_match=count(equiv),
                full_actions=count(action == t.action),
            )
            for area, subset in (
                ("post_heal", post),
                ("departure", exits),
                ("post_cut", (t.area == 101) & t.cut),
            ):
                details[area + "_n"] = count(subset)
                details[area + "_actions"] = count(action[subset] == t.action[subset])
                details[area + "_match"] = count(equiv[subset])
        if mode == "full":
            for j, label, use in (
                (0, "center", np.isin(t.area, CENTERS) & (state[:, 0] > 0)),
                (1, "depleted", t.depleted),
                (2, "post_cut", (t.area == 101) & t.cut),
            ):
                counter = z[use].copy()
                counter[:, net.bits + j] = -1
                route, cmd = actor(net, counter, v[use])
                details[label + "_clamp_n"] = count(use)
                details[label + "_route_flips"] = count(route != e[use])
                details[label + "_action_flips"] = count(cmd != action[use])
            # Independently cross-check the batch evaluator against serial commits.
            memory = Memory.cold(net)
            for i in range(256):
                r = step(net, t.x[i].tobytes(), memory)
                assert (r.action, r.expert, r.index, r.context, r.write) == (
                    action[i],
                    e[i],
                    idx[i],
                    ctx[i],
                    write[i],
                )
                np.testing.assert_array_equal(r.distances, d[i])
                np.testing.assert_array_equal(memory.latch, state[i])
        zero = t.depleted
        yield dict(
            kind="policy",
            model=model,
            trace=name,
            mode=mode,
            n=len(z),
            routes=len(np.unique(e)),
            used_keys=len(np.unique(idx)),
            actions=count(action == t.action),
            pp_n=count(zero),
            pp_down=count(action[zero] == 5),
            pp_change=count(np.isin(action[zero], [4, 5])),
            pp_attack=count(action[zero] == 1),
            other_n=count(t.menu & ~zero),
            other_attack=count((action == 1) & t.menu & ~zero),
            center_match=count((action == t.action) & np.isin(t.area, CENTERS)),
            center_n=count(np.isin(t.area, CENTERS)),
            **details,
        )


def regressions(net, name):
    with np.load(HERE.parent / "haunted_wave2/traces/observations.npz") as f:
        pp = f["pp"]
    for tens in [127, 247, 248, 249]:
        x = pp.copy()
        x[:, 94] = tens  # Wave 2's controlled 0/10/20/30 test, scorer only
        gate = net.split(net.project(x))[1][:, 1]
        actions = [step(net, row.tobytes(), Memory.cold(net)).action for row in x]
        yield dict(
            kind="pp_fixture",
            model=name,
            tens_glyph=tens,
            set=count(gate > 0),
            actions=actions,
        )


def episode(net, t, traces, *, augment=False):
    rng = np.random.default_rng(336)
    ids = np.arange(len(t.x))
    valid = ~fit_mask(len(t.x)) & (ids % 1024 >= net.slots)
    chosen = rng.choice(ids[valid], 2048, replace=False)
    for pct in (0, 10, 20, 30):
        d, y = challenges(net, t.x, chosen, 333, pct)
        pred = net.classify(d)
        confusion = np.zeros((4, 4), int)
        np.add.at(confusion, (y, pred), 1)
        yield dict(
            kind="episode",
            augment=augment,
            bits=net.bits,
            slots=net.slots,
            pct=pct,
            confusion=confusion.tolist(),
            correct=int(confusion.trace()),
            n=len(y),
        )
    for name, s in traces.items():
        h, _, write = net.split(net.project(s.x))
        ctx = net.classify(distances(h, write, net.slots))
        with np.load(HERE.parent / f"haunted_wave2/traces/poweron_{name}.npz") as f:
            coord = np.column_stack([f[k] for k in ("map", "x", "y")])
        released = s.x[:, 135] == 1
        moved = np.r_[False, (coord[1:] != coord[:-1]).any(1)]
        yield dict(
            kind="release",
            augment=augment,
            trace=name,
            bits=net.bits,
            slots=net.slots,
            writes=count(write),
            released=count(released),
            moved=count(released & moved),
            detected=count(released & moved & (ctx == 3)),
            false=count(released & ~moved & (ctx == 3)),
        )


def attractors(net, t):
    """Train matched classical and modern memories on the same address codes."""
    use = fit_mask(len(t.x))
    train = net.split(net.project(t.x[use]))[0]
    x = t.x[~use][:4096]
    for n in (16, 32):
        clean = net.split(net.project(x))[0][:, :n]
        for k in (3, 8):
            keys = centers(train[:16384, :n], k, n, seed=99)
            w = hebb(keys)
            target = (clean @ keys.T).argmax(1)
            result = execute(attractor(w), clean[:256], relax(clean[:256], w))
            yield dict(kind="classical_kernel", neurons=n, k=k, **result)
            for pct in (0, 10, 20, 30):
                noisy = corrupt(x, pct, np.random.default_rng(739))
                q = net.split(net.project(noisy))[0][:, :n]
                r = relax(q, w, 4)
                modern = (q @ keys.T).argmax(1)
                classical = (r @ keys.T).argmax(1)
                yield dict(
                    kind="denoise",
                    neurons=n,
                    k=k,
                    pct=pct,
                    n=len(x),
                    raw_hamming=count(q != clean),
                    relaxed_hamming=count(r != clean),
                    classical=count(classical == target),
                    modern=count(modern == target),
                    exact_attractor=count((r == keys[target]).all(1)),
                )


def initial_gates(aux, traces):
    """Early hold22-only exponential-loss experiment with delay mining."""
    x = aux.x
    targets = (
        (aux.heal, 16),
        (aux.depleted, 1),
        (np.diff(aux.cut.astype(int), prepend=0) > 0, 14),
    )
    for feature, (event, width) in enumerate(targets):
        bags = np.flatnonzero(event)[:, None] + np.arange(width)
        valid = np.ones(len(x), bool)
        valid[bags] = False
        negatives = np.flatnonzero(valid)
        rng = np.random.default_rng(610)
        sample = rng.choice(negatives, 2048, replace=False)
        best = -np.inf
        result = None
        for pos in bags.T:
            hard = np.empty(0, int)
            for _ in range(3):
                idx = np.r_[pos, hard, sample]
                row = fit_row(
                    x[idx], np.arange(len(idx)) < len(pos), np.arange(138), stop=False
                )
                s = responses(x, row)
                peak = s[bags].max(1)
                largest = int(s[negatives].max())
                for bias in np.unique(np.r_[peak, largest + 1]):
                    fp = count(s[negatives] >= bias)
                    reward = (
                        count(peak >= bias)
                        - 2 * fp
                        + 0.01 * (bias - largest)
                        + 0.001 * count(s[bags] >= bias)
                    )
                    if reward > best:
                        best, result = reward, (row[0], row[1], int(bias))
                hard = negatives[s[negatives] >= peak.min() - 1]
                if not len(hard):
                    break
                hard = rng.choice(hard, 2048, replace=True)
        assert result is not None
        for name, t in traces.items():
            triggers = responses(t.x, result) >= result[2]
            target = (t.heal, t.depleted, np.diff(t.cut.astype(int), prepend=0) > 0)[
                feature
            ]
            windows = np.flatnonzero(target)[:, None] + np.arange(width)
            yield dict(
                kind="initial_gate",
                trace=name,
                cell=feature,
                events=count(target),
                hit=count(triggers[windows].any(1)),
                fires=count(triggers),
            )
