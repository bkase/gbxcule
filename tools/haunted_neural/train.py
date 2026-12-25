"""CPU-only projected gradient / imitation training. No GPU initialization."""

from __future__ import annotations

import argparse
from dataclasses import replace
from pathlib import Path

import numpy as np

from .data import CENTERS, OUT, TRAIN, Trace, archive, fit_mask, wave
from .model import TAPS, Net, attend, bipolar, project, replay

Row = tuple[np.ndarray, np.ndarray, int]


def responses(x: np.ndarray, row: Row) -> np.ndarray:
    col, w, _ = row
    return w[np.arange(TAPS), x[:, col]].sum(1)


def fit_row(x: np.ndarray, y: np.ndarray, sites: np.ndarray, *, stop=True) -> Row:
    """Stagewise projected gradient on balanced binary exponential loss.

    For a selected input site the negative gradient on a 256-way one-hot
    weight is the signed class residual histogram. Project onto ternary
    weights, taking the coordinate with greatest predicted loss decrease.
    """
    if not y.any() or y.all():
        return (
            np.zeros(TAPS, np.uint8),
            np.zeros((TAPS, 256), np.int8),
            (-TAPS if y.all() else TAPS + 1),
        )
    token = (x[:, sites] + 256 * np.arange(len(sites))).ravel()
    sign = bipolar(y)
    base = np.where(y, 1 / y.sum(), 1 / (~y).sum())
    col = np.zeros(TAPS, np.uint8)
    w = np.zeros((TAPS, 256), np.int8)
    score = np.zeros(len(y), np.int16)
    used = np.zeros(len(sites), bool)
    for i in range(TAPS):
        g = base * sign * np.exp(-0.6 * sign * score)
        grad = np.bincount(
            token, np.repeat(g, len(sites)), minlength=len(sites) * 256
        ).reshape(-1, 256)
        norm = np.abs(grad).sum(1)
        norm[used] = -1
        j = norm.argmax()
        used[j] = True
        col[i], w[i] = sites[j], np.sign(grad[j])
        score += w[i, x[:, col[i]]]
        # Never bury an exact separator under additional noise coordinates.
        if stop and score[y].min() > score[~y].max():
            break
    levels = np.arange(-TAPS, TAPS + 2)
    err = (((score[:, None] >= levels) != y[:, None]) * base[:, None]).sum(0)
    return col, w, int(levels[np.argmin(err)])


def milestone(
    x: np.ndarray,
    times: np.ndarray,
    width: int,
    ignore: np.ndarray | None = None,
    *,
    neutral: bool = True,
) -> Row:
    """Projected hard-negative training on sparse event windows.

    Keep positive margin on every positive in an aligned bag. A unit trit
    in the negative-gradient direction suppresses a still-firing negative
    unless the positive constraint forbids it. Select the site with largest
    decrease of unit-margin hinge loss, then recompute the active set.
    Fit delay, threshold and sparsity by window recall minus false writes.
    """
    events = np.flatnonzero(times)
    bags = events[:, None] + np.arange(width)
    valid = np.ones(len(x), bool)
    valid[events[:, None] + np.arange(max(-1, 1 - width), width)] = False
    if ignore is not None:
        valid &= ~ignore
    best = -np.inf
    result: Row | None = None
    for pos in bags.T:
        # Projection of the gradient onto the positive-margin constraint.
        directions = np.full((138, 256), -1, np.int8)
        directions[np.arange(138), x[pos]] = 1
        active = valid.copy()
        col = np.zeros(TAPS, np.uint8)
        w = np.zeros((TAPS, 256), np.int8)
        score = np.zeros(len(x), np.int8)
        threshold = 0
        for size in range(1, TAPS + 1):
            improvement = (directions[np.arange(138), x[active]] < 0).sum(0)
            j = improvement.argmax()
            if not improvement[j]:
                break
            col[size - 1] = j
            if neutral and np.ptp(x[pos, j]) > 0:
                # On a variable positive coordinate retain only supported
                # negative gradients. Unseen tokens have neutral weight.
                w[size - 1, x[active, j]] = -1
                w[size - 1, x[pos, j]] = 0
            else:
                w[size - 1] = directions[j]
                threshold += 1
            score += w[size - 1, x[:, j]]
            active &= score >= threshold
            reward = (score[bags] >= threshold).mean() - active.sum() - 0.15 * size
            if reward > best:
                best, result = reward, (col.copy(), w.copy(), threshold)
            if not active.any():
                break
    if result is None:
        raise ValueError("positive bags have no learnable margin")
    return result


def feature_bank(t: Trace, aux: Trace, seed: int):
    """Learn reusable 128-bit hash, 32 latch pairs and novelty write gate."""
    rng = np.random.default_rng(seed)
    use = fit_mask(len(t.x))
    # Omit long post-Cut looping tail from generic address training.
    x = np.vstack((t.x[use], aux.x[~aux.cut]))
    action = np.r_[t.action[use], aux.action[~aux.cut]]
    rows: list[Row] = []
    for i in range(128 + 29):
        ids = rng.choice(len(x), 3072, replace=False)
        sites = rng.choice(138, 32, replace=False)
        if i % 5 == 0:
            y = action[ids] == (i // 5) % 8
            sites = np.arange(138)
        else:
            # Denoising objective. Predict a dense random projection of
            # clean one-hot features from a sparse, partially masked view.
            clean = x[ids][:, sites]
            teacher = rng.normal(size=(len(sites), 256))
            target = teacher[np.arange(len(sites)), clean].sum(1)
            y = target > np.median(target)
        rows.append(fit_row(x[ids], y, sites))

    a = aux.x
    # Asymmetric reward labels only. The linked gates see just screen bytes.
    teach = np.diff(aux.cut.astype(int), prepend=0)
    examples = np.vstack((a, t.x[use]))
    # Repeat visits at full health have no verifiable restoration label.
    rooms = np.isin(np.r_[aux.area, t.area[use]], CENTERS)
    restored = np.r_[aux.heal, t.heal[use]]
    # The run-up to each verified event is labeled negative even indoors.
    rooms[np.flatnonzero(restored)[:, None] - np.arange(2, 32)] = False
    heal = milestone(examples, restored, 16, rooms)
    acquired = np.diff(t.cut.astype(int), prepend=0) > 0
    cut = milestone(examples, np.r_[teach > 0, acquired[use]], 14)
    pp = milestone(examples, np.r_[aux.depleted, t.depleted[use]], 1)
    ids = rng.choice(len(a), 8192, replace=False)
    damage = fit_row(a[ids], aux.battle[ids], np.arange(138))
    forget = fit_row(a, teach < 0, np.arange(138))
    menus = np.r_[aux.menu, t.menu[use]]
    resume = fit_row(
        examples[menus], ~np.r_[aux.depleted, t.depleted[use]][menus], np.arange(138)
    )
    sets, resets = [heal, pp, cut], [damage, resume, forget]
    for row in rows[128:]:
        # Distill upper/lower-tail events into a hard latch with hysteresis.
        score = responses(x[::8], row)
        high, low = np.quantile(score, [0.9, 0.1], method="nearest")
        sets.append((row[0], row[1], int(max(high, low + 1))))
        resets.append((row[0], -row[1], -int(low)))

    # Imitate salience of an observation for a future query. The quantile
    # sets the write budget, the network predicts stability from x_t alone.
    candidates = np.flatnonzero(use[:-1] & use[1:])
    ids = rng.choice(candidates, 8192, replace=False)
    delta = (t.x[ids, :134] != t.x[ids + 1, :134]).sum(1)
    write = fit_row(t.x[ids], delta <= np.median(delta), np.arange(138))
    score = responses(t.x[ids], write)
    write = write[0], write[1], int(np.quantile(score, 0.15, method="nearest"))
    columns, weights, thresholds = zip(*rows[:128], *sets, *resets, write, strict=True)
    return dict(
        columns=np.array(columns),
        weight=np.array(weights),
        threshold=np.array(thresholds, np.int8),
    )


def features(bank, bits, latches):
    ids = np.r_[:bits, 128 : 128 + latches, 160 : 160 + latches, 192]
    return {k: v[ids] for k, v in bank.items()}


def sparse(w: np.ndarray, support: int) -> np.ndarray:
    """Project onto constant L0 support, minimizing rowwise squared error."""
    order = np.argsort(-np.abs(w), axis=-1, kind="stable")
    idx = order[..., :support]
    result = np.zeros_like(w, np.int8)
    np.put_along_axis(result, idx, bipolar(np.take_along_axis(w, idx, -1) >= 0), -1)
    return result


def centers(x, k, support, seed, iterations=7):
    """Hard Hopfield keys / router, alternating assignment and projected means."""
    rng = np.random.default_rng(seed)
    z = x.astype(np.float32)
    proto = z[rng.choice(len(z), k, replace=False)]
    for _ in range(iterations):
        keys = sparse(proto, support)
        idx = (z @ keys.astype(np.float32).T).argmax(1)
        counts = np.bincount(idx, minlength=k)
        proto = np.zeros_like(proto)
        np.add.at(proto, idx, z)
        empty = counts == 0
        proto[empty] = z[rng.choice(len(z), int(empty.sum()), replace=False)]
    return sparse(proto, support)


def book(h: np.ndarray, y: np.ndarray, k: int, support: int, seed: int):
    """Fit residual action values by least squares on nearest-slot assignments."""
    keys = centers(h, k, support, seed)
    idx, _ = attend(h, keys, np.zeros((k, 8), np.int8))
    counts = np.zeros((k, 8))
    np.add.at(counts, (idx, y), 1)
    p = counts / (counts.sum(1, keepdims=True) + 1)
    values = np.rint(12 * (p - p.mean(1, keepdims=True))).astype(np.int8)
    return keys, values


def distances(h, write, slots):
    """Vectorized causal ring, equivalent to Memory.episode for full traces."""
    accepted = np.flatnonzero(write)
    if not len(accepted):
        return np.full((len(h), 3), h.shape[1] + 1, np.int16)
    rank = np.cumsum(write) - write
    out = np.empty((len(h), 3), np.int16)
    for start in range(0, len(h), 1024):
        s = slice(start, start + 1024)
        pointers = rank[s, None] - np.arange(1, slots + 1)
        dist = (h[s, None] != h[accepted[np.maximum(pointers, 0)]]).sum(2)
        dist[pointers < 0] = h.shape[1] + 1
        out[s] = np.c_[dist.min(1), dist[:, :2]]
    return out


def corrupt(x, pct, rng):
    """Exactly round(110*pct/100) distinct grid/HUD sites per sample."""
    noisy = x.copy()
    n = round(110 * pct / 100)
    if n:
        mask = np.argsort(rng.random((len(x), 110)), axis=1)[:, :n]
        noise = rng.integers(0, 256, size=mask.shape, dtype=np.uint8)
        noise[:, ::2] = 0
        noisy[np.arange(len(x))[:, None], mask] = noise
    return noisy


def challenges(net: Net, x, ids, seed, pct=0):
    """Construct labeled last-step interventions on natural 32/64-step prefixes."""
    rng = np.random.default_rng(seed)
    n = len(ids)
    labels = np.repeat(np.arange(4), n)
    seq = np.tile(ids[:, None] + np.arange(-net.slots, 1), (4, 1))
    # Sequential, stuck, alternating, displaced. No task-specific tiles.
    seq[n : 2 * n, -6:] = ids[:, None]
    seq[2 * n : 3 * n, -6:] = ids[:, None] + np.tile([-1, 0], 3)
    seq[3 * n :, -1] = rng.permutation(ids)
    code, _, write = net.split(net.project(x))
    query = net.split(net.project(corrupt(x[seq[:, -1]], pct, rng)))[0]
    past = seq[:, :-1]
    dist = (code[past] != query[:, None]).sum(2)
    dist[~write[past]] = net.bits + 1
    rank = np.cumsum(write[past][:, ::-1], axis=1)[:, ::-1]
    d = np.stack(
        [dist.min(1)]
        + [
            np.where((rank == j) & write[past], dist, net.bits + 1).min(1)
            for j in (1, 2)
        ],
        1,
    )
    return d, labels


def fit_read(net: Net, t, seed, *, augment=False):
    rng = np.random.default_rng(seed)
    # No prefix or displaced target overlaps a held-out block.
    ids = np.arange(len(t.x))
    valid = fit_mask(len(ids)) & (ids % 1024 >= net.slots)
    # One-hot linear classifier with log class-conditionals and Laplace prior.
    count = np.ones((4, 3, net.bits + 2))
    for pct in (0, 10, 20, 30) if augment else (0,):
        d, labels = challenges(net, t.x, rng.choice(ids[valid], 4096), seed + pct, pct)
        for i in range(3):
            np.add.at(count[:, i], (labels, d[:, i]), 1)
    scale = 3 if augment else 4
    return np.rint(scale * np.log(count)).clip(0, 32).astype(np.int8)


def experts(z, target, residual, router):
    """Straight-through projected descent on hard ternary imitation logits.

    A ridge warm start and the same value residual during QAT and inference.
    Projection is discrete in the forward pass and identity in the backward.
    """
    z = z.astype(np.float32)
    idx = (z @ router.astype(np.float32).T).argmax(1)
    expert, bias = [], []
    for j in range(len(router)):
        local = np.flatnonzero(idx == j)
        if not len(local):
            local = np.arange(len(z))
        x = z[local]
        y = np.eye(8)[target[local]]
        v = residual[local].astype(np.float32)
        init = 10 * (y - y.mean(1, keepdims=True)) - v
        mat = np.column_stack((x, np.ones(len(x))))
        w = np.linalg.solve(mat.T @ mat + 20 * np.eye(mat.shape[1]), mat.T @ init)
        shadow = w[:-1].T
        b = w[-1]
        best = np.inf
        best_w, best_b = sparse(shadow, 32), np.zeros(8, np.int8)
        for _ in range(36):
            hard = sparse(shadow, 32)
            q = np.rint(b).clip(-32, 32).astype(np.int8)
            logits = (x @ hard.astype(np.float32).T + v + q) / 4
            p = np.exp(logits - logits.max(1, keepdims=True))
            p /= p.sum(1, keepdims=True)
            loss = -np.log(p[np.arange(len(y)), target[local]]).mean()
            if loss < best:
                best, best_w, best_b = loss, hard, q
            error = p - y
            shadow -= 0.18 * (error.T @ x) / len(y)
            b -= 1.5 * error.mean(0)
        expert.append(best_w)
        bias.append(best_b)
    return np.stack(expert), np.stack(bias)


def fit(
    t: Trace,
    aux: Trace,
    bank,
    bits=64,
    latches=16,
    k=256,
    e=32,
    slots=32,
    seed=1989,
    support=None,
) -> Net:
    layer = features(bank, bits, latches)
    d = bits + latches + 4
    template = Net(
        **layer,
        slots=slots,
        keys=np.empty((k, bits), np.int8),
        values=np.empty((k, 8), np.int8),
        read=np.empty((4, 3, bits + 2), np.int8),
        router=np.empty((e, d), np.int8),
        expert=np.empty((e, 8, d), np.int8),
        bias=np.empty((e, 8), np.int8),
        residual=np.zeros((latches, 8), np.int8),
    )
    net = replace(template, read=fit_read(template, t, seed))
    parts = []
    for trace, keep in [(t, fit_mask(len(t.x))), (aux, ~aux.cut)]:
        fires = project(trace.x, net.columns, net.weight) >= net.threshold
        h, gates, write = net.split(fires)
        ctx = net.classify(distances(h, write, slots))
        z = np.column_stack((h, replay(gates), bipolar(ctx[:, None] == np.arange(4))))
        # Oversample scarce PP depletion examples with their *actual* actions.
        oversample = np.tile(np.flatnonzero(trace.depleted & keep), 48)
        ix = np.r_[np.flatnonzero(keep), oversample]
        parts.append((z[ix], trace.action[ix]))
    z, y = [np.concatenate(a) for a in zip(*parts, strict=True)]
    rng = np.random.default_rng(seed)
    ids = rng.choice(len(z), 32768, replace=False)
    keys, values = book(z[ids, :bits], y[ids], k, support or bits, seed)
    router = centers(z[ids], e, 24, seed + 1)
    _, v = attend(z[:, :bits], keys, values)
    expert, bias = experts(z, y, v, router)
    net = replace(
        net, keys=keys, values=values, expert=expert, router=router, bias=bias
    )
    net.validate()
    return net


def calibrate(net: Net, trace: Trace) -> Net:
    """One shared, sparse latch readout by conditional imitation loss.

    Score every active cell equally, across its own examples, so a rare
    state can win. Optimize the quantized logit vector by sign descent.
    Only demonstrated buttons provide action supervision.
    """
    net = replace(net, top=2)
    h, gates, write = net.split(net.project(trace.x))
    state = replay(gates)
    ctx = net.classify(distances(h, write, net.slots))
    z = np.column_stack((h, state, bipolar(ctx[:, None] == np.arange(4))))
    _, logits = attend(h, net.keys, net.values, net.top)
    route = (z.astype(np.float32) @ net.router.astype(np.float32).T).argmax(1)
    for i in np.unique(route):
        mask = route == i
        logits[mask] += z[mask] @ net.expert[i].T + net.bias[i]
    best = 0.0
    result = np.zeros_like(net.residual)
    for j in range(net.latches):
        use = (state[:, j] > 0) & ~trace.cut
        if not use.any():
            continue
        target = trace.action[use]
        before = logits[use].astype(np.float32)
        weight = np.zeros(8, np.int8)
        initial = 0.0
        for i in range(17):
            scores = (before + weight) / 4
            probs = np.exp(scores - scores.max(1, keepdims=True))
            probs /= probs.sum(1, keepdims=True)
            loss = -float(np.log(probs[np.arange(len(target)), target]).mean())
            if not i:
                initial = loss
            if initial - loss > best:
                best = initial - loss
                result.fill(0)
                result[j] = weight
            grad = (np.eye(8)[target] - probs).sum(0)
            weight += np.sign(grad).astype(np.int8)
    return replace(net, residual=result)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, default=OUT)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    t = archive()[0]
    aux = wave(TRAIN)
    bank = feature_bank(t, aux, 1989)
    np.savez(args.out / "bank.npz", **bank)
    for name, kwargs in [
        ("small", {}),
        ("large", dict(bits=128, latches=32, k=512, e=64, slots=64)),
        ("sparse", dict(support=16)),
        ("compact", dict(bits=128, latches=32, e=64, support=16)),
        ("wide", dict(bits=128, latches=32, e=64, k=512, slots=64, support=16)),
    ]:
        model = fit(t, aux, bank, **kwargs)
        model.save(args.out / f"{name}.npz")
        if name in ("small", "compact"):
            target = "lean" if name == "small" else "transfer"
            calibrate(model, aux).save(args.out / f"{target}.npz")
        print(name, "trained", flush=True)


if __name__ == "__main__":
    main()
