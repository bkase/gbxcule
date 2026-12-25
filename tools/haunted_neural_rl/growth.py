"""Offline value fitting and isolated expert growth after the second crossing.

All privileged observations and window annotations are training labels. Neither
the navigation critic nor its graph is linked into the cartridge.
"""

import argparse

import numpy as np

from tools.haunted_wave1.critic import Value, location

from . import CHECKPOINT, ROOT
from .critic import archive, unique
from .gpu import experiment
from .model import unpack
from .replay import address
from .train import optimize, prepare
from .transfer import fit_gate


def local(k, live):
    # Credit a movement finishing on a release to the direction of the
    # observed unit displacement. No unobserved inverse edges.
    src, dst = k[:-1], k[1:]
    delta = np.array([-1, 1, -256, 256])
    ok = live & (src >> 16 == dst >> 16) & np.isin(dst - src, delta)
    button = ((dst - src)[ok, None] == delta).argmax(1) + 4
    return ok, np.stack((src[ok], button, dst[ok]), 1)


def walks(names):
    obs, edges = [], []
    for name in names:
        with np.load(ROOT / f"{name}.npz") as d:
            s = d["s"]
            k = location(s)
            valid, steps = local(k, (s[:-1, :, 4] == 0) & (d["act"] >= 4))
            obs.append(d["obs"][valid])
            edges.append(steps)
    return np.vstack(obs), np.vstack(edges)


def examples(index, x, s, a, walks, native):
    k = location(s)
    batches = []
    summaries = []

    def add(obs, label, mass=1.0, switch=False):
        if not len(obs):
            return
        y = np.zeros((len(obs), 8), "f4")
        if isinstance(label, dict):
            for b, p in label.items():
                y[:, b] = p
        elif isinstance(label, np.ndarray) and label.ndim == 2:
            y[:] = label
        else:
            y[np.arange(len(obs)), label] = 1
        y /= y.sum(1, keepdims=True)
        batches.append(
            (
                obs.astype("u1"),
                np.full(len(obs), index),
                y,
                np.full(len(obs), mass),
                np.full(len(obs), index + int(switch)),
            )
        )

    def nav(lo, goal, final):
        # Connect only observed cross-map steps, collapsing the transient
        # coordinates before the landing as in the original first-arrival critic.
        live, edges = local(k[lo : goal + 1], s[lo:goal, 4] == 0)
        ids = np.flatnonzero(live) + lo
        warps = []
        for t in np.flatnonzero(np.diff(k[lo : goal + 1] >> 16)) + lo:
            u = t + 1
            for j in range(u + 1, min(t + 6, goal + 1)):
                z = abs((k[u] & 255) - (k[j] & 255)) + abs(
                    (k[u] >> 8 & 255) - (k[j] >> 8 & 255)
                )
                if k[u] >> 16 == k[j] >> 16 and z > 1:
                    u = j
                    break
            if a[t] >= 4:
                warps.append([k[t], a[t], k[u]])
                ids = np.r_[ids, t]
        v, steps = walks
        maps = np.unique(k[lo : goal + 1] >> 16)
        mask = np.isin(steps[:, 0] >> 16, maps)
        steps, v = steps[mask], v[mask]
        critic = Value(
            np.vstack([steps, edges, np.array(warps).reshape(-1, 3)]), k[goal]
        )
        q = critic.labels(k[ids]).argmax(1)
        summaries.append([lo, goal, len(critic.keys), len(ids), int((q >= 4).sum())])
        # Strong observed on-route targets and cheaper off-policy recoveries.
        for screens, pos, mass in [(v, steps[:, 0], 1), (x[ids], k[ids], 22)]:
            best = critic.labels(pos).argmax(1)
            usable = np.flatnonzero(best >= 4)
            sel = usable[unique(screens[usable, :90])]
            add(screens[sel], best[sel], mass)
            end = screens[pos == k[goal]]
            add(end[unique(end[:, :90])], final, 24)
        add(x[goal : goal + 1], final, 80)
        # Preserve successful moves in disconnected portions of a recording.
        ids = ids[(q == 0) & (a[ids] >= 4)]
        add(x[ids], a[ids], 10)

    p, b = native
    # Independent, repeated failures identified from party/interaction
    # windows on the two cold boots. Keep one copy per distinct screen.
    for z in (p[-1300:], b[-1400:]):
        add(z[unique(z[:, 8:118].astype("u1")), 8:146], 2, 18)
    for z in (p[58892:61365], b[60228:60390]):
        combat = z[z[:, 4] > 0, 8:146].astype("u1")
        combat = combat[unique(combat[:, :110])]
        add(combat, {1: 0.84, 2: 0.07, 4: 0.06, 6: 0.03}, 5)
    # Printed dialogue preceding trainers and one short neutral window.
    for i in (31832, 31677, 34748, 34923, 35438, 37326):
        add(x[i - 8 : i], {1: 0.4, 2: 0.6}, 4)
    # Mine the actual dialogue screens preceding the first trainer turn.
    for i in np.flatnonzero((s[1:, 4] == 2) & (s[:-1, 4] == 0)) + 1:
        if 29760 <= i <= 40237:
            window = np.arange(i - 14, i)
            window = window[k[window] == k[i]]
            add(x[window[-7:]], {1: 0.24, 2: 0.76}, 8)
    for name in ("cave1P",):
        z = np.load(ROOT / f"{name}.npy")[-300:, 8:146].astype("u1")
        add(z[unique(z[:, :110])], 2, 25)
    if index == 0:
        nav(29759, 31523, {4: 0.4, 1: 0.6})
        add(x[31523:31537], {4: 0.4, 1: 0.6}, 28)
        add(x[31537:31551], 1, 20)
        add(x[31551:31562], 1, 60, True)
        add(x[31562:31577], 1, 25, True)
    if index == 1:
        add(x[31537:31619], {1: 0.76, 2: 0.24}, 10)
        add(x[31518:31537], 5, 30)
        add(x[31619:31625], 5, 40)
        nav(31626, 35765, 4)
        add(x[35765:35769], 4, 60, True)
        add(x[35861:35865], 4, 60, True)
    if index == 2:
        add(x[35765:35769], 4, 40)
        add(x[35861:35869], 4, 40)
        add(x[31518:31537], {4: 0.6, 1: 0.4}, 20)
        add(x[31537:31551], 1, 20)
        add(x[31551:31577], 1, 60, True)
        add(x[35930:35940], 1, 60, True)
    if index == 3:
        add(x[31537:31619], {1: 0.76, 2: 0.24}, 10)
        add(x[31518:31537], 5, 30)
        add(x[31619:31625], 5, 40)
        nav(36011, 37154, {5: 0.5, 3: 0.5})
    return batches, summaries


def collect(args):
    x, s, a, _ = archive()
    n = [
        np.load(ROOT / f"confirm{name}.npy", mmap_mode="r")
        for name in ("P_hold22", "B_hold18")
    ]
    batches = []
    counts = []
    for j in range(args.start, args.start + len(args.sizes)):
        names = (
            ("walk9", "route9"),
            ("walk9", "field", "rock_walk", "west"),
            (),
            ("west",),
        )[j]
        batch, stats = examples(j, x, s, a, walks(names) if names else None, n)
        batches.extend(batch)
        counts.extend(stats)
    data = tuple(np.concatenate(v) for v in zip(*batches, strict=True))
    np.savez(ROOT / f"{args.name}.data.npz", *data, states=counts)
    return data, counts


def grow(args):
    if args.data:
        with np.load(ROOT / f"{args.data}.data.npz") as z:
            data = tuple(z[f"arr_{i}"] for i in range(5))
            counts = z["states"].tolist()
    else:
        data, counts = collect(args)
    print(counts, flush=True)
    # New codewords come from a separate, disjoint binary namespace.
    codes = unpack(np.random.default_rng(850).choice(255, 32, replace=False) + 1)
    # Prepare one directory at a time so centers never compete across stages.
    banks, prob, targets = [], [], []
    details = []
    for j, size in enumerate(args.sizes, args.start):
        sub = tuple(v[data[1] == j] for v in data)
        codes0 = np.vstack([codes[j:], codes[:j]])
        obs, c, y, m, future = sub
        out = prepare((obs, c - j, y, m, future - j), (size,), codes=codes0)
        banks.append(out[0])
        prob.append(out[1])
        targets.append(out[2])
        details.append(out[3])
    shared = ("initial", "coarse_cols")
    bank = {
        k: v if k in shared else np.concatenate([d[k] for d in banks])
        for k, v in banks[0].items()
    }
    base = dict(
        np.load(ROOT / f"{args.base}.npz" if args.base else CHECKPOINT / "memory.npz")
    )
    assert np.array_equal(base["coarse_cols"], bank["coarse_cols"])
    # Find the previously learned write on successful crossing replays.
    with experiment(
        args.name,
        "Fit post-Cut navigation, heal transfers and party recovery on live C.1 forks",
    ) as (lease, result):
        result.update(config=vars(args), states=counts, groups=details)
        optimize(
            args, bank, np.concatenate(prob), np.concatenate(targets), lease, result
        )
        if args.start == 0:
            pairs = set()
            for name in ("P_hold22", "B_hold18"):
                r = np.load(ROOT / f"confirm{name}.npy", mmap_mode="r")
                crossing = (
                    np.where((np.diff(r[:, 158:160], axis=0) != 0).any(1))[0][-1] + 1
                )
                pairs.add(address(base, r[crossing]))
            for e, j in sorted(pairs):
                base["gate"][e, j] = fit_gate(lease, base["context"][e], codes[0])
            result.update(transfer=sorted(pairs))
        bank["confirm"] = np.zeros((*bank["keys"].shape[:2], 2), "u1")
        for k, v in bank.items():
            if k not in shared:
                base[k] = np.concatenate([base[k], v])
        np.savez_compressed(ROOT / f"{args.name}.npz", **base)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("name")
    parser.add_argument("--data")
    parser.add_argument("--base")
    parser.add_argument("--start", type=int, default=0)
    parser.add_argument("--sizes", type=int, nargs="+", default=[32, 38, 6, 32])
    parser.add_argument("--seed", type=int, default=855)
    parser.add_argument("--updates", type=int, default=320)
    grow(parser.parse_args())
