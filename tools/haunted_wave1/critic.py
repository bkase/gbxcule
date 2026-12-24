"""Asymmetric, empirical action values for reaching the next rewarded transition.

Only actually observed state-action-next-state triples participate. No inferred
neighbors, coordinates of goals, collision queries, or scripted routes.
"""

import numpy as np

from tools.haunted_scaling.forks import archive
from tools.haunted_scaling.screen import observe, ppu

from . import ROOT
from .learn import COLUMNS


def history():
    w = archive("ram")
    # Stop after two badge transitions. Derive all curriculum boundaries from
    # achieved returns, never from target coordinates or a scripted path.
    flags = w[:, 8192 + 0x1356]
    badges = np.nonzero(np.diff(flags.astype(int)) > 0)[0] + 1
    end = badges[1] + 1
    w = w[:end]
    acts = archive("actions")[: end - 1]
    x = observe(ppu(w), np.r_[np.uint8(0), acts], 0, version="compact")
    r = w[:, 8192:16384]
    s = np.zeros((end, len(COLUMNS)), np.float32)
    s[:, :3] = r[:, [0x135E, 0x1362, 0x1361]] / 255
    s[:, 3] = (r[:, 0x109] >> 2) & 3
    s[:, 4] = r[:, 0x1057]
    s[:, 5] = flags[:end]
    s[:, 6] = r[:, 0x118C]
    s[:, 7] = r[:, 0x116C].astype(int) * 256 + r[:, 0x116D]
    s[:, 8] = r[:, 0x118D].astype(int) * 256 + r[:, 0x118E]
    recovered = (
        (s[1:, 7] == s[1:, 8])
        & (s[:-1, 7] < s[1:, 7])
        & (s[1:, 8] == s[:-1, 8])
        & (s[1:, 4] == 0)
    )
    heal = np.flatnonzero(recovered)[0] + 1
    return x, s, acts, np.r_[heal, badges[:2]]


def location(s):
    m, x, y = np.moveaxis(np.rint(s[..., :3] * 255).astype(np.int32), -1, 0)
    return (m << 16) | (x << 8) | y


def modal(x):
    # Battle, dialogue, blank and menu screens are learned separately.
    return (
        (x[:, 60] == 124) | (x[:, 110] == 0) | ((x[:, [5, 15, 25, 35]] == 124).all(1))
    )


def dynamics(s, a):
    keys = location(s)
    # During a warp Red can expose the new map with the OLD coordinates
    # for several decisions. Collapse these transients into the initiating
    # edge, or they spuriously connect unrelated rooms through the same key.
    change = (keys[1:] >> 16) != (keys[:-1] >> 16)
    first = keys[1:].copy()
    src = keys[:-1]
    live = (s[:-1, ..., 4] == 0) & (src != keys[1:]) & (a >= 4)
    for delay in range(1, 5):
        src0 = first[:-delay]
        dst = keys[1 + delay :]
        dist = abs((src0 & 255) - (dst & 255)) + abs(
            ((src0 >> 8) & 255) - ((dst >> 8) & 255)
        )
        warp = change[:-delay] & ((src0 >> 16) == (dst >> 16)) & (dist > 1)
        first[:-delay] = np.where(warp, dst, src0)
        change[:-delay] &= ~warp
        for i in range(1, delay + 1):
            live[i : len(live) - delay + i] &= ~warp
    # Drop unconfirmed changes at the end of a truncated detour.
    live[-4:] &= ~change[-4:]
    same = (src >> 16) == (first >> 16)
    delta = abs((src & 255) - (first & 255)) + abs(
        ((src >> 8) & 255) - ((first >> 8) & 255)
    )
    live &= ~same | (delta <= 2)
    return np.stack((keys[:-1][live], a[live], first[live]), 1)


class Value:
    def __init__(self, edges, terminal, costly=None):
        # Fit a discounted first-arrival objective. Filter rare stochastic
        # destinations by selecting the modal outcome of each observed pair.
        trips, count = np.unique(edges, axis=0, return_counts=True)
        order = count.argsort()[::-1]
        _, first = np.unique(trips[order, :2], axis=0, return_index=True)
        src, act, dst = trips[order[first]].T
        self.keys = np.unique(np.r_[src, dst, terminal])
        left, right = np.searchsorted(self.keys, [src, dst])
        discount = np.full(len(left), 0.995, np.float32)
        if costly is not None:
            # Recurrent collisions lower both desirability and action value.
            discount[np.isin(dst, costly[:, 0])] *= 0.85
            discount[np.isin(src * 8 + act, costly[:, 0] * 8 + costly[:, 1])] *= 0.7
        end = np.searchsorted(self.keys, terminal)
        v = np.zeros(len(self.keys), np.float32)
        v[end] = 1
        for _ in range(2048):
            update = v.copy()
            np.maximum.at(update, left, discount * v[right])
            if np.array_equal(update, v):
                break
            v = update
        self.q = np.zeros((len(v), 8), np.float32)
        self.q[left, act] = discount * v[right]
        self.q[end] = 0
        self.q[end, 1] = 1
        self.values = v

    def labels(self, keys):
        index = np.searchsorted(self.keys, keys).clip(max=len(self.keys) - 1)
        q = self.q[index].copy()
        q[self.keys[index] != keys] = 0
        return q


def build():
    x, s, a, goals = history()
    walk = np.load(ROOT / "walk.npz")
    states = walk["s"]
    obs = walk["obs"]
    edges = np.vstack((dynamics(s, a), dynamics(states, walk["act"])))
    idx = location(s)
    keys = location(states[:-1]).ravel()
    good = (states[:-1, :, 4].ravel() == 0) & ~modal(obs.reshape(-1, 138))
    data = {}
    for j, goal in enumerate(goals):
        critic = Value(edges, idx[goal])
        start = 0 if not j else goals[j - 1]
        sample = np.arange(start, goal)
        # The first stage includes both directions through the same towns.
        # Repeated visits are always relabeled by the same value function.
        sample = sample[(s[sample, 4] == 0) & ~modal(x[sample])]
        q = critic.labels(idx[sample])
        best = q.max(1)
        visit = best > 0
        print(
            "head",
            j,
            "milestone",
            goal,
            "support",
            visit.sum(),
            len(sample),
            "value range",
            best.min(),
            best.max(),
        )
        # Balance the optimal occupancy against real sticky detours. Downweight
        # remote regions belonging to future stages.
        off = (walk["ids"] < goal) & (walk["ids"] >= start)
        ids = np.flatnonzero(good & np.broadcast_to(off, obs.shape[:2]).ravel())
        q2 = critic.labels(keys[ids])
        use = q2.max(1) > 0
        rows = np.vstack((x[sample[visit]], obs.reshape(-1, 138)[ids[use]]))
        label = np.r_[q[visit].argmax(1), q2[use].argmax(1)]
        focus = np.arange(len(rows)) < visit.sum()
        # Collapse repeated frames and ignore nuisance sprite ordering.
        features = np.column_stack((rows[:, :110], label))
        _, i = np.unique(features, axis=0, return_index=True)
        data[f"x{j}"] = rows[i]
        data[f"y{j}"] = label[i]
        data[f"w{j}"] = np.where(focus[i], 10.0, 1.0) * np.where(
            label[i] == 1, 5.0, 1.0
        )
        data[f"keys{j}"] = critic.keys
        data[f"q{j}"] = critic.q
        print(
            "unique",
            len(i),
            "archive",
            focus[i].sum(),
            "action hist",
            np.bincount(label[i]),
        )
    np.savez_compressed(ROOT / "value.npz", **data)


if __name__ == "__main__":
    build()
