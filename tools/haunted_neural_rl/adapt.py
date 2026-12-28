"""DAgger on post-battle states with an empirical navigation critic."""

import argparse
from collections import defaultdict

import numpy as np

from tools.haunted_wave1.critic import Value, dynamics, location

from . import ROOT, log
from .critic import archive
from .model import BASE, GAIN
from .replay import fit


def critic(tunnel):
    _, s, a, _ = archive()
    d = np.load(ROOT / "route9.npz")
    edges = dynamics(d["s"], d["act"])
    src, btn, dst = edges.T
    local = ((src >> 16) == (dst >> 16)) & (
        (dst - src) == np.take([0, 0, 0, 0, -1, 1, -256, 256], btn)
    )
    k = location(s)
    # Some moves finish on a release. Infer the causal direction from
    # observed unit displacements, never from static collision or map data.
    goal = 31805 if tunnel else 31509
    demo = dynamics(s[29759 : goal + 5], a[29759 : goal + 4])
    src, dst = k[29759:goal], k[29760 : goal + 1]
    delta = np.array([-1, 1, -256, 256])
    keep = np.isin(dst - src, delta) & (src >> 16 == dst >> 16)
    act = ((dst - src)[keep, None] == delta).argmax(1) + 4
    extra = np.stack([src[keep], act, dst[keep]], 1)
    return Value(np.vstack([demo, edges[local], extra]), k[goal])


def adapt(args):
    w = dict(np.load(ROOT / f"{args.base}.npz"))
    value = critic(args.tunnel)
    r = np.load(ROOT / f"{args.base}.npy")

    def pair(row):
        e = int(row[10]) - BASE
        j = (row[14:][w["cols"][e]] == w["keys"][e]).sum(1).argmax()
        return e, int(j)

    protect = {pair(row) for row in r[: args.start]}
    groups = defaultdict(list)
    for row in r[args.start :]:
        key = pair(row)
        if key not in protect and not w["gate"][key].any():
            groups[key].append(row)
    changes = []
    for (e, j), rows in groups.items():
        if len(rows) < args.repeat:
            continue
        before = np.stack(rows)
        pos = before[:, 1] * 65536 + before[:, 2] * 256 + before[:, 3]
        best = value.labels(pos).argmax(1)
        p = np.zeros(8)
        if (before[:, 4] > 0).mean() > 0.5 or args.interaction:
            p[[0, 1, 2, 4]] = [0.06, 0.78, 0.08, 0.08]
        elif np.any(best >= 4):
            p = np.bincount(best[best >= 4], minlength=8).astype(float)
            p /= p.sum()
            p[4:] += 0.018
            p[1] += 0.04
        else:
            p[4:] = 0.2
            p[1] = 0.2
        p /= p.sum()
        w["value"][e, j] = fit(w, e, p, args.seed)
        h = (w["value"][e, j] @ w["up"][e] >= 0).astype("i2")
        changes.append(
            [e, j, len(rows), p.round(3).tolist(), (h @ w["head"][e] * GAIN).tolist()]
        )
    np.savez_compressed(ROOT / f"{args.name}.npz", **w)
    log(
        args.name,
        "Train away from stationary visits using fitted Route 10 returns",
        config=vars(args),
        changes=changes,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("name")
    p.add_argument("base")
    p.add_argument("--start", type=int, default=210)
    p.add_argument("--repeat", type=int, default=15)
    p.add_argument("--tunnel", action="store_true")
    p.add_argument("--interaction", action="store_true")
    p.add_argument("--seed", type=int, default=24)
    adapt(p.parse_args())
