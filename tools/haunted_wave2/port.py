"""Fit return-to-port values from Bill and the observed ship boarding event."""

from collections import Counter

import numpy as np

from gbxcule.rl.haunted_spec import load_checkpoint
from tools.haunted_wave1.critic import dynamics, location, modal
from tools.haunted_wave1.dagger import compress

from . import DEFAULT, ROOT, log
from .bridge import features
from .data import OLD, Graph


def collect(t):
    x, s, a, g = np.load(ROOT / "hist.npz").values()
    lo, hi = 21362, 24640
    s0 = s[lo:hi]
    base = dynamics(s0, a[lo : hi - 1])
    k = location(s)
    maps = np.unique(k[lo:hi] >> 16)
    target = base[(base[:, 2] >> 16 == 95) & (base[:, 0] >> 16 != 95)][0, 2]
    blocked = Counter()
    success = Counter()
    extra = []
    original = []
    more = []

    def add(obs, states, act, labels, learn=True):
        q = location(states)
        keep = (states[:-1, ..., 4] == 0) & np.isin(q[:-1] >> 16, maps)
        keep &= ~modal(obs.reshape(-1, 138)).reshape(act.shape)
        labels.append((obs[keep], q[:-1][keep]))
        if learn:
            # A post-Cut shortcut is not available on the first journey.
            # Keep only confirmed border transitions from this story phase.
            e = dynamics(states, act)
            src, button, dst = e.T
            code = dst - src
            valid = (
                (src >> 16 == dst >> 16)
                & np.isin(src >> 16, maps)
                & (code == np.take([0, 0, 0, 0, -1, 1, -256, 256], button))
            )
            extra.append(e[valid])
            bad = keep & (q[:-1] == q[1:]) & (act >= 4)
            blocked.update(zip(q[:-1][bad], act[bad], strict=True))
            success.update(zip(src[valid], button[valid], strict=True))

    add(x[lo : hi - 1], s0, a[lo : hi - 1], original, False)
    for n in (
        "latewalk",
        "survey",
        "lakeLive",
        "riverLive",
        "ridgeLive",
        "pulseLive",
        "swiftLive",
    ):
        d = np.load((OLD if n == "latewalk" else ROOT) / f"{n}.npz")
        use = (d["ids"] >= 21071) & (d["ids"] < 24651)
        add(d["obs"][:, use], d["s"][:, use], d["act"][:, use], more)
    for name in ("highP_hold22", "highP_18", "highB_hold18"):
        r = np.load(ROOT / f"{name}.npy")
        j = np.flatnonzero(r[:, 7] == 10)[0]
        r = r[j:]
        st = np.zeros((len(r), 5))
        st[:, :3] = r[:, 1:4] / 255
        st[:, 4] = r[:, 4]
        add(r[:-1, 8:146].astype("u1"), st, r[:-1, 6], more)
    costs = {
        pair: min(30, int(6 * n / (success[pair] + 3)))
        for pair, n in blocked.items()
        if n > 4
    }
    edges = np.vstack((base, *extra))
    critic = Graph(edges, costs)
    route = critic.actions(target)
    output = []

    def append(xx, yy, w, total):
        w = w.astype(float)
        for rest in [-1, 1]:
            z = features(t, xx, 10, rest)
            output.append(
                np.column_stack((z, np.eye(8)[yy], total * w / (w.sum() * 2))).astype(
                    "f4"
                )
            )

    stats = {}
    for name, parts, weight in [
        ("successful", original, 0.52),
        ("detours", more, 0.48),
    ]:
        views = np.vstack([p[0] for p in parts])
        loc = np.concatenate([p[1] for p in parts])
        labels = np.array([route.get(key, 0) for key in loc])
        idx = np.flatnonzero(labels > 0)
        stats[name] = [len(views), len(idx)]
        print(name, stats[name], len(route), flush=True)
        assert len(idx) > 0.65 * len(views)
        # Limit repeated attempted actions at walls. Retain variant screens
        # from takeover lanes and rare successful movement in each room.
        for room in np.unique(loc[idx] >> 16):
            use = idx[loc[idx] >> 16 == room]
            imp = {3: 4.0, 36: 2.0, 17: 2.0, 5: 2.0}.get(int(room), 1.0)
            z, b, w = compress((views[use], labels[use], np.ones(len(use))))
            append(z, b, w**0.4, weight * imp / 20)
    # A player can also open menus while control is held. Retain the
    # previous modal supervision with the same 138-byte student interface.
    dialog = np.load(ROOT / "lake.npz")["port_modal"]
    output.append(dialog)
    result = np.vstack(output)
    np.savez(ROOT / "port.npz", d10=result)
    log(
        name="port",
        kind="critic",
        hypothesis=(
            "Restrict inter-map warps to the pre-Cut phase and "
            "reprice collisions after the ticket"
        ),
        maps=maps.tolist(),
        edges=len(edges),
        coverage=stats,
        rows=len(result),
    )


if __name__ == "__main__":
    collect(load_checkpoint(DEFAULT)[1])
