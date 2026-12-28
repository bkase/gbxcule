"""Fit sparse signed visual classifiers to milestone windows of successful play."""

import json

import numpy as np

from gbxcule.rl.haunted_spec import load_checkpoint

from . import NORTH, ROOT, SOURCE, log

# Label windows in the training replay. These indices never enter a checkpoint.
WINDOWS = {
    "return": (302, 455),
    "first_heal": (2436, 2467),
    "boulder": (5624, 5696),
    "moon": (8644, 8684),
    "cascade": (13226, 13291),
    "assist": (21122, 21159),
    "pc": (21208, 21237),
    "ticket": (21323, 21365),
    "ship": (24611, 24651),
    "captain": (25846, 25945),
    "cut": (26410, 26475),
    "surge": (29010, 29075),
}


def embedding():
    _, t = load_checkpoint(NORTH)
    table = t["embed"].copy()
    # Increase separation of cursor, zero and the nonzero decimal digits.
    table[0, 237] = 70
    table[0, 246] = -96
    table[0, 247:256] = 60
    return table


def search(negative, positive, seed):
    """Hard-negative mining over ternary projections, integer threshold in 1..3."""
    rng = np.random.default_rng(seed)
    neg = negative.astype(np.float32)
    pos = positive.astype(np.float32)
    # Subsampled proposals are screened against the entire negative pool.
    hard = rng.choice(len(neg), size=768, replace=False)
    best = -np.inf
    answer = None
    for _ in range(80):
        x = pos[rng.integers(len(pos), size=768)]
        w = (rng.random(x.shape) < rng.uniform(0.07, 0.24, (len(x), 1))) * np.sign(x)
        w *= 1 - 2 * (rng.random(x.shape) < 0.13)
        if answer is not None:
            w[:384] = np.where(rng.random(x[:384].shape) < 0.08, w[:384], answer[0])
        peak = (neg[hard] @ w.T).max(0)
        thresholds = np.maximum(1, np.floor(peak / 127 + 1))
        counts = ((pos @ w.T) >= thresholds * 127).sum(0)
        quality = (
            counts * 2
            - w.astype(bool).sum(1) * 0.11
            + (127 * thresholds - peak).clip(max=40) * 0.02
        )
        quality[thresholds > 3] = -1e5
        top = np.argsort(-quality)[:40]
        scores = neg @ w[top].T
        k = np.maximum(1, np.floor(scores.max(0) / 127 + 1))
        counts = ((pos @ w[top].T) >= k * 127).sum(0)
        margins = 127 * k - scores.max(0)
        quality = (
            counts * 2 - w[top].astype(bool).sum(1) * 0.11 + margins.clip(max=40) * 0.02
        )
        quality[(k > 3) | (counts == 0)] = -1e5
        j = quality.argmax()
        if quality[j] > max(best, -1e4):
            best = quality[j]
            answer = w[top[j]].copy(), int(k[j]), int(counts[j]), int(margins[j])
        hard = np.r_[
            np.unique(scores.argmax(0)),
            rng.choice(hard, size=720, replace=False),
            rng.choice(len(neg), size=20),
        ]
    if answer is None:
        return []
    w, k, count, margin = answer
    return [
        np.flatnonzero(w > 0).tolist(),
        np.flatnonzero(w < 0).tolist(),
        k,
        count,
        margin,
    ]


def unique(x):
    flat = np.ascontiguousarray(x[:, :110])
    return np.unique(flat.view("V110")).view(np.uint8).reshape(-1, 110)


def main():
    x = np.load(ROOT / "hist.npz")["x"]
    emb = embedding()[0]
    old = SOURCE / "haunted_experiments"
    traces = []
    for name in ("northExtra", "northLong", "r6stress", "r8seed61", "cascadeShift"):
        for path in sorted(old.glob(f"{name}_*.npy")):
            if path.stat().st_size == 0:
                continue
            r = np.load(path, mmap_mode="r")
            traces.append(r[:, :118].astype(np.uint8))
    native = np.vstack(traces)
    early = native[np.isin(native[:, 7], [3, 4, 5]), 8:]
    survey = np.load(ROOT / "survey.npz")
    sx = survey["obs"]
    found = {}
    for j, (name, (lo, hi)) in enumerate(WINDOWS.items()):
        # Guard against early triggers using both native and sticky detours.
        ceiling = {0: [3, 4, 5], 1: [3, 4, 5], 2: [3, 4, 5, 2], 3: [3, 4, 5, 2, 1]}.get(
            j, []
        )
        pre = (
            early
            if j < 2
            else native[np.isin(native[:, 7], ceiling), 8:]
            if j < 4
            else native[
                ~np.isin(native[:, 1], [3, 35, 36, 65, 64])
                if j == 4
                else np.ones(len(native), bool),
                8:,
            ]
        )
        pos = x[lo:hi, :110]
        if j < 3:
            before, after = ((5, 2), (2, 1), (1, 0))[j]
            events = [
                (r, i)
                for r in traces
                for i in np.flatnonzero((r[:-1, 7] == before) & (r[1:, 7] == after)) + 1
                if r[i, 1] == (40, 58, 54)[j]
            ]
            pre = np.vstack([r[:i, 8:] for r, i in events])
            pos = np.vstack([pos, *[r[i : i + 6, 8:] for r, i in events]])
        if name == "cascade":
            pos = np.vstack(
                (
                    pos,
                    *[
                        r[i : i + 8, 8:]
                        for r in traces
                        for i in np.flatnonzero(
                            (r[:-1, 7] == 0) & (r[1:, 7] == 6) & (r[1:, 1] == 65)
                        )
                        + 1
                    ],
                )
            )
        if name == "moon":
            pos = np.vstack(
                (
                    pos,
                    *[
                        r[i : i + 8, 8:]
                        for r in traces
                        for i in np.flatnonzero((r[:-1, 1] == 15) & (r[1:, 1] == 59))[
                            :1
                        ]
                        + 4
                    ],
                )
            )
        off = sx[:, survey["ids"] < lo - 80, :110].reshape(-1, 110)
        neg = unique(np.vstack((x[:lo, :110], pre, off)))
        result = search(emb[neg], emb[pos], 2050 + j)
        print(name, len(pos), len(neg), result, flush=True)
        found[name] = result
        (ROOT / "cues.json").write_text(json.dumps(found))
    views = unique(
        np.vstack((x[:, :110], native[:, 8:], sx[:, :, :110].reshape(-1, 110)))
    )
    battle = (views[:, 105] == 133) & (views[:, 106] == 136)
    fighting = (views[:, 62] == 124) & (views[:, 72] == 124)
    found["battle"] = search(
        emb[views[~battle & ~fighting]], emb[views[battle][:240]], 5141
    )
    (ROOT / "cues.json").write_text(json.dumps(found))
    log(
        name="visual2",
        kind="fit",
        hypothesis="Separate reward dialogues from early and off-policy observations",
        fits=found,
    )


if __name__ == "__main__":
    main()
