"""Fit sparse visual latches from successful transitions and earlier screens."""

import numpy as np

from gbxcule.rl.haunted_spec import EMBED_GROUPS, load_checkpoint

from . import BASE, ROOT
from .critic import history

# Candidate linear features. These are indices in the V2c vector.
COLUMNS = [
    0,
    1,
    2,
    3,
    4,
    5,
    11,
    22,
    33,
    43,
    47,
    51,
    52,
    53,
    54,
    56,
    57,
    58,
    59,
    60,
    62,
    65,
    68,
    70,
    72,
    80,
    81,
    90,
    91,
    92,
    93,
    *range(94, 110),
]


def search(t, negatives, positives, rng, count):
    def embed(a):
        return t["embed"][EMBED_GROUPS, a][:, COLUMNS].astype(np.float32)

    neg = np.unique(embed(negatives), axis=0)
    pos = [embed(x) for x in positives]
    best, solution = 0, None
    for _ in range(count):
        source = pos[-1] if len(pos) > 2 else pos[0]
        x = source[rng.integers(len(source), size=192)]
        mask = rng.random(x.shape) < rng.uniform(0.08, 0.36, size=(len(x), 1))
        w = mask * np.sign(x) * (1 - 2 * (rng.random(x.shape) < 0.12))
        w = w.astype(np.float32)
        negmax = (neg @ w.T).max(0)
        k = np.floor(negmax / 127 + 1)
        good = (k <= 3) & (k >= 1)
        counts = np.stack([(p @ w.T >= k * 127).sum(0) for p in pos])
        score = counts.min(0) + np.minimum(20, k * 127 - negmax) * 0.02
        score -= w.astype(bool).sum(1) * 0.01
        j = np.argmax(score * good)
        if score[j] * good[j] > best:
            best = score[j]
            solution = (
                tuple(COLUMNS[a] for a in np.flatnonzero(w[j] > 0)),
                tuple(COLUMNS[a] for a in np.flatnonzero(w[j] < 0)),
                int(k[j]),
            )
    return solution


def main():
    _, t = load_checkpoint(BASE)
    o, _, _, _ = history()
    cold = [np.load(p) for p in sorted(ROOT.glob("baseline_*.npy"))]
    if not cold:
        raise ValueError("Record baseline first")
    earlier, later = [], []
    for c in cold:
        j = np.flatnonzero((c[:, 1] == 40) & (c[:, 7] == 2))[0]
        earlier.append(c[:j, 8:])
        later.append(c[j : j + 250, 8:])
    # The windows label candidate examples in the RL recording. At inference
    # only the fitted signed dot products and private memory remain.
    earlier.append(o[:285])
    later.append(o[302:454])
    rng = np.random.default_rng(830)
    print(search(t, np.vstack(earlier), later, rng, 600))
    neg = np.vstack([*earlier, *later, o[:2436]])
    print(search(t, neg, [o[2436:2467], o[4100:4180]], rng, 600))
    walk = np.load(ROOT / "walk.npz")
    extra = walk["obs"][:, walk["ids"] < 5624].reshape(-1, 138)[::8]
    neg = np.vstack([*earlier, *later, o[:5624], extra])
    print(search(t, neg, [o[5624:5696]], np.random.default_rng(830), 1500))


if __name__ == "__main__":
    main()
