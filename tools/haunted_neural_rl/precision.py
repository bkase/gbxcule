"""Fit dense motion clusters with exact separation of demonstrated turns."""

import argparse

import numpy as np

from tools.haunted_wave1.critic import location

from . import ROOT, log
from .anchor import anchors
from .critic import archive
from .garden import balanced, route
from .train import cluster, nearest


def train(args):
    w = dict(np.load(ROOT / f"{args.base}.npz"))
    x, s, a, _ = archive()
    ids, t = anchors(location(s), a, 41350, 42314)
    r = np.load(ROOT / "key8P.npy")
    # Include the actual transition frames and noncanonical approaches.
    indices = np.r_[np.arange(459, 484), np.arange(484, 492)]
    v = np.vstack((x[ids], r[indices, 8:146])).astype("u1")
    act = np.r_[t, r[indices, 6]]
    act[-1] = 5
    e, _ = route(w, v, 191)
    exits = []
    for h in np.unique(e[: len(ids)][ids > 41414]):
        z = v[e == h, :110]
        labels = act[e == h]
        # Discard duplicate or redundant samples before quantizing.
        _, keep = np.unique(z, axis=0, return_index=True)
        z, labels = z[keep], labels[keep]
        freq = np.array(
            [1 - (np.bincount(c) / len(z)) @ (np.bincount(c) / len(z)) for c in z.T]
        )
        diff = (z[None] != z[:, None]).reshape(-1, 110)
        weight = (labels[None] != labels[:, None]).ravel().astype("f4")
        cols = []
        for _ in range(70):
            score = weight @ diff + freq * 0.01
            score[cols] = -1
            i = score.argmax()
            cols.append(i)
            weight *= np.where(diff[:, i], 0.2, 1)
        cols = np.sort(cols)
        w["cols"][h] = cols
        d = z[:, cols]
        fit = d[:64] if len(d) <= 64 else cluster(d, np.ones(len(d)), 64)
        target = labels[nearest(fit, d)]
        if len(fit) < 64:
            overlay = z.copy()
            overlay[:, 60:110] = np.load(ROOT / "retry3P.npy")[-1, 68:118]
            dialog = cluster(overlay[:, cols], np.ones(len(overlay)), 64 - len(fit))
            target = np.r_[target, np.full(len(dialog), 2)]
            fit = np.vstack([fit, dialog])
        w["keys"][h] = fit
        balanced(w, dict(np.load(ROOT / "sharp.npz")), h, target)
        exits.append([int(h), len(z), int((target[nearest(d, fit)] == labels).sum())])
    np.savez_compressed(ROOT / f"{args.name}.npz", **w)
    log(
        args.name,
        "Learn a projection separating spinner and corridor views",
        config=vars(args),
        fits=exits,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("name")
    p.add_argument("base")
    train(p.parse_args())
