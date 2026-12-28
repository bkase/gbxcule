"""Supervised contrastive menu prototypes and QAT of an encounter specialist."""

import argparse

import numpy as np

from . import ROOT
from .critic import archive, unique
from .gpu import experiment
from .model import BASE
from .train import cluster, optimize


def samples():
    x = archive()[0]
    late = np.load(ROOT / "cave3P.npy")[:, 8:146].astype("u1")
    old = np.load(ROOT / "confirmP_hold22.npy")[:, 8:146].astype("u1")
    # Discover the cursor support from adjacent demonstrations where the
    # player changed selections. Include both horizontal and vertical moves.
    combat = x[[247, 248, 10757, 253]]
    pairs = np.array([[247, 248], [252, 253], [10756, 10757]])
    panel = np.flatnonzero((x[pairs[:, 0]] != x[pairs[:, 1]]).any(0)[:110])
    fight = np.repeat(late[1696:1697], 4, axis=0)
    fight[:, panel] = combat[:, panel]
    moves = np.stack((old[61391], old[61392], late[447], late[335]))
    cursor = np.flatnonzero((moves[:, 95:110] != moves[0, 95:110]).any(0)) + 95
    # Use the product-code support from the separately fitted PP specialist.
    with np.load(ROOT / "cave3.npz") as source:
        pp = source["cols"][70, :2]
        product = np.unique(source["keys"][70, :, :2], axis=0)
    # The sequence starts with the exhausted example then Bide, Ember, Leer.
    cut = np.repeat(moves[:1], len(product), axis=0)
    cut[:, pp] = product
    empty = (cut[:, pp] == moves[0, pp]).all(1)
    assert empty.sum() == 1
    # Base HUD, repeated contrastive directions and one column from each
    # of the remaining views. No learned support from a map or position.
    focus = np.r_[panel, cursor, pp]
    cols = np.r_[np.arange(60, 90), np.arange(94, 110), np.resize(focus, 24)].astype(
        "i4"
    )
    return fight, moves, cut, empty, cols, old


def train(args):
    w = dict(np.load(ROOT / f"{args.base}.npz"))
    fight, moves, cut, empty, cols, old = samples()
    r = np.load(ROOT / "cave3P.npy")
    live = r[(r[:, 4] > 0) & (r[:, 1] == 82)]
    e = int(np.bincount(live[:, 7]).argmax()) - BASE
    assert not w["gate"][e].any()
    observed = live[:, 8:146].astype("u1")
    index = unique(observed[:, cols])
    party = old[-1000:][unique(old[-1000:, cols])][:5]
    anchors = np.vstack((fight, moves[1:], cut, party))
    keys = anchors[:, cols]
    neg = observed[index][:, cols]
    neg = neg[(neg[:, None] != keys).sum(-1).min(1) > 4]
    general = cluster(neg, np.ones(len(neg)), 64 - len(keys))
    w["keys"][e] = np.vstack([keys, general])
    w["cols"][e] = cols
    targets = np.zeros((1, 64, 8), "f4")
    p = targets[0]
    p[0, [1, 7]] = [1 - args.escape, args.escape]
    p[1, [5, 6]] = [0.95, 0.05]
    p[2, 4] = 1
    p[3, [1, 6]] = [0.78, 0.22]
    p[4, 5] = p[5, 1] = p[6, 4] = 1
    i = 7 + len(cut)
    p[np.arange(7, i), np.where(empty, 5, 1)] = 1
    p[i : len(keys), 2] = 1
    p[len(keys) :, [1, 2]] = [0.47, 0.53]
    bank = {"context": w["context"][e : e + 1]}
    future = np.tile(w["context"][e], (1, 64, 1))
    with experiment(
        args.name,
        "Fit a cursor-sensitive escape and PP policy from replays",
    ) as (lease, result):
        result.update(
            config=vars(args),
            expert=e + BASE,
            contrasts=cols[46:].tolist(),
            anchors=len(keys),
        )
        optimize(args, bank, targets, future, lease, result)
        for k in ("value", "up", "head"):
            w[k][e] = bank[k][0]
        np.savez_compressed(ROOT / f"{args.name}.npz", **w)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("name")
    p.add_argument("base")
    p.add_argument("--escape", type=float, default=0.82)
    p.add_argument("--seed", type=int, default=793)
    p.add_argument("--updates", type=int, default=300)
    train(p.parse_args())
