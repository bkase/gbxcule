"""Train a reusable field move memory and a new post-crossing directory."""

import argparse

import numpy as np

from tools.haunted_wave1.critic import Value, location

from . import ROOT
from .anchor import anchors, memory
from .critic import archive, unique
from .gpu import experiment
from .growth import walks
from .model import unpack
from .train import nearest, optimize, prepare
from .transfer import fit_gate


def route(w, obs, code):
    eligible = np.flatnonzero((w["context"] @ (1 << np.arange(16))) == code)
    e = eligible[nearest(obs[:, w["coarse_cols"]], w["coarse"][eligible])]
    j = (
        (np.take_along_axis(obs, w["cols"][e], axis=1)[:, None] == w["keys"][e])
        .sum(-1)
        .argmax(1)
    )
    return e, j


def append(w, src):
    for k in src:
        if k not in ("initial", "coarse_cols"):
            w[k] = np.concatenate((w[k], src[k]))


def balanced(w, sharp, e, actions):
    for name in ("up", "head"):
        w[name][e] = sharp[name][0]
    value = sharp["value"][0]
    logits = (value @ w["up"][e] >= 0).astype(int) @ w["head"][e] * 0.51
    best = (logits - np.log(np.exp(logits).sum(1))[:, None]).argmax(0)
    w["value"][e] = value[best[actions]]


def build(args):
    x, s, a, _ = archive()
    w = dict(np.load(ROOT / f"{args.base}.npz"))
    sharp = dict(np.load(ROOT / "sharp.npz"))
    k = location(s)
    # Last successful approaches, discarding excursions to previously visited states.
    ids, labels = anchors(k, a, 37133, 39721)
    ids = np.r_[ids, 39721, 39722, 39723]
    labels = np.r_[labels, 4, 4, 1]
    obs, edges = walks(["gym4", "west"])
    pos = k[ids]
    value = Value(
        np.vstack(
            (edges, np.column_stack([pos, np.ones_like(pos), np.full_like(pos, -1)]))
        ),
        -1,
    )
    action = value.labels(edges[:, 0]).argmax(1)
    r = np.flatnonzero(action >= 4)
    r = r[unique(obs[r, :90])]
    # Copy interrupted dialogue from the same engine, preserving the approach.
    dialog = x[ids].copy()
    dialog[:, 60:110] = np.load(ROOT / "retry3P.npy")[-1, 68:118]
    fights = x[37216:40236][s[37216:40236, 4] > 0]
    fights = fights[unique(fights[:, :90])]
    screens = np.vstack((x[ids], obs[r], dialog, fights)).astype("u1")
    act = np.r_[labels, action[r], np.full(len(ids), 2), np.ones(len(fights), int)]
    mass = np.repeat([10000, 1, 15, 15], [len(ids), len(r), len(ids), len(fights)])
    ctx = np.zeros(len(screens), int)
    codes = unpack([args.gym])
    bank, _, _, _ = prepare(
        (screens, ctx, np.eye(8)[act], mass, ctx), (args.size,), codes=codes
    )
    n = len(bank["keys"])
    for name in ("up", "head", "gate", "value", "confirm"):
        bank[name] = np.zeros_like(w[name][:n])
    append(w, bank)
    changed, hits = memory(w, args.gym, screens, act, mass, [], args.seed, sharp)
    foe = int(np.bincount(route(w, fights, args.gym)[0]).argmax())
    # Prefer the super-effective attack observed in the encounter curriculum.
    combat = np.load(ROOT / "evade1.npz")
    for name in ("cols", "keys"):
        w[name][foe] = combat[name][108]
    targets = np.full(64, 2)
    targets[:7] = [1, 6, 4, 6, 5, 1, 4]
    targets[7:47] = 5
    balanced(w, sharp, foe, targets)
    # The nurse dialogue has a single successful answer. Sharpen those
    # targets, retaining the previously learned departure distribution.
    nurse = route(w, x[35909:35919], 171)[0][0]
    out = (
        (w["value"][nurse] @ w["up"][nurse] >= 0).astype(int) @ w["head"][nurse]
    ).argmax(1)
    balanced(w, sharp, nurse, np.where(out == 2, 1, out))
    # Learn a joint support which distinguishes each pair of pre/post
    # observations. The only supervision is two successful trajectories.
    before = np.array([36784, 37057, 38592])
    after = np.array([36794, 37131, 38637])
    inputs = np.r_[before, after, 36785:36794, 37125:37131, 38625:38637]
    views = x[inputs, :110]
    first = np.load(ROOT / "garden1P.npy")[703, 8:118].astype("u1")
    contrast = first != x[36786, :110]
    views = np.vstack((views, first))
    importance = (
        contrast * 1000
        + (x[before, :110] != x[after, :110]).sum(0) * 1000
        + np.sum(views[1:] != views[:-1], 0)
    )
    cols = np.sort(np.argsort(-importance, kind="stable")[:70])
    actions = np.ones(len(views), int)
    actions[-1] = 5
    actions[:3] = a[before]
    actions[3:6] = a[after]
    assert (actions[:3] == 3).all()
    ctx = unpack(args.cut)
    labels = np.resize(actions, 64)
    sub = dict(
        context=ctx[None],
        cols=cols[None].astype("i4"),
        keys=np.resize(views[:, cols], (1, 64, 70)),
        coarse=x[before[:1]][:, w["coarse_cols"]],
        confirm=np.zeros((1, 64, 2), "u1"),
    )
    with experiment(
        args.name,
        "Transfer Cut to three demonstrations and fit the gym approach",
    ) as (lease, result):
        optimize(
            args,
            sub,
            np.eye(8, dtype="f4")[labels][None],
            np.tile(ctx, (1, 64, 1)),
            lease,
            result,
        )
        pairs = []
        for t, src, dst, j in zip(
            before,
            (171, 171, args.gym),
            (171, args.gym, args.gym),
            range(3, 6),
            strict=True,
        ):
            e, row = route(w, x[t : t + 1], src)
            pairs.append([int(e[0]), int(row[0])])
            w["gate"][e, row] = fit_gate(lease, unpack(src), ctx)
            sub["gate"][0, j] = fit_gate(lease, ctx, unpack(dst))
        append(w, sub)
        result.update(
            config=vars(args),
            hits=hits,
            nav=len(ids),
            transfer=pairs,
            foe=foe,
            changed=changed,
        )
        np.savez_compressed(ROOT / f"{args.name}.npz", **w)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("name")
    p.add_argument("base")
    p.add_argument("--gym", type=int, default=182)
    p.add_argument("--cut", type=int, default=125)
    p.add_argument("--size", type=int, default=20)
    p.add_argument("--seed", type=int, default=115)
    p.add_argument("--updates", type=int, default=280)
    build(p.parse_args())
