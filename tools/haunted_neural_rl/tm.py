"""Fit recurrent menu choices on a SELECT demonstration of replacing Bide."""

import argparse

import numpy as np

from . import HERE, ROOT
from .garden import append, balanced
from .gpu import experiment
from .model import unpack
from .replay import address
from .train import prepare
from .transfer import fit_gate


def train(args):
    w = dict(np.load(ROOT / f"{args.base}.npz"))
    r = np.load(ROOT / "tower8P.npy")
    demo = np.load(HERE / "demos" / "dig_demo.npz")
    x, a = demo["x"][:-1].copy(), demo["a"]
    # Only split identical menu observations with different demonstrated
    # continuations. Movement resumes after the menu has closed.
    codes = unpack([116, 117, 118, 119, 120, 114])
    split = [2, 3, 35, 36]
    stage = np.searchsorted(split, np.arange(len(a)), side="right")
    labels = np.r_[stage[1:], 5]
    assert len(a) == 49
    x[0] = r[1184, 8:146]
    extra = np.vstack(
        [
            np.load(ROOT / "dig2P.npy")[163, 8:146],
            np.load(ROOT / "dig2B.npy")[3146, 8:146],
        ]
    )
    x = np.vstack([x, extra]).astype("u1")
    stage = np.r_[stage, 2, 4]
    labels = np.r_[labels, 2, 4]
    a = np.r_[a, 1, 2]
    # Replace the demonstration backdrop with the new approach and
    # contrast the returning bag with the main menu.
    backdrop = demo["x"][0]
    x = np.where((x == backdrop) & (np.arange(138) < 90), r[1184, 8:146], x).astype(
        "u1"
    )
    x[0] = r[1184, 8:146]
    x = np.vstack([x, r[1184, 8:146]]).astype("u1")
    stage = np.r_[stage, 4]
    labels = np.r_[labels, 5]
    a = np.r_[a, 2]
    data = (x, stage, np.eye(8)[a], np.ones(len(x)), labels)
    bank, prob, future, details = prepare(data, (1,) * 5, codes=codes)
    bank["confirm"] = np.zeros((*bank["keys"].shape[:2], 2), "u1")
    n = len(w["keys"])
    for key in ("up", "head", "value", "gate"):
        bank[key] = np.zeros_like(w[key][:5])
    append(w, bank)
    e, j = address(w, r[1183])
    sharp = dict(np.load(ROOT / "sharp.npz"))
    with experiment(
        args.name, "Imitate SELECT demonstration and train a PP-efficient attack"
    ) as (lease, result):
        w["gate"][e, j] = fit_gate(lease, w["context"][e], codes[0])
        for i in range(5):
            balanced(
                w,
                sharp if i else dict(np.load(ROOT / "balanced.npz")),
                n + i,
                prob[i].argmax(1),
            )
            for dst in np.unique(future[i], axis=0):
                if np.array_equal(dst, codes[i]):
                    continue
                rows = (future[i] == dst).all(1)
                w["gate"][n + i, rows] = fit_gate(lease, codes[i], dst)
        for h in (301, 302):
            failed = np.load(ROOT / "dig3P.npy")
            pp = [2749, 2784, 2819, 2855, 2892, 2927, 2965, 3001, 3037, 3073, 3109]
            w["keys"][h, 11:22] = failed[pp, 8:146][:, w["cols"][h]]
            w["value"][h, 11:21] = w["value"][h, 5]
            w["value"][h, 21] = w["value"][h, 4]
        result.update(config=vars(args), group=details, sps=24 / lease.total)
        np.savez_compressed(ROOT / f"{args.name}.npz", **w)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("name")
    p.add_argument("base")
    train(p.parse_args())
