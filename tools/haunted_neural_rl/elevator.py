"""Distill repeated, aliased elevator observations into a recurrent skill."""

import argparse

import numpy as np

from . import ROOT
from .critic import archive
from .garden import append
from .gpu import experiment
from .model import unpack
from .replay import address, fit
from .train import optimize, prepare
from .transfer import fit_gate


def train(args):
    w = dict(np.load(ROOT / f"{args.base}.npz"))
    r = np.load(ROOT / "lift2P.npy")
    x, s, a, _ = archive()
    # Three identical observations at distinct selection depths. Learn
    # their context assignments from the archived button and cursor trace.
    codes = unpack([100, 101, 102, 197])
    inputs = np.array([43043, 43048, 43049, 43050, 43059, 43061, 43062, 43063, 43064])
    stage = np.array([0, 1, 2, 2, 2, 2, 2, 2, 2])
    target = np.array([1, 2, 2, 2, 2, 2, 3, 3, 3])
    buttons = a[inputs].copy()
    buttons[stage == 2] = 7
    buttons[target == 3] = 4
    obs = x[inputs]
    assert (x[43042, :110] == x[43043, :110]).all() and (
        x[43043, :110] == x[43048, :110]
    ).all()
    # Counterexamples from the interrupted attempts prevent a blind advance.
    data = (obs, stage, np.eye(8)[buttons], np.ones(len(obs)), target)
    bank, prob, future, details = prepare(data, (1, 1, 1), codes=codes)
    bank["confirm"] = np.zeros((*bank["keys"].shape[:2], 2), "u1")
    e, j = address(w, r[355])
    # Reintroduce the competing dialogue centroid as a hard negative
    # alongside the uncompressed floor prompt.
    w["keys"][e, 61] = w["keys"][e, j]
    w["value"][e, 61] = w["value"][e, j]
    w["keys"][e, j] = r[355, 8 + w["cols"][e]]
    w["value"][e, j] = fit(w, e, np.eye(8)[a[43042]], args.seed)
    # Reset the uncertain interaction mixture now that the exit has its
    # own contrastive targets.
    m, q = address(w, r[351])
    w["value"][m, q] = fit(w, m, np.eye(8)[a[43036]], args.seed)
    with experiment(
        args.name, "Learn the hidden cursor state on repeated elevator observations"
    ) as (lease, result):
        optimize(args, bank, prob, future, lease, result)
        w["gate"][e, j] = fit_gate(lease, w["context"][e], codes[0])
        append(w, bank)
        result.update(config=vars(args), group=details, transfer=[e, j])
        np.savez_compressed(ROOT / f"{args.name}.npz", **w)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("name")
    p.add_argument("base")
    p.add_argument("--seed", type=int, default=193)
    p.add_argument("--updates", type=int, default=240)
    train(p.parse_args())
