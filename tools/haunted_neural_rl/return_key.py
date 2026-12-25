"""Transfer a recurrent state from successful first visits to later failures."""

import argparse

import numpy as np

from gbxcule.rl.haunted_spec import load_checkpoint
from tools.haunted_wave2 import DEFAULT
from tools.haunted_wave2.model import encode

from . import CHECKPOINT, ROOT, log
from .fit import match, separator


def states(t, x, w):
    """Batched sparse prefix projection with the fitted restoration embedding."""
    enc = encode(t, x)
    enc[:, 121] = np.where(match(x, w["restore"]) >= w["thresholds"][0], 127, -127)
    rms = np.sqrt(np.floor(np.square(enc).mean(1)) + 1).astype(int)[:, None]
    norm = np.sign(enc) * ((abs(enc) * 127 + 4 * rms) // (8 * rms))
    rows = np.flatnonzero(t["state_in"].any(1))
    delta = (norm @ t["state_in"][rows].astype(np.int32).T) * t["state_in_scale"][rows]
    delta = np.sign(delta) * ((abs(delta) + 128) // 256)
    assert (rows >= 96).all()
    h = np.zeros((len(x) + 1, len(rows)), np.int32)
    for i, d in enumerate(delta):
        prev = h[i]
        h[i + 1] = np.clip(
            d + np.sign(prev) * ((abs(prev) * 240 + 128) // 256), -127, 127
        )
    return rows, h[1:]


def fit(args):
    with np.load(CHECKPOINT / "gates.npz") as z:
        w = dict(z)
    _, t = load_checkpoint(DEFAULT)
    r = np.load(ROOT / f"{args.failed}.npy")
    # The dominant repeated screen after a negative outcome is the query.
    tail = r[-2000:]
    expert = np.bincount(tail[:, 7]).argmax()
    area = np.bincount(tail[:, 1]).argmax()
    images, counts = np.unique(tail[:, 8:118], axis=0, return_counts=True)
    positives = images[counts.argsort()[::-1][:2]]
    failed = (r[:, 7] == expert) & (r[:, 1] == area)
    start = np.flatnonzero(failed)[0]
    good = r[:start, 1] == area
    cols, h = states(t, r[: start + 400, 8:146], w)
    # Learn the minimal RESET transfer from the two empirical context modes.
    source = np.median(h[start:][failed[start : start + 400]], axis=0)
    target = np.median(h[:start][good], axis=0)
    reset = cols[(source != 0) & (target == 0)]
    negatives = [r[(r[:, 7] == expert) & ~failed, 8:118]]
    for name in args.protect:
        run = np.load(ROOT / f"{name}.npy")
        negatives.append(run[run[:, 7] == expert, 8:118])
    key, bound = separator(positives, np.vstack(negatives), 16)
    threshold = bound + args.margin
    if threshold > len(key) or not len(reset):
        raise ValueError("No separable reset command")
    w.update(
        recover=key,
        reset=reset.astype("u1"),
        recover_expert=expert,
        recover_threshold=threshold,
    )
    np.savez(CHECKPOINT / "gates.npz", **w)
    log(
        args.name,
        "Recall successful pre-loss recurrent state on a repeated failure",
        config=vars(args),
        expert=int(expert),
        cells=reset.tolist(),
        threshold=threshold,
        hits=int((match(r[failed, 8:118], key) >= threshold).sum()),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("name")
    p.add_argument("--failed", default="panel_hold5")
    p.add_argument(
        "--protect",
        nargs="+",
        default=["panel_hold23", "finalP_hold22", "finalB_hold18"],
    )
    p.add_argument("--margin", type=int, default=0)
    fit(p.parse_args())
