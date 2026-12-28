"""Offline hard-negative mining on training-only emulator outcomes."""

import argparse
from pathlib import Path

import numpy as np

from . import CHECKPOINT, log


def separator(yes, no, width):
    # One-hot token embedding. Greedy coordinate descent on the exponential
    # margin loss, upweighting the hardest negative after each new weight.
    template = yes[0]
    candidates = np.all(yes == template, axis=0)
    differences = (no != template).astype("f4")
    difficulty = np.ones(len(no), "f4")
    columns = []
    for _ in range(width):
        score = difficulty @ differences
        score[~candidates] = -1
        j = score.argmax()
        columns.append(j)
        candidates[j] = False
        difficulty *= np.where(differences[:, j], 0.01, 1)
    neg = width - differences[:, columns].sum(1)
    return np.stack((columns, template[columns]), 1).astype("u1"), int(neg.max()) + 1


def match(x, key):
    return (x[..., key[:, 0]] == key[:, 1]).sum(-1)


def gates(root):
    streams = [
        np.load(root / f"{n}.npy", mmap_mode="r")
        for n in ("cutB_hold18", "cutP_hold22", "cutP_18", "cutB_select", "cutP_clean")
    ]
    healing, outside, learned, other = [], [], [], []
    for r in streams:
        x = r[:, 8:118].astype("u1")
        center = np.isin(r[:, 1], [58, 64, 89])
        gain = np.r_[
            False, (np.diff(r[:, 147]) > 0) & (np.diff(r[:, 149:153].sum(1)) > 0)
        ]
        healed = center & gain & (r[:, 147] == r[:, 148])
        dist = (x[center, None] != x[healed]).sum(-1).min(1)
        healing.append(x[center][dist <= 15])
        outside.extend([x[~center], x[center][dist > 15]])
        cut = (r[:, 153:157] == 15).any(1)
        if cut.any():
            k = np.flatnonzero(cut)[0]
            learned.append(x[k : k + 9])
        other.append(x[(r[:, 7] == 11) & ~cut])
    heal, threshold = separator(np.vstack(healing), np.vstack(outside), 7)
    # Multiple-instance supervision. Select the offset with the largest
    # separation following a move acquisition across all three trajectories.
    negatives = np.vstack(other)
    loss, offset, cut = min(
        (bias, i, key)
        for i, batch in enumerate(np.stack(learned, 1))
        for key, bias in [separator(batch, negatives, 20)]
    )
    if loss > len(cut) or threshold > len(heal):
        raise ValueError("Overlapping positive and negative windows")
    CHECKPOINT.mkdir(exist_ok=True, parents=True)
    np.savez(
        CHECKPOINT / "gates.npz",
        restore=heal,
        complete=cut,
        thresholds=np.array([threshold, loss], "u1"),
    )
    log(
        "events",
        "Fit sparse associative keys directly to HP/PP and move gains",
        positives=[len(np.vstack(healing)), len(learned)],
        offset=offset,
        thresholds=[threshold, loss],
        widths=[len(heal), len(cut)],
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    gates(p.parse_args().root)
