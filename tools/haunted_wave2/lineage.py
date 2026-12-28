"""Reconstruct the bank transfers and cue revisions between learning rounds.

Each input is an offline checkpoint, never a running game's memory. The final
manifest is self-contained and does not require access to the training cache.
"""

import argparse

import numpy as np

from gbxcule.rl.haunted_spec import GELU_LUT, load_checkpoint, save_checkpoint
from tools.haunted_wave1.student import features as mentor_features

from . import NORTH, ROOT
from .bridge import CFG, base
from .data import norm, records
from .evasion import extend
from .specialist import widen

PARAMS = ("up", "up_scale", "down", "down_scale")


def copy_bank(t, src, idx):
    for k in PARAMS:
        t[k][0, idx] = src[k][0, idx]


def bridge():
    _, u = load_checkpoint(NORTH)
    t = base()
    for k in PARAMS:
        t[k][0, 7:] = t[k][0, 6]
    for k in (*PARAMS, "router"):
        t[k][0, [8, 6]] = t[k][0, [6, 8]]
    t["up"][0, :6] = u["up"][0, :6]
    t["up"][0, :6, :, 112:120] = 0
    t["enc"][127] = u["enc"][127]
    t["enc"][121:123] = u["enc"][121:123]
    t["enc"][104, 94] = 1
    t["embed"][:] = u["embed"]
    t["embed"][0, 246] = -64
    t["state_out_scale"][105] = 640
    return CFG, t


def shrink(t, j, limit=7700):
    """Drop units by calibration RMS times output fan-out per SM83 input."""
    _, old = load_checkpoint(NORTH)
    u = t["up"][0, j]
    d = t["down"][0, j]
    for row in u:
        same = [107, 110, 111]
        pos = np.flatnonzero(row[same] > 0)
        neg = np.flatnonzero(row[same] < 0)
        if len(pos) and len(neg):
            row[np.take(same, [pos[0], neg[0]])] = 0
    seen = np.vstack(
        [
            r[r[:, 7] == j][:2600, 8:].astype("u1")
            for r in records("r8eval", "northExtra", "q6eval", "cascadeShift")
        ]
    )
    z = mentor_features(old, seen, 2 - j)
    z[:, 115] = 0
    y = norm(z) @ u.T * t["up_scale"][0, j]
    h = GELU_LUT[
        (np.sign(y) * np.floor((np.abs(y) + 128) / 256)).clip(-127, 127).astype(int)
    ].astype(np.float32)
    utility = (
        np.sqrt((h * h).mean(0)) * np.abs(d).sum(0) / np.maximum(np.abs(u).sum(1), 10)
    )
    for i in np.argsort(utility):
        if np.count_nonzero(u) <= limit:
            break
        u[i] = 0
        d[:, i] = 0


def pulse():
    _, t = load_checkpoint(ROOT / "laket")
    _, b = bridge()
    copy_bank(t, b, 0)
    for j in range(3):
        shrink(t, j)
    # Separators from fitting Cerulean arrival and the badge dialogue
    # against the additional native negatives in the first pruning round.
    for col, yes, no, k in (
        (
            115,
            [18, 20, 23, 26, 31, 45, 48, 49, 50, 89, 94, 100],
            [8, 15, 28, 81, 91, 98, 107],
            2,
        ),
        (
            116,
            [2, 5, 10, 15, 49, 59, 60, 101, 105, 107, 109],
            [30, 31, 35, 36, 37, 65, 97, 103],
            3,
        ),
    ):
        t["enc"][col] = 0
        t["enc"][col, yes] = -1
        t["enc"][col, no] = 1
        t["enc"][col, 135 : 135 + k] = 1
    t["enc"][104] = 0
    t["enc"][104, 94] = 1
    t["embed"][0, 246] = -92
    t["embed"][0, 247:] = 31
    return widen(t)


def drift():
    _, q = load_checkpoint(ROOT / "pulset")
    cfg, t = extend(q)
    copy_bank(t, load_checkpoint(ROOT / "escapet")[1], 13)
    t["up"][0, 13, :, 103] = 0
    # Move the boarding separator to the idle output and retain the
    # other character's OAM feature. Suppress Start on Fight/Run screens.
    t["enc"][112] = t["enc"][103]
    t["enc_scale"][112] = 32512
    t["state_in"][101, 103] = 0
    t["state_in"][101, 112] = 1
    t["state_out"][112, 115] = 1
    t["state_out"][103, 115] = 0
    t["state_out_scale"][103] = 0
    t["enc"][103] = q["enc"][103]
    t["enc_scale"][103] = q["enc_scale"][103]
    t["up"][0, :6, :, 103] = q["up"][0, :6, :, 103]
    t["enc"][[113, 115]] = -t["enc"][[115, 113]]
    t["state_in"][96, 113] = 1
    t["state_in"][96, 115] = 0
    t["router"][0, 13, 113] = 0
    t["router"][0, 13, 115] = -1
    return cfg, t


def forest():
    cfg, t = load_checkpoint(ROOT / "driftt")
    _, aligned = load_checkpoint(ROOT / "port8")
    copy_bank(t, aligned, 0)
    t["router"][0, 12, 121:123] = 0
    return cfg, t


def nurse():
    cfg, t = load_checkpoint(ROOT / "canyon")
    # The saturated constant cell masked the Cerulean write. Cancel
    # against a spent portrait latch that has decayed to +8 instead.
    t["state_out"][112, 115] = 0
    t["state_out"][112, 118] = 1
    t["enc"][121] = 0
    t["enc"][121, [35, 37, 81]] = 1
    t["enc"][121, [18, 52, 135, 136]] = -1
    t["router"][0, 6:12, 114:116] = 1
    return cfg, t


if __name__ == "__main__":
    variants = {
        "bridge5": bridge,
        "pulse": pulse,
        "port6": drift,
        "port9": forest,
        "port12": nurse,
    }
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("name", choices=variants)
    args = parser.parse_args()
    save_checkpoint(ROOT / args.name, *variants[args.name]())
