"""Reuse early experts without adding inactive saturated channels to their RMS."""

import json

import numpy as np

from gbxcule.rl.haunted_spec import (
    HauntedConfig,
    load_checkpoint,
    save_checkpoint,
    tensor_shapes,
)

from . import HERE, NORTH, ROOT, log
from .model import encode

CFG = HauntedConfig(128, 160, 12, compact=True)
ORDER = (3, 4, 5, 2, 1, 0, 8, 7, 6, 9, 10, 11, 12, 13)
LABELS = ("moon", "cascade", "assist", "pc", "ticket", "ship")
PULSES = (115, 116, 117, 118, 119, 113)
PAIRS = ((8, 21), (23, 36), (48, 49))
REST = 105


def base():
    _, original = load_checkpoint(NORTH)
    t = {
        k: np.zeros(shape, np.uint16 if k.endswith("_scale") else np.int8)
        for k, shape in tensor_shapes(CFG).items()
    }
    for k, src in original.items():
        t[k][tuple(slice(n) for n in src.shape)] = src
    fits = json.loads((HERE / "cues.json").read_text())
    # Increase the PP digit gap without changing the overworld vocabulary.
    t["embed"][0, 246] = -96
    t["embed"][0, 247:] = 60
    t["enc"][127] = 0
    t["enc"][127, 94] = 1

    def cue(row, name, sign):
        p, n, k = fits[name][:3]
        t["enc"][row] = 0
        t["enc"][row, p] = sign
        t["enc"][row, n] = -sign
        t["enc"][row, 135 : 135 + k] = -sign
        t["enc_scale"][row] = 32512

    for j, name in enumerate(("return", "first_heal", "boulder")):
        cue(120 + j, name, 1)
    # The fixed inverse projection cancels each inactive separator before
    # RMS and routing. Middle stages reuse the two spent H4 portrait marks.
    t["state_in"][123] = 0
    t["state_out"][112] = 0
    t["state_out"][115] = 0
    t["router"][0, 6:] = 0
    for i, (col, name) in enumerate(zip(PULSES, LABELS, strict=True)):
        cell = 96 + i
        sign = 1 if col == 113 else -1
        cue(col, name, sign)
        t["state_in"][cell, [107, col]] = [1, sign]
        t["state_in_scale"][cell] = 256
        t["state_out"][col, 115] = sign
        t["state_out_scale"][col] = 4096
        t["router"][0, 6 + i] = t["router"][0, 5 + i if i else 0]
        if i < 3:
            dst = (112, 108, 109)[i]
            t["state_out"][dst, cell] = -1 if not i else 1
            t["state_out_scale"][dst] = 4096
            t["router"][0, 6 + i, dst] = -1 if not i else 1
        else:
            pair = list(PAIRS[i - 3])
            t["state_out"][pair, cell] = 1
            t["state_out_scale"][pair] = 4096
            t["router"][0, 6 + i, pair] = 1
            bias = (107, 110, 111)[i - 3]
            t["router"][0, 6 + i, bias] -= 1
    # Signed confirmation minus battle menu. Expose it on a spare OAM
    # channel, leaving the same routing for healed and depleted parties.
    cue(114, "battle", -1)
    t["state_out"][114, 115] = -1
    t["state_out_scale"][114] = 4096
    t["state_in"][110, [121, 114]] = 1
    t["state_in_scale"][110] = 4096
    t["state_out"][REST, 110] = 1
    t["state_out_scale"][REST] = 4096
    t["up"][0, :6, :, REST] = 0
    return t


def features(t, x, stage, rest):
    z = encode(t, x)
    z[:, 110:112] = 127
    z[:, 120:123] += 127
    z[:, [114, 115, 116, 117, 118, 119]] -= 127
    z[:, 113] += 127
    if t["state_out"][103, 115]:
        z[:, 103] += 127
    z[:, REST] += np.sign(rest) * min(127, int(t["state_out_scale"][REST]) // 32)
    if stage >= 6:
        z[:, 112] = -127
    if stage >= 7:
        z[:, 108] += 127
    if stage >= 8:
        z[:, 109] += 127
    for pair in PAIRS[: max(0, stage - 8)]:
        z[:, pair] += 127
    return z.clip(-127, 127).astype(np.float32)


if __name__ == "__main__":
    t = base()
    for i in range(7, 12):
        t["up"][0, i] = t["up"][0, 6]
        t["up_scale"][0, i] = t["up_scale"][0, 6]
        t["down"][0, i] = t["down"][0, 6]
        t["down_scale"][0, i] = t["down_scale"][0, 6]
    save_checkpoint(ROOT / "bridge", CFG, t)
    log(
        name="bridge",
        kind="combine",
        hypothesis="Retain native early activations with cancellation of inactive cues",
    )
