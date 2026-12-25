"""Compile fitted visual separators and slow signed memory into stock MT4."""

import json

import numpy as np

from gbxcule.rl.haunted_spec import (
    EMBED_GROUPS,
    HauntedConfig,
    load_checkpoint,
    tensor_shapes,
)

from . import HERE, NORTH, ROOT
from .cues import WINDOWS, embedding

# Slots 108/109 are the two original H4 visual gates. Each additional
# detector feeds one of the slowest 32 state variables.
GATES = (120, 121, 122, *range(89, 80, -1))
N = 3 + len(GATES)
CFG = HauntedConfig(128, 112, N, compact=True)
MEMORY = 110
REST = 105
BATTLE = 103


def policy():
    _, old = load_checkpoint(NORTH)
    t = {
        name: np.zeros(shape, np.uint16 if name.endswith("_scale") else np.int8)
        for name, shape in tensor_shapes(CFG).items()
    }
    for k in ("enc", "enc_scale", "head"):
        t[k][:] = old[k]
    t["embed"][:] = embedding()
    for j in (112, 115, REST, 104, 127):
        t["enc"][j] = 0
        t["enc_scale"][j] = 0
    for j, column in ((104, 100), (127, 94)):
        t["enc"][j, column] = 1
        t["enc_scale"][j] = 256

    def feedback(cell, inputs, output):
        t["state_in"][cell, inputs] = 1
        t["state_in_scale"][cell] = 256
        t["state_out"][output, cell] = 1
        t["state_out_scale"][output] = 4096

    t["enc"][[110, 111], 135] = -1
    t["enc_scale"][[110, 111]] = 256
    feedback(96, [107, 108], 110)
    feedback(97, [107, 109], 111)
    fits = json.loads((HERE / "cues.json").read_text())
    for j, (name, row) in enumerate(
        zip([*WINDOWS, "battle"], [*GATES, BATTLE], strict=True)
    ):
        pos, neg, k = fits[name][:3]
        t["enc"][row] = 0
        t["enc"][row, pos] = 1
        t["enc"][row, neg] = -1
        t["enc"][row, 135 : 135 + k] = -1
        t["enc_scale"][row] = 32512
        if row != BATTLE:
            feedback(98 + j, [107, row], row)

    # Signed set/reset. The nurse's confirmation and battle menu compete
    # on every observation. Identical negative inputs cancel exactly at rest.
    feedback(MEMORY, [121], REST)
    t["state_in"][MEMORY, BATTLE] = -1
    t["state_in_scale"][MEMORY] = 4096

    # The priority encoder chooses the latest *consecutive* latched stage.
    # A blank gate contributes -127 before the write, zero subsequently.
    for stage in range(N):
        route = N - 1 - stage
        t["router"][0, route, [110, 111, *GATES][:stage]] = 1
    return t


def encode(t, x):
    # Sparse CPU projection, clipping in exactly the order used by SM83.
    z = t["embed"][EMBED_GROUPS, x].astype(np.int32)
    enc = np.zeros((len(z), 128), np.int32)
    for j in np.flatnonzero(t["enc_scale"]):
        cols = np.flatnonzero(t["enc"][j])
        q = z[:, cols].T
        total = (t["enc"][j, cols, None] * q).sum(0)
        scaled = total * int(t["enc_scale"][j])
        enc[:, j] = np.sign(scaled) * ((np.abs(scaled) + 128) // 256)
    return enc.clip(-127, 127)


def features(t, x, stage, rest=0):
    z = encode(t, x)
    z[:, [110, 111, *GATES][:stage]] += 127
    z[:, REST] = rest
    return z.clip(-127, 127).astype(np.float32)


def replay_state(t, indices):
    """Replay only the screen projections before an archive branch, no WRAM."""
    x = np.load(ROOT / "hist.npz")["x"][: max(indices)]
    enc = encode(t, x)
    rms = np.sqrt(np.floor(np.square(enc).mean(1)) + 1).astype(int)[:, None]
    norm = np.sign(enc) * ((abs(enc) * 127 + 4 * rms) // (8 * rms))
    rows = np.flatnonzero(t["state_in_scale"])
    raw = norm @ t["state_in"][rows].astype(np.int32).T
    delta = raw * t["state_in_scale"][rows]
    delta = np.sign(delta) * ((abs(delta) + 128) // 256)
    assert (rows >= 96).all()
    states = np.zeros((len(x) + 1, len(rows)), np.int32)
    for i, d in enumerate(delta):
        h = states[i]
        states[i + 1] = np.clip(
            d + np.sign(h) * ((abs(h) * 240 + 128) // 256), -127, 127
        )
    out = np.zeros((len(indices), 128), np.int8)
    out[:, rows] = states[indices]
    return out
