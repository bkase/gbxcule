"""Integer reference and append-only checkpoint format for compact directories."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np

from gbxcule.rl.haunted_spec import MT4_SLOW_RAWS, OBS_SIZE

DIRECTORY, ROWS, COARSE, WIDTH = 16, 16, 16, 32
DIM, HIDDEN, CELLS = 24, 32, 32
SLOTS, EPISODE = 32, 8
FEATURES = OBS_SIZE + CELLS + 1
GAIN, STATE_GAIN = 3, 6
DECAY = np.repeat(MT4_SLOW_RAWS, CELLS // 4)
# Offsets from STATE. Preserve bytes 0:2 for the legacy network's handoff.
LATCH, RECENT, DIST, ROW, WRITE, CURSOR, COUNT = 2, 6, 38, 39, 40, 41, 42


def packed(bits: np.ndarray) -> np.ndarray:
    return np.packbits(bits, axis=-1, bitorder="little")


@dataclass(frozen=True)
class Net:
    """All columns are fitted feature indices. Keys are categorical tokens."""

    coarse_cols: np.ndarray
    ring_cols: np.ndarray
    coarse: np.ndarray
    context: np.ndarray
    cols: np.ndarray
    keys: np.ndarray
    value: np.ndarray
    up: np.ndarray
    head: np.ndarray
    gate: np.ndarray
    write: np.ndarray
    recency: bool = True

    @property
    def size(self) -> int:
        return len(self.coarse)

    def validate(self):
        n = self.size
        if not 1 <= n <= 512 or n % DIRECTORY or type(self.recency) is not bool:
            raise ValueError("Expected 1..32 complete directories and a recency flag")
        for name, shape, lo, hi in (
            ("coarse_cols", (COARSE,), 0, FEATURES - 1),
            ("ring_cols", (EPISODE,), 0, OBS_SIZE - 1),
            ("coarse", (n, COARSE), 0, 255),
            ("context", (n, CELLS), 0, 1),
            ("cols", (n, WIDTH), 0, FEATURES - 1),
            ("keys", (n, ROWS, WIDTH), 0, 255),
            ("value", (n, ROWS, DIM), -1, 1),
            ("up", (n, DIM, HIDDEN), -1, 1),
            ("head", (n, HIDDEN, 8), -1, 1),
            ("gate", (n, ROWS, CELLS), -1, 1),
            ("write", (n, ROWS), 0, 1),
        ):
            x = getattr(self, name)
            if (
                x.shape != shape
                or x.dtype != (np.int8 if lo < 0 else np.uint8)
                or x.min() < lo
                or x.max() > hi
            ):
                raise ValueError(f"Invalid {name}, expected {shape} in [{lo},{hi}]")
        # In a partition all possible queries have the same low five bits.
        # Verify every ternary transition, including partial HOLD masks.
        group = np.arange(n) // DIRECTORY
        if not np.array_equal(packed(self.context)[:, 0] & 31, group):
            raise ValueError("Context outside its latch directory")
        future = np.where(self.gate == 0, self.context[:, None], self.gate > 0)
        if np.any((packed(future)[..., 0] & 31) >= n // DIRECTORY):
            raise ValueError("Gate targets an absent directory")

    def protect(self, prior: Net):
        """Reject retraining shared inputs, gates or any installed expert."""
        prior.validate()
        self.validate()
        if self.size < prior.size:
            raise ValueError("Removed a frozen directory")
        for name, old in vars(prior).items():
            new = getattr(self, name)
            if isinstance(old, np.ndarray):
                new = new[: len(old)]
            if not np.array_equal(old, new):
                raise ValueError(f"Frozen {name} changed")

    def save(self, path: Path):
        self.validate()
        np.savez_compressed(path, **asdict(self))

    @classmethod
    def load(cls, path: Path) -> Net:
        with np.load(path) as archive:
            values = dict(archive)
        values["recency"] = bool(values["recency"].item())
        net = cls(**values)
        net.validate()
        return net


def benchmark(n=512, seed=1989, recency=True) -> Net:
    """Synthetic capacity fixture with sparse signed pulses and dense MLPs."""
    if n % DIRECTORY or not DIRECTORY <= n <= 512:
        raise ValueError("Expected a multiple of 16 in [16,512]")
    rng = np.random.default_rng(seed)

    def tokens(shape, high=256):
        return rng.integers(high, size=shape, dtype=np.uint8)

    def ternary(shape):
        return rng.integers(-1, 2, size=shape, dtype=np.int8)

    coarse_cols = np.r_[tokens(11, OBS_SIZE), [138, 146, 154, 162, 170]].astype("u1")
    ring_cols = tokens(EPISODE, OBS_SIZE)
    layers = []
    for g in range(n // DIRECTORY):
        c = tokens((DIRECTORY, CELLS), 2)
        c[:, :5] = (g >> np.arange(5)) & 1
        gate = ternary((DIRECTORY, ROWS, CELLS))
        gate[tokens(gate.shape, 4) != 0] = 0
        # Each row emits a valid directory. The full fixture exercises
        # arbitrary bank crossings, including expert IDs above 255.
        dest = tokens((DIRECTORY, ROWS, 1), n // DIRECTORY)
        gate[:, :, :5] = 2 * ((dest >> np.arange(5)) & 1) - 1
        layers.append(
            (
                tokens((DIRECTORY, COARSE)),
                c,
                tokens((DIRECTORY, WIDTH), FEATURES),
                tokens((DIRECTORY, ROWS, WIDTH)),
                ternary((DIRECTORY, ROWS, DIM)),
                ternary((DIRECTORY, DIM, HIDDEN)),
                ternary((DIRECTORY, HIDDEN, 8)),
                gate,
                tokens((DIRECTORY, ROWS), 2),
            )
        )
    net = Net(
        coarse_cols,
        ring_cols,
        *(np.concatenate(t) for t in zip(*layers, strict=True)),
        recency=recency,
    )
    net.validate()
    return net


def step(net: Net, obs: np.ndarray, state: np.ndarray, ring: np.ndarray):
    """Pure transition. Only the caller performing a commit installs the result."""
    q = obs[net.ring_cols]
    u = state.view("u1")
    count, cursor = int(u[COUNT]), int(u[CURSOR])
    dist = (ring[:count] != q).sum(1).min(initial=EPISODE + 1)
    features = np.concatenate((obs, u[RECENT:DIST], np.array([dist], np.uint8)))
    bits = np.unpackbits(u[LATCH:RECENT], bitorder="little")
    start = DIRECTORY * int(u[LATCH] & 31)
    group = slice(start, start + DIRECTORY)
    score = (net.coarse[group] == features[net.coarse_cols]).sum(1)
    score += STATE_GAIN * (bits == net.context[group]).sum(1)
    e = start + int(score.argmax())
    j = int((net.keys[e] == features[net.cols[e]]).sum(1).argmax())
    hidden = (net.value[e, j] @ net.up[e] >= 0).astype("i2")
    logits = GAIN * (hidden @ net.head[e])
    cmd = net.gate[e, j]
    out = u.copy()
    out[LATCH:RECENT] = packed(np.where(cmd == 0, bits, cmd > 0))
    if net.recency:
        h = state[RECENT:DIST].astype("i4")
        decay = np.sign(h) * ((abs(h) * DECAY + 128) // 256)
        out[RECENT:DIST] = np.where(cmd == 0, decay, 127 * cmd).astype("i1").view("u1")
    else:
        out[RECENT:DIST] = 0
    out[DIST:CURSOR] = dist, j, net.write[e, j]
    memory = ring.copy()
    if out[WRITE]:
        memory[cursor] = q
        out[CURSOR] = (cursor + 1) % SLOTS
        out[COUNT] = min(count + 1, SLOTS)
    return logits, e, out.view("i1"), memory


def hybrid_step(t, w, net, obs, state, ring):
    """One-way transfer from a fitted gate, starting the following observation."""
    from tools.haunted_neural_rl.model import forward

    if state[1] != -1:
        y, e, h = forward(t, w, obs, state)
        return y, e, h, ring
    y, e, h, r = step(net, obs, state, ring)
    return y, 85 + e, h, r
