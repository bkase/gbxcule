"""Integer specification. No emulator or training dependencies.

A sparse one-hot layer produces the bipolar address, Set/Reset logits and
a write logit. The same address queries immutable and episodic memories.
Hard attention always breaks ties toward the lowest *physical* slot.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np

TAPS = 8
CLASSES = 4


def bipolar(b: np.ndarray) -> np.ndarray:
    return 2 * b.astype(np.int8) - 1


def pack(h: np.ndarray) -> np.ndarray:
    return np.packbits(h > 0, axis=-1, bitorder="little")


@dataclass(frozen=True)
class Net:
    columns: np.ndarray  # (H + 2L + 1, taps), OBS_V2c indices
    weight: np.ndarray  # ternary one-hot weights (rows, taps, 256)
    threshold: np.ndarray  # fire iff dot >= threshold
    keys: np.ndarray  # (K, H), binary or constant-support ternary
    values: np.ndarray  # (K, 8), signed residual logits
    read: np.ndarray  # (4, 3, H + 2), one-hot distance classifier
    router: np.ndarray  # (E, H + L + 4), ternary
    expert: np.ndarray  # (E, 8, H + L + 4), ternary
    bias: np.ndarray  # (E, 8)
    residual: np.ndarray  # (L, 8), shared sparse latch-to-action projection
    slots: int
    top: int = 1

    @property
    def bits(self) -> int:
        return self.keys.shape[1]

    @property
    def latches(self) -> int:
        return (len(self.columns) - self.bits - 1) // 2

    @property
    def binary(self) -> bool:
        return bool(np.all(self.keys != 0))

    def validate(self) -> None:
        h, cells, e, k = self.bits, self.latches, len(self.router), len(self.keys)
        d, r = h + cells + CLASSES, h + 2 * cells + 1
        if (
            h not in (64, 128)
            or cells not in (16, 32)
            or self.slots not in (32, 64)
            or not 1 <= e <= 128
            or self.top not in (1, 2)
            or not self.top <= k <= 1024
        ):
            raise ValueError("unsupported memory dimensions")
        for a, shape, lo, hi in (
            (self.columns, (r, TAPS), 0, 137),
            (self.weight, (r, TAPS, 256), -1, 1),
            (self.threshold, (r,), -TAPS, TAPS + 1),
            (self.keys, (k, h), -1, 1),
            (self.values, (k, 8), -16, 16),
            (self.read, (4, 3, h + 2), -32, 32),
            (self.router, (e, d), -1, 1),
            (self.expert, (e, 8, d), -1, 1),
            (self.bias, (e, 8), -32, 32),
            (self.residual, (cells, 8), -16, 16),
        ):
            if (
                a.shape != shape
                or a.dtype != (np.uint8 if a is self.columns else np.int8)
                or a.min() < lo
                or a.max() > hi
            ):
                raise ValueError(f"invalid tensor, expected {shape} in [{lo},{hi}]")
        support = np.count_nonzero(self.keys, axis=1)
        if (
            len(np.unique(support)) != 1
            or (not self.binary and not 1 <= support[0] <= 64)
            or np.count_nonzero(self.router, axis=-1).max() > 96
            or (
                np.count_nonzero(self.expert, axis=-1)
                + np.abs(self.bias)
                + 16
                + np.abs(self.residual).sum(0)
            ).max()
            > 127
        ):
            raise ValueError("unequal key supports or possible int8 overflow")

    def save(self, path: Path) -> None:
        self.validate()
        np.savez_compressed(path, **asdict(self))

    @classmethod
    def load(cls, path: Path) -> Net:
        with np.load(path, allow_pickle=False) as f:
            fields = dict(f)
        net = cls(
            **{
                **fields,
                "slots": int(fields["slots"]),
                "top": int(fields.get("top", 1)),
            }
        )
        net.validate()
        return net

    def project(self, x: np.ndarray) -> np.ndarray:
        return project(x, self.columns, self.weight) >= self.threshold

    def split(self, fires: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        h, cells = self.bits, self.latches
        # Set wins simultaneous Set/Reset.
        gates = np.where(
            fires[..., h : h + cells], 1, -fires[..., h + cells : -1].astype(np.int8)
        )
        return bipolar(fires[..., :h]), gates, fires[..., -1]

    def classify(self, distances: np.ndarray) -> np.ndarray:
        return self.read.transpose(1, 2, 0)[np.arange(3), distances].sum(-2).argmax(-1)


def project(x: np.ndarray, columns: np.ndarray, weight: np.ndarray) -> np.ndarray:
    """Bound peak memory even when evaluating the full Kanto archive."""
    if x.shape[-1] != 138 or x.dtype != np.uint8:
        raise ValueError("expected 138 uint8 OBS_V2c bytes")
    out = np.zeros((*x.shape[:-1], len(columns)), np.int8)
    for i in range(TAPS):
        out += weight[np.arange(len(columns)), i, x[..., columns[:, i]]]
    return out


def replay(gates: np.ndarray) -> np.ndarray:
    """Causal scan of hard gates. Zero means exact identity for any duration."""
    last = np.maximum.accumulate(
        np.where(gates != 0, np.arange(1, len(gates) + 1)[:, None], 0), axis=0
    )
    source = np.vstack((-np.ones(gates.shape[1], np.int8), gates))
    return source[last, np.arange(gates.shape[1])]


def attend(h: np.ndarray, keys: np.ndarray, values: np.ndarray, top: int = 1):
    """Bipolar dot is H - 2 * popcount(XOR). Avoid int8 overflow at H=128."""
    if top not in (1, 2) or top > len(keys):
        raise ValueError("invalid attention width")
    indices, readouts = [], []
    k = keys.astype(np.float32).T  # exact integer sums up to 128
    for start in range(0, len(h), 2048):
        score = (h[start : start + 2048].astype(np.float32) @ k).astype(np.int16)
        if top == 1:
            idx = score.argmax(1)
            v = values[idx]
        else:
            # Q2 nearest rounding of softmax(beta=ln(2)/2) on the top two.
            # Even gaps 0, 2, 4, >=6 give runner-up mass 2, 1, 1, 0.
            order = np.argsort(-score, axis=1, kind="stable")[:, :2]
            idx = order[:, 0]
            best = np.take_along_axis(score, order, axis=1)
            gap = best[:, 0] - best[:, 1]
            mass = np.where(gap == 0, 2, gap <= 4)[:, None]
            v = (((4 - mass) * values[idx] + mass * values[order[:, 1]]) // 4).astype(
                np.int8
            )
        indices.append(idx)
        readouts.append(v)
    return np.concatenate(indices), np.vstack(readouts)


@dataclass
class Memory:
    latch: np.ndarray
    ring: np.ndarray
    cursor: int = 0
    count: int = 0

    @classmethod
    def cold(cls, net: Net) -> Memory:
        return cls(
            -np.ones(net.latches, np.int8),
            np.zeros((net.slots, net.bits), np.int8),
        )

    def episode(self, h: np.ndarray, write: bool) -> np.ndarray:
        """Read before write. Invalid SRAM slots never participate."""
        distance = (self.ring[: self.count] != h).sum(1)
        d = np.full(3, len(h) + 1, np.int16)
        if self.count:
            d[0] = distance.min()
            d[1] = distance[self.cursor - 1]
            if self.count > 1:
                d[2] = distance[self.cursor - 2]
        if write:
            self.ring[self.cursor] = h
            self.cursor = (self.cursor + 1) % len(self.ring)
            self.count = min(self.count + 1, len(self.ring))
        return d


@dataclass(frozen=True)
class Decision:
    index: int
    value: np.ndarray
    distances: np.ndarray
    context: int
    write: bool
    expert: int
    logits: np.ndarray
    action: int
    code: np.ndarray


def step(net: Net, obs: bytes, memory: Memory) -> Decision:
    """One atomic commit. No speculative mutation on physical input."""
    h, gates, write = net.split(net.project(np.frombuffer(obs, np.uint8)))
    memory.latch = np.where(gates, gates, memory.latch)
    if net.top == 1:
        index = int((net.keys.astype(np.int16) @ h).argmax())
        value = net.values[index]
    else:
        winners, mixture = attend(h[None], net.keys, net.values, net.top)
        index, value = int(winners[0]), mixture[0]
    distances = memory.episode(h, bool(write))
    context = int(net.classify(distances))
    z = np.concatenate((h, memory.latch, bipolar(np.arange(CLASSES) == context)))
    expert = int((net.router @ z).argmax())
    extra = (memory.latch > 0) @ net.residual
    logits = (net.expert[expert] @ z + net.bias[expert] + value + extra).astype("<i2")
    return Decision(
        index,
        value,
        distances,
        context,
        bool(write),
        expert,
        logits,
        int(logits.argmax()),
        h,
    )
