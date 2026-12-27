"""Shared cold-boot movie, batching and work accounting utilities."""

import json
from dataclasses import asdict, dataclass
from itertools import groupby
from pathlib import Path

import numpy as np

from tools.alphaglitch.engine import Engine

OUT = Path("target/alphaglitch")
CACHE = OUT / "search"
A, B, SELECT, START, R, L, U, D = [1 << i for i in range(8)]
HALL = 0x76
BEDROOM = 0x26
RESET = {"power_cycle": True}


def save(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(obj, separators=(",", ":"), allow_nan=False) + "\n")
    tmp.replace(path)


def load(path):
    return json.loads(path.read_text())


def runs(seq):
    return [[int(m), sum(1 for _ in it)] for m, it in groupby(seq)]


def expand(events):
    return bytes(m for m, n in events for _ in range(n))


def mash(n, first=A, second=0):
    return (bytes([first, second]) * ((n + 1) // 2))[:n]


def hold(mask, frames):
    return bytes([mask]) * frames


def batch(seqs):
    """Right padding is never played. Each lane retires its own last tick."""
    lengths = np.fromiter(map(len, seqs), dtype=np.uint32, count=len(seqs))
    width = int(lengths.max())
    data = np.frombuffer(b"".join(s.ljust(width, b"\0") for s in seqs), np.uint8)
    return data.reshape(len(seqs), width).T, lengths


@dataclass
class Work:
    # Search lanes, including discarded proposals, counted once per branch.
    trajectories: int = 0
    frames: int = 0
    setup_frames: int = 0
    setup_lanes: int = 0
    partial_tick_tcycles: int = 0

    def report(self):
        return asdict(self)

    def play(self, gpu: Engine, seqs, *, setup=False):
        data, lengths = batch(seqs)
        gpu.play(data, lengths)
        t = gpu.telemetry()[: len(seqs)]
        if np.any(t["trapped"]):
            raise RuntimeError("Trapped during prefix playback")
        if setup:
            self.setup_frames += int(lengths.sum())
            self.setup_lanes += len(seqs)
        else:
            self.frames += int(lengths.sum())
            self.trajectories += len(seqs)
        return t


def movie(first, second, marks=None):
    return {"events": runs(first) + [RESET] + runs(second), "milestones": marks or {}}


def opening(script):
    events = script["events"]
    pos = events.index(RESET)
    return expand(events[:pos]), expand(events[pos + 1 :])
