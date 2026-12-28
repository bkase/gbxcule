"""Offline inputs, supervision and scoring only. Never imported by the linker."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from tools.haunted_scaling.screen import observe, ppu

HERE = Path(__file__).parent
OUT = Path("target/haunted_neural")
CENTERS = [41, 58, 64, 68, 81, 89, 133, 141, 154, 171, 174, 182]
TRAIN = "cutP_hold22"
TEST = ("cutB_hold18", "cutP_18")


@dataclass(frozen=True)
class Trace:
    x: np.ndarray
    action: np.ndarray
    area: np.ndarray
    battle: np.ndarray
    hp: np.ndarray
    maximum: np.ndarray
    pp: np.ndarray
    moves: np.ndarray

    @property
    def heal(self):
        return np.r_[
            False,
            (
                (np.diff(self.hp.astype(int)) > 0)
                & (np.diff(self.maximum.astype(int)) == 0)
                & (np.diff((self.pp & 63).sum(1).astype(int)) > 0)
                & (self.hp[1:] == self.maximum[1:])
                & ~self.battle[1:]
                & (self.area[1:] == self.area[:-1])
                & np.isin(self.area[1:], CENTERS)
            ),
        ]

    @property
    def cut(self):
        return (self.moves == 15).any(1)

    @property
    def menu(self):
        # Same *offline metric* as haunted_wave2.native.trial. No site, glyph
        # or manually chosen action crosses the training / inference boundary.
        x = self.x
        return (x[:, 62] == 124) & (x[:, 72] == 124) & (x[:, 95:99] == 237).any(1)

    @property
    def depleted(self):
        return self.menu & (self.x[:, 53] == 246) & (self.x[:, 94] == 127)


def wave(name: str) -> Trace:
    release = HERE.parent / "haunted_wave2" / "traces"
    path = Path(os.environ.get("W2", "target/haunted_wave2_work"))
    r = np.load(path / f"{name}.npy", mmap_mode="r")
    with np.load(release / f"poweron_{name}.npz") as f:
        for key, col in (("frame", 0), ("action", 6), ("map", 1), ("released", 143)):
            np.testing.assert_array_equal(f[key], r[:, col])
        return Trace(
            r[:, 8:146].astype(np.uint8),
            f["action"],
            f["map"],
            f["battle"] != 0,
            f["hp"][:, 0],
            f["hp"][:, 1],
            f["pp"],
            f["moves"],
        )


def archive() -> tuple[Trace, np.ndarray, np.ndarray]:
    path = Path(os.environ.get("H3", "target/haunted_h3"))
    a = np.load(path / "actions.npy")
    m = np.load(path / "matches.npy")
    ram = np.load(path / "ram.npy", mmap_mode="r")[:-1]
    assert len(a) == len(ram) == 91232 and m[np.arange(len(a)), a].all()
    previous = np.r_[np.uint8(0), a[:-1]]
    x = np.vstack(
        [
            observe(
                ppu(ram[i : i + 2048]), previous[i : i + 2048], 0, version="compact"
            )
            for i in range(0, len(a), 2048)
        ]
    )
    w = ram[:, 8192:16384]
    t = Trace(
        x,
        a,
        w[:, 0x135E],
        w[:, 0x1057] != 0,
        256 * w[:, 0x116C].astype(int) + w[:, 0x116D],
        256 * w[:, 0x118D].astype(int) + w[:, 0x118E],
        w[:, 0x1188:0x118C],
        w[:, 0x1173:0x1177],
    )
    empty = t.battle & (
        ((w[:, 0x102D:0x1031] & 63) == 0) & (w[:, 0x101C:0x1020] != 0)
    ).any(1)
    return t, m, empty


def fit_mask(n: int) -> np.ndarray:
    """Hold out every fifth contiguous block and its labels."""
    return (np.arange(n) // 1024) % 5 != 4
