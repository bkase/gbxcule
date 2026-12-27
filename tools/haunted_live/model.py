"""C.1 hard Hopfield memory, trained from two recorded parcel trajectories.

Only the 16 selected OBS_V2c background/window tiles reach the actor. Position
and inventory are offline labels for weighting demonstrations and cropping
them to the task. Ties in both reductions go to the first maximum.
"""

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from numpy.typing import NDArray

from gbxcule.rl.haunted_spec import GRID

TRACES = Path(__file__).resolve().parents[1] / "haunted_neural_rl/traces"
COLUMNS = bytes([1, 3, 6, 14, 21, 24, 39, 43, 48, 53, 55, 63, 65, 68, 78, 86])
ROWS = 80
WIDTH = 16
ACTIONS = 8
U8 = NDArray[np.uint8]


@dataclass(frozen=True)
class Model:
    keys: U8
    scores: U8
    columns: bytes = COLUMNS

    def __post_init__(self) -> None:
        for table, width in ((self.keys, WIDTH), (self.scores, ACTIONS)):
            if table.shape != (ROWS, width) or table.dtype != np.uint8:
                raise ValueError(f"expected uint8[{ROWS}, {width}]")
        if len(self.columns) != WIDTH or max(self.columns) >= len(GRID):
            raise ValueError("expected 16 OBS_V2c grid indices")

    def serialize(self) -> bytes:
        return self.keys.tobytes() + self.scores.tobytes() + self.columns


@dataclass(frozen=True)
class Decision:
    query: bytes
    winner: int
    matches: int
    scores: bytes
    action: int


def decode(
    tilemaps: bytes,
    lcdc: int,
    scx: int,
    scy: int,
    wx: int,
    wy: int,
    columns: bytes = COLUMNS,
) -> bytes:
    """Project $9800..$9fff onto grid cells using OBS_V2c's tile rounding."""
    if len(tilemaps) != 2048:
        raise ValueError("expected both PPU tile maps")
    x0, y0 = max(0, wx - 7) >> 3, wy >> 3
    result = bytearray()
    for column in columns:
        y, x = GRID[column]
        if lcdc & 32 and y >= y0 and x >= x0:
            offset = (1024 if lcdc & 64 else 0) + (y - y0) * 32 + x - x0
        else:
            row = (y + (scy >> 3)) % 32
            col = (x + (scx >> 3)) % 32
            offset = (1024 if lcdc & 8 else 0) + row * 32 + col
        result.append(tilemaps[offset])
    return bytes(result)


def forward(model: Model, query: bytes) -> Decision:
    if len(query) != WIDTH:
        raise ValueError("expected one 16-tile query")
    similarity = (model.keys == np.frombuffer(query, np.uint8)).sum(axis=1)
    i = int(similarity.argmax())
    scores = model.scores[i]
    return Decision(
        query, i, int(similarity[i]), scores.tobytes(), int(scores.argmax())
    )


def step(
    model: Model, tilemaps: bytes, lcdc: int, scx: int, scy: int, wx: int, wy: int
) -> Decision:
    return forward(model, decode(tilemaps, lcdc, scx, scy, wx, wy, model.columns))


def demonstrations() -> tuple[U8, U8, U8]:
    """Unweighted queries, actions, and repetition counts in trace order."""
    queries, actions, weights = [], [], []
    for name in ("hofB_hold18.npz", "hofP_hold22.npz"):
        with np.load(TRACES / name) as d:
            first = np.flatnonzero((d["bag"] == 0x46).any(axis=1))[0]
            delivered = json.loads(d["milestones"].item())["delivered"]
            last = np.flatnonzero(d["frame"] == delivered)[0]
            span = slice(first, last + 1)
            moved = np.any(
                [a != np.roll(a, -1) for a in (d["area"], d["x"], d["y"])], axis=0
            )
            action = d["action"][span]
            queries.append(d["obs"][span][:, list(COLUMNS)])
            actions.append(action)
            weights.append(np.where(action >= 4, moved[span] * 5, 1))
    return (
        np.concatenate(queries).astype(np.uint8),
        np.concatenate(actions).astype(np.uint8),
        np.concatenate(weights).astype(np.uint8),
    )


def train() -> Model:
    """Greedy coverage with a 41x preference for misclassified screens."""
    queries, actions, weights = demonstrations()
    x = np.repeat(queries, weights, axis=0)
    votes = np.eye(ACTIONS, dtype=np.int64)[np.repeat(actions, weights)]
    unique, inverse, counts = np.unique(
        x, axis=0, return_inverse=True, return_counts=True
    )
    totals = np.zeros((len(unique), ACTIONS), dtype=np.int64)
    np.add.at(totals, inverse.reshape(-1), votes)
    labels = totals.argmax(axis=1)
    similarity = (unique[:, None] == unique[None, :]).sum(axis=2)
    chosen = [int(counts.argmax())]
    while len(chosen) < ROWS:
        nearest = np.asarray(chosen)[similarity[:, chosen].argmax(axis=1)]
        error = labels[nearest] != labels
        distance = WIDTH - similarity[np.arange(len(unique)), nearest]
        chosen.append(int(((1 + 40 * error) * distance).argmax()))

    keys = unique[chosen]
    assignment = (x[:, None] == keys[None, :]).sum(axis=2).argmax(axis=1)
    readout = np.zeros((ROWS, ACTIONS), dtype=np.int64)
    np.add.at(readout, assignment, votes)
    scores = np.rint(64 * readout / readout.sum(axis=1, keepdims=True))
    return Model(keys, scores.astype(np.uint8))
