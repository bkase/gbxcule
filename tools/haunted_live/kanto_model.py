"""Wire format and independent NumPy reference for retail sectional policies."""

from binascii import crc_hqx
from dataclasses import dataclass
from struct import Struct

import numpy as np
from numpy.typing import NDArray

from gbxcule.rl.haunted_spec import GRID, HUD_V2C, sample_action

SIZE, HEADER, SLOTS, ROWS, WIDTH = 4096, 32, 16, 144, 16
DIRECTORY = HEADER + 20 * SLOTS
BANKS = ((0, 0xB880, 64), (2, 0xBAF0, 40), (3, 0xBAF0, 40))
CHORD = 0x0C
SEED, SCALE = 61, 0.17
CELLS = GRID + HUD_V2C
HISTORY = len(CELLS)
META = Struct("<2sBHB")
DESC = Struct("<HBB16s")
U8 = NDArray[np.uint8]


@dataclass(frozen=True)
class Context:
    code: int
    first: int
    count: int
    columns: bytes

    def __post_init__(self) -> None:
        if not (
            0 <= self.code <= 65535
            and 0 <= self.first < ROWS
            and 1 <= self.count <= ROWS - self.first
        ):
            raise ValueError("invalid context or row span")
        if len(self.columns) != WIDTH or max(self.columns) >= HISTORY + 32:
            raise ValueError("expected 16 tile or action history indices")


@dataclass(frozen=True)
class Section:
    number: int
    contexts: tuple[Context, ...]
    keys: U8
    logits: NDArray[np.int8]
    latches: NDArray[np.uint16]

    def __post_init__(self) -> None:
        if not (0 <= self.number <= 65535 and 1 <= len(self.contexts) <= SLOTS):
            raise ValueError("invalid section ID or directory size")
        for table, shape, dtype in (
            (self.keys, (ROWS, WIDTH), "u1"),
            (self.logits, (ROWS, 8), "i1"),
            (self.latches, (ROWS,), "<u2"),
        ):
            if table.shape != shape or table.dtype != np.dtype(dtype):
                raise ValueError(f"expected {dtype}{shape}")

    def lookup(self, code: int) -> Context | None:
        return next((c for c in self.contexts if c.code == code), None)

    def serialize(self) -> bytes:
        header = META.pack(b"HK", 1, self.number, len(self.contexts))
        directory = b"".join(
            DESC.pack(c.code, c.first, c.count, c.columns) for c in self.contexts
        )
        data = bytearray(
            header.ljust(HEADER, b"\0") + directory.ljust(20 * SLOTS, b"\0")
        )
        start = 0
        for _, _, rows in BANKS:
            for table in (self.keys, self.logits, self.latches):
                data += table[start : start + rows].tobytes()
            start += rows
        assert len(data) == SIZE
        return bytes(data)

    @classmethod
    def parse(cls, data: bytes) -> "Section":
        if len(data) != SIZE:
            raise ValueError("invalid section size")
        magic, version, number, n = META.unpack_from(data)
        if magic != b"HK" or version != 1 or not 1 <= n <= SLOTS:
            raise ValueError("invalid section header")
        contexts = tuple(
            Context(*DESC.unpack_from(data, HEADER + i * 20)) for i in range(n)
        )
        keys = np.empty((ROWS, WIDTH), "u1")
        logits = np.empty((ROWS, 8), "i1")
        latches = np.empty(ROWS, "<u2")
        start, offset = 0, DIRECTORY
        for _, _, rows in BANKS:
            for table in (keys, logits, latches):
                target = table[start : start + rows]
                target[:] = np.frombuffer(
                    data, table.dtype, target.size, offset
                ).reshape(target.shape)
                offset += target.nbytes
            start += rows
        return cls(number, contexts, keys, logits, latches)


def transfer(data: bytes) -> bytes:
    if len(data) != SIZE:
        raise ValueError("expected one weight section")
    return bytes([CHORD]) * 8 + data + crc_hqx(data, 0xFFFF).to_bytes(2, "big") + b"\0"


@dataclass(frozen=True)
class State:
    code: int
    seed: int = SEED
    commits: int = 0
    ring: bytes = bytes(256)

    def history(self) -> bytes:
        actions = self.ring[::8]
        head = self.commits % 32
        return (actions[head:] + actions[:head])[::-1]


@dataclass(frozen=True)
class Decision:
    query: bytes
    row: int
    matches: int
    logits: bytes
    action: int
    state: State


def capture(display: bytes) -> bytes:
    """110 visible tile samples from LCDC, SCX, SCY, WX, WY and both maps."""
    if len(display) != 2053:
        raise ValueError("incomplete display")
    lcdc, sx, sy, wx, wy = display[:5]
    wx, wy = max(0, wx - 7) // 8, wy // 8
    result = bytearray()
    for y, x in CELLS:
        if lcdc & 32 and x >= wx and y >= wy:
            offset = (1024 if lcdc & 64 else 0) + (y - wy) * 32 + x - wx
        else:
            offset = (
                (1024 if lcdc & 8 else 0)
                + ((y + sy // 8) % 32) * 32
                + (x + sx // 8) % 32
            )
        result.append(display[5 + offset])
    return bytes(result)


def forward(section: Section, tiles: bytes, state: State) -> Decision:
    context = section.lookup(state.code)
    if context is None:
        raise ValueError("suspended, missing context")
    if len(tiles) != HISTORY:
        raise ValueError("incomplete tile observation")
    features = tiles + state.history()
    query = bytes(features[c] for c in context.columns)
    start = context.first
    keys = section.keys[start : start + context.count]
    scores = (keys == np.frombuffer(query, np.uint8)).sum(1)
    offset = int(scores.argmax())
    row = start + offset
    logits = section.logits[row]
    action, seed = sample_action(logits, state.seed, SCALE)
    ring = bytearray(state.ring)
    head = state.commits % 32 * 8
    ring[head : head + 8] = bytes([action]) + query[:7]
    updated = State(
        int(section.latches[row]), seed, (state.commits + 1) & 65535, bytes(ring)
    )
    return Decision(query, row, int(scores[offset]), logits.tobytes(), action, updated)
