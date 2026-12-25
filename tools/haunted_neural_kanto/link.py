"""Data-driven SM83 engine. Only the winning 1,152-byte slab enters SRAM."""

from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np

from gbxcule.rl import haunted_sm83 as hw
from gbxcule.rl.haunted_sm83 import _Asm, _jp, _ld, _set, _st, _word
from gbxcule.rl.haunted_spec import MT4_SLOW_RAWS, OBS_SIZE, HauntedConfig
from gbxcule.rl.haunted_verify import Cartridge
from tools.haunted_neural.link import _argmax

from . import OUT
from .model import (
    COARSE,
    COUNT,
    CURSOR,
    DIRECTORY,
    DIST,
    EPISODE,
    LATCH,
    RECENT,
    ROW,
    ROWS,
    SLOTS,
    STATE_GAIN,
    WIDTH,
    WRITE,
    Net,
    packed,
)

# Bank-4 scratch. None of these fields alias the published recurrent state.
P = hw.NEXT_STATE
RING, EPISODE_KEY, FINE, X, H = 0xAE00, 0xA200, 0xA210, 0xA230, 0xA238
PTR, TARGET, INDEX, EXPERT = 0xA750, 0xA752, 0xA754, 0xA755
UP, HEAD, COLS, WRITES, KEYS, VALUES, MASKS = (
    0xA800,
    0xA900,
    0xA940,
    0xA960,
    0xA980,
    0xAB80,
    0xAC00,
)
SLAB, PER_BANK, DATA, COMMIT = 1152, 13, 0x4580, 0x6A00
ENTRY = 0x4000


def codes(t, width):
    """Little-endian base-3 blocks on the last axis."""
    blocks = t.astype("i4").reshape(*t.shape[:-1], -1, width)
    return ((blocks + 1) @ (3 ** np.arange(width))).astype("u1")


def slab(net: Net, e: int) -> bytes:
    # A value packs three trits into each page number. Every up column
    # packs the corresponding trits into offsets on those same pages.
    gate = net.gate[e]
    data = b"".join(
        (
            codes(net.up[e].T, 3).tobytes(),
            codes(net.head[e].T, 4).tobytes(),
            net.cols[e].tobytes(),
            net.write[e].tobytes(),
            bytes(16),
            net.keys[e].tobytes(),
            (codes(net.value[e], 3) + 0x40).tobytes(),
            np.column_stack((packed(gate >= 0), packed(gate > 0))).tobytes(),
        )
    )
    assert len(data) == SLAB
    return data


def _save_hl(address):
    return b"\x7d" + _st(address) + b"\x7c" + _st(address + 1)


def _load_hl(address):
    return b"\x21" + _word(address) + b"\x2a\x66\x6f"


def _commit(resume):
    """Publish the pending write and one ring slot in the joypad critical section."""
    a = _Asm(COMMIT)
    a.emit(_ld(EXPERT), _st(hw.EXPERT), _ld(EXPERT + 1), _st(hw.EXPERT2))
    a.emit(
        0x21,
        _word(P + LATCH),
        0x11,
        _word(hw.STATE + LATCH),
        bytes([0x2A, 0x12, 0x1C]) * (WRITE - LATCH + 1),
    )
    a.emit(_ld(P + WRITE), 0xA7, 0xCA, _word(resume))
    a.emit(_ld(hw.STATE + CURSOR), 0x6F, 0x26, 0, 0x29, 0x29, 0x29, 0x26, RING >> 8)
    for i in range(EPISODE):
        a.emit(_ld(EPISODE_KEY + i), 0x22)
    a.emit(_ld(hw.STATE + CURSOR), 0x3C, 0xE6, SLOTS - 1, _st(hw.STATE + CURSOR))
    a.emit(
        0x21,
        _word(hw.STATE + COUNT),
        0x7E,
        0xFE,
        SLOTS,
        0xD2,
        _word(resume),
        0x34,
        _jp(resume),
    )
    assert a.here < 0x7000
    return a.finish()


class Kernel:
    """Fixed offsets keep all earlier expert banks stable on append."""

    def __init__(self, link: hw._Link, net: Net, base: int = 0):
        net.validate()
        self.link, self.net, self.base = link, net, base
        self.start = link.bank + 1
        self.router = self.start + 1
        self.mlp = self.start + 2
        self.data = self.start + 3

    def emit(self):
        link = self.link
        link.tables = b""
        link.bank_entry = ENTRY
        for _ in range(3 + (self.net.size + PER_BANK - 1) // PER_BANK):
            link.new_bank()
        link.symbols.update(compact_entry=self.start, compact_data=self.data)
        self.memory()
        self.directory()
        self.readout()
        for i in range(0, self.net.size, PER_BANK):
            self.slices(i)

    def memory(self):
        """Read-before-write episode distance and fine recall share a bank."""
        link, net = self.link, self.net
        a = _Asm(ENTRY)
        a.emit(link.check())
        for i, col in enumerate(net.ring_cols):
            a.emit(_ld(hw.OBS + int(col)), _st(EPISODE_KEY + i))
        a.emit(
            0x21,
            _word(hw.STATE + RECENT),
            0x11,
            _word(hw.OBS + OBS_SIZE),
            bytes([0x2A, 0x12, 0x1C]) * (DIST - RECENT),
            _set(P + DIST, EPISODE + 1),
        )
        for i in range(SLOTS):
            if i % 4 == 0:
                a.emit(link.check())
            a.emit(_ld(hw.STATE + COUNT), 0xFE, i + 1)
            a.jump("done", 0xDA)
            a.emit(0x21, _word(RING + i * EPISODE), 0x06, EPISODE)
            for j in range(EPISODE):
                # Dissimilarity decrements on a categorical match.
                a.emit(0x2A, 0x4F, _ld(EPISODE_KEY + j), 0xB9, 0x20, 1, 0x05)
            a.emit(0x78, 0x21, _word(P + DIST), 0xBE, 0x30, 1, 0x77)
        a.label("done")
        a.emit(
            _ld(P + DIST), _st(hw.OBS + OBS_SIZE + 32), link.far(self.router, 0x4100)
        )

        a.label("fine")
        self.fine = a.here
        a.emit(link.check(), 0x21, _word(COLS), 0x16, hw.OBS >> 8)
        for j in range(WIDTH):
            a.emit(0x2A, 0x5F, 0x1A, _st(FINE + j))
        for j in range(ROWS):
            if j % 2 == 0:
                a.emit(link.check())
            a.emit(0x21, _word(KEYS + j * WIDTH), 0x06, 0)
            for i in range(WIDTH):
                a.emit(0x2A, 0x4F, _ld(FINE + i), 0xB9, 0x20, 1, 0x04)
            a.emit(0x78, _argmax(j, P + ROW))

        # Select the write, packed ternary embedding, HOLD mask and SET mask.
        a.emit(
            link.check(),
            _ld(P + ROW),
            0xC6,
            WRITES & 255,
            0x6F,
            0x26,
            WRITES >> 8,
            0x7E,
            _st(P + WRITE),
            _ld(P + ROW),
            0x87,
            0x87,
            0x87,
            0x4F,
        )
        a.emit(
            0xC6,
            VALUES & 255,
            0x6F,
            0x26,
            VALUES >> 8,
            0x11,
            _word(X),
            bytes([0x2A, 0x12, 0x1C]) * 8,
        )
        a.emit(
            0x69, 0x26, MASKS >> 8, 0x11, _word(X + 16), bytes([0x2A, 0x12, 0x1C]) * 8
        )
        for i in range(4):
            a.emit(
                _ld(hw.STATE + LATCH + i),
                0x21,
                _word(X + 16 + i),
                0xA6,
                0x2E,
                (X + 20 + i) & 255,
                0xB6,
                _st(P + LATCH + i),
            )
        if net.recency:
            self.decay(a)
        else:
            a.emit(0xAF)
            for i in range(32):
                a.emit(_st(P + RECENT + i))
        a.emit(_set(hw.NEXT_EXPERT, 255), link.far(self.mlp, 0x7000))
        assert a.here <= 0x7C00
        link.put(self.start, ENTRY, a.finish())

    def decay(self, a):
        for band, rate in enumerate(MT4_SLOW_RAWS):
            page = 0x7C + band
            table = bytes(
                ((-1 if v < 0 else 1) * ((abs(v) * rate + 128) // 256)) & 255
                for v in ((b ^ 128) - 128 for b in range(256))
            )
            self.link.put(self.start, page << 8, table)
            a.emit(self.link.check())
            for bit in range(8):
                i = 8 * band + bit
                a.emit(_ld(X + 20 + band), 0xE6, 1 << bit, 0x3E, 127)
                a.jump(f"write{i}", 0x20)
                a.emit(_ld(X + 16 + band), 0xE6, 1 << bit, 0x3E, 129)
                a.jump(f"write{i}", 0x28)
                a.emit(_ld(hw.STATE + RECENT + i), 0x6F, 0x26, page, 0x7E)
                a.label(f"write{i}")
                a.emit(_st(P + RECENT + i))

    def directory(self):
        """Sixteen rows of 16 categorical bytes, 4 packed latch bytes, far PC."""
        link, net = self.link, self.net
        link.put(
            self.router,
            ENTRY,
            bytes(STATE_GAIN * (8 - j.bit_count()) for j in range(256)),
        )
        a = _Asm(0x4100)
        # HL = $5000 + 384 * (latches & 31)
        a.emit(
            _ld(hw.STATE + LATCH),
            0xE6,
            31,
            0x47,
            0x87,
            0x80,
            0x6F,
            0x26,
            0,
            bytes([0x29]) * 7,
            0x11,
            _word(0x5000),
            0x19,
            _save_hl(PTR),
            _set(INDEX, 0),
        )
        a.label("row")
        a.emit(link.check(), _load_hl(PTR), 0x06, 0)
        for col in net.coarse_cols:
            a.emit(0x2A, 0x4F, _ld(hw.OBS + int(col)), 0xB9, 0x20, 1, 0x04)
        a.emit(0x16, 0x40)
        for i in range(4):
            a.emit(0x2A, 0x4F, _ld(hw.STATE + LATCH + i), 0xA9, 0x5F, 0x1A, 0x80, 0x47)
        a.emit(_ld(INDEX), 0xA7)
        a.jump("replace", 0x28)
        a.emit(_ld(hw.BEST), 0xB8)
        a.jump("skip", 0x30)
        a.label("replace")
        a.emit(0x78, _st(hw.BEST), _save_hl(TARGET))
        a.label("skip")
        a.emit(
            0x11,
            _word(4),
            0x19,
            _save_hl(PTR),
            0x21,
            _word(INDEX),
            0x34,
            0x7E,
            0xFE,
            DIRECTORY,
        )
        a.jump("row", 0xC2)
        a.emit(
            _load_hl(TARGET),
            0x2A,
            0x4F,
            0x2A,
            0x47,
            0x2A,
            0x66,
            0x6F,
            _jp(link.symbols["switch"]),
        )
        assert a.here < 0x5000
        link.put(self.router, a.origin, a.finish())
        for e in range(net.size):
            row = (
                net.coarse[e].tobytes()
                + packed(net.context[e]).tobytes()
                + _word(self.data + e // PER_BANK)
                + _word(ENTRY + 16 * (e % PER_BANK))
            )
            assert len(row) == COARSE + 8
            link.put(self.router, 0x5000 + 24 * e, row)

    def slices(self, first):
        """One bounded copy kernel per data bank. Resume at 192-byte boundaries."""
        link = self.link
        bank = self.data + first // PER_BANK
        a = _Asm(ENTRY)
        for slot in range(PER_BANK):
            e = first + slot
            at = DATA + slot * SLAB
            if e < self.net.size:
                link.put(bank, at, slab(self.net, e))
            assert a.here == ENTRY + 16 * slot
            a.emit(
                _set(EXPERT, (self.base + e) & 255),
                _set(EXPERT + 1, (self.base + e) >> 8),
                0x21,
                _word(at),
            )
            a.jump("start")
        # Reserve every entry even in the last partial bank. Appending
        # experts never rewrites an installed jump or moves its deadline.
        assert a.here == ENTRY + 16 * PER_BANK
        a.label("start")
        for i in range(6):
            a.emit(
                _save_hl(PTR), link.check(), _load_hl(PTR), 0x11, _word(UP + i * 192)
            )
            a.jump("copy", 0xCD)
        a.emit(link.far(self.start, self.fine))
        a.label("copy")
        a.emit(bytes([0x2A, 0x12, 0x13]) * 192, 0xC9)
        assert a.here <= DATA
        link.put(bank, ENTRY, a.finish())

    def readout(self):
        # Each page is one possible input block. Offset is a packed weight
        # block. The tables contain local dot products, never logits/actions.
        link = self.link
        for base, width, radix in ((0x40, 3, 3), (0x60, 4, 2)):
            x = np.arange(radix**width)[:, None] // (radix ** np.arange(width)) % radix
            w = np.arange(3**width)[:, None] // (3 ** np.arange(width)) % 3 - 1
            lookup = ((x - int(radix == 3)) @ w.T).astype("i1")
            for page, row in enumerate(lookup, base):
                link.put(self.mlp, page << 8, row.tobytes())
        a = _Asm(0x7000)
        # RR C puts the first sign at bit 4 after four dots. CPL converts
        # signs to activations, SWAP moves the nibble into the page number.
        for block in range(8):
            a.emit(link.check(), 0x11, _word(UP + 32 * block), 0x0E, 0)
            for _ in range(4):
                a.jump("up", 0xCD)
                a.emit(0x87, 0xCB, 0x19)  # RR C, sign into bit 7
            a.emit(0x79, 0x2F, 0xCB, 0x37, 0xE6, 15, 0xF6, 0x60, _st(H + block))
        for i in range(8):
            if not i % 4:
                a.emit(link.check())
            a.emit(0x11, _word(HEAD + 8 * i))
            a.jump("head", 0xCD)
            a.emit(
                0x47,
                0x87,
                0x80,
                _st(hw.NEXT_LOGITS + 2 * i),
                0x87,
                0x9F,
                _st(hw.NEXT_LOGITS + 2 * i + 1),
            )
        a.emit(link.check(), link.far(hw.DRIVER, 0x4800))
        for name, src in (("up", X), ("head", H)):
            a.label(name)
            a.emit(0x06, 0)
            for j in range(8):
                a.emit(0x1A, 0x1C, 0x6F, _ld(src + j), 0x67, 0x7E, 0x80, 0x47)
            a.emit(0xC9)
        link.put(self.mlp, a.origin, a.finish())


class CompactLink(hw._Link):
    def __init__(self, net):
        cfg = HauntedConfig(
            128, 32, DIRECTORY, compact=True, mt4_decay_raws=MT4_SLOW_RAWS
        )
        super().__init__(cfg, {}, 24, 0.17, 61, 20, False)
        self.net = net

    def norm_tables(self):
        self.banks = self.banks[:1]

    def input_stage(self):
        self.put(hw.DRIVER, 0x6000, self.check() + self.far(hw.DRIVER + 1, ENTRY))

    def driver(self):
        super().driver()
        old = (
            b"\x21"
            + _word(P)
            + b"\x11"
            + _word(hw.STATE)
            + bytes([0x2A, 0xEE, 128, 0x12, 0x1C]) * 128
            + _ld(hw.NEXT_EXPERT)
            + _st(hw.EXPERT)
        )
        start = hw.BANK + self.banks[0].index(old)
        self.put(hw.DRIVER, start, _jp(COMMIT))
        self.put(hw.DRIVER, COMMIT, _commit(start + len(old)))

    def network(self):
        self.sampler(0.17)
        Kernel(self, self.net).emit()


def compile_cart(net: Net, path: Path = OUT / "scale.gb", red: Path = Path("red.gb")):
    source = red.read_bytes()
    if hashlib.sha256(source).hexdigest() != hw.RED_SHA256:
        raise ValueError("Clean US Red required")
    link = CompactLink(net)
    build = link.link(source)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(build.rom)
    return Cartridge(link.cfg, {}, build, path, 0.17, 61)
