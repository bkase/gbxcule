"""Weights-as-code SM83 linker for the integer memory network.

Each row is restartable only at its leading deadline check. The driver
publishes a pending state and at most one ring slot in a single Joypad
commit, so a takeover can abandon even the final inference slice.
"""

from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np

from gbxcule.rl import haunted_sm83 as hw
from gbxcule.rl.haunted_sm83 import _Asm, _jp, _ld, _set, _st, _word
from gbxcule.rl.haunted_spec import HauntedConfig
from gbxcule.rl.haunted_verify import Cartridge

from .model import Net, pack

# Offsets in committed STATE and (through WRITE inclusive) NEXT_STATE.
# Bytes 0..3 contain packed latches. No telemetry is read by the game.
INDEX, VALUE, DIST, CONTEXT, WRITE = 4, 6, 14, 17, 18
CURSOR, COUNT, LAST = 19, 20, 21
P = hw.NEXT_STATE
QUERY, Z, SET, RESET, RING = 0xA200, 0xA300, 0xA400, 0xA420, 0xA800
COMMIT = 0x6200
SECOND = 0xA600


def _dot(row: np.ndarray, bias: int) -> bytes:
    """Add/subtract bipolar bytes modulo 256, with bounded final result."""
    data = bytearray((0x26, Z >> 8, 0x3E, bias & 255))
    for i in np.flatnonzero(row):
        data.extend((0x2E, int(i), 0x86 if row[i] > 0 else 0x96))
    return bytes(data)


def _argmax(i: int, dest: int) -> bytes:
    a = _Asm()
    a.emit(0x47)  # B = unsigned score
    if i:
        a.emit(_ld(hw.BEST), 0xB8)
        a.jump("keep", 0x30)
    a.emit(0x78, _st(hw.BEST), _set(dest, i))
    a.label("keep")
    return a.finish()


def _pack(src: int, dst: int) -> bytes:
    # Shift the sign bits into C, then invert so that +1 encodes one.
    a = _Asm()
    for j in reversed(range(8)):
        a.emit(_ld(src + j), 0x87, 0xCB, 0x11)
    a.emit(0x79, 0x2F, _st(dst))
    return a.finish()


def _hamming(key: bytes | int, width: int) -> bytes:
    """A = mismatch count. H points at the local 256-byte popcount page."""
    a = _Asm()
    a.emit(0x26, 0x40)
    for j in range(width):
        a.emit(_ld(QUERY + j))
        if isinstance(key, bytes):
            a.emit(0xEE, key[j])  # XOR immediate ROM weight
        else:
            a.emit(0x47, _ld(int(key) + j), 0xA8)  # XOR live SRAM key
        a.emit(0x6F, 0x7E)
        if j:
            a.emit(0x81)
        if j + 1 < width:
            a.emit(0x4F)
    return a.finish()


class NeuralLink(hw._Link):
    def __init__(self, net: Net):
        net.validate()
        self.net = net
        self.width = net.bits // 8
        # The driver zeroes this span, including validity count and cursor.
        telemetry = LAST + 2 * self.width + (18 if net.top == 2 else 0)
        cfg = HauntedConfig(
            4 * ((telemetry + 3) // 4), 1, len(net.router), compact=True
        )
        super().__init__(cfg, {}, 24, None, 1989, 6, False)

    def norm_tables(self):
        self.banks = self.banks[:1]
        self.tables = bytes(i.bit_count() for i in range(256))
        self.bank_entry = 0x4100

    def input_stage(self):
        self.put(
            hw.DRIVER, 0x6000, self.check() + self.far(hw.DRIVER + 1, self.bank_entry)
        )

    def driver(self):
        super().driver()
        # Substitute the state publication block only. The caller preserves
        # the game registers and uses its own private SRAM stack.
        original = (
            b"\x21"
            + _word(P)
            + b"\x11"
            + _word(hw.STATE)
            + bytes((0x2A, 0xEE, 128, 0x12, 0x1C)) * self.cfg.d_model
        )
        start = self.banks[0].index(original) + hw.BANK
        self.put(hw.DRIVER, start, b"\xcd" + _word(COMMIT) + _jp(start + len(original)))
        a = _Asm(COMMIT)
        a.emit(
            0x21,
            _word(P),
            0x11,
            _word(hw.STATE),
            bytes((0x2A, 0x12, 0x1C)) * (WRITE + 1),
        )
        if self.net.top == 2:
            # Publish raw runner-up V, its index and raw winner V as well as
            # the blended value. This makes ties observable to the verifier.
            a.emit(
                0x21,
                _word(SECOND + 1),
                0x11,
                _word(hw.STATE + LAST + 2 * self.width),
                bytes((0x2A, 0x12, 0x1C)) * 18,
            )
        # Write (-1 means reject) is a learned scalar, independent of time.
        a.emit(_ld(P + WRITE), 0x87, 0xD8)
        a.emit(_ld(hw.STATE + CURSOR), 0x6F, 0x26, 0)
        a.emit(bytes([0x29]) * (self.width.bit_length() - 1))
        a.emit(0x11, _word(RING), 0x19)
        for j in range(self.width):
            a.emit(
                _ld(hw.STATE + LAST + j),
                _st(hw.STATE + LAST + self.width + j),
                _ld(QUERY + j),
                0x22,
                _st(hw.STATE + LAST + j),
            )
        a.emit(
            _ld(hw.STATE + CURSOR),
            0x3C,
            0xE6,
            self.net.slots - 1,
            _st(hw.STATE + CURSOR),
        )
        a.emit(
            0x21, _word(hw.STATE + COUNT), 0x7E, 0xFE, self.net.slots, 0xD0, 0x34, 0xC9
        )
        assert a.here < 0x7800
        self.put(hw.DRIVER, COMMIT, a.finish())

    def page(self, data: bytes) -> int:
        page = 0x7F - len(self.pages)
        self.pages[page] = page
        self.put(self.bank, page << 8, data)
        return page

    def encoder(self):
        net = self.net
        for i, (cols, weights, level) in enumerate(
            zip(net.columns, net.weight, net.threshold, strict=True)
        ):
            live = np.flatnonzero(weights.any(1))
            self.reserve(128 + len(live) * 256)
            a = _Asm()
            # C = 8 + partial signed dot. CP turns a miss into carry.
            a.emit(0x0E, 8)
            for j in live:
                page = self.page(weights[j].tobytes())
                a.emit(_ld(hw.OBS + int(cols[j])), 0x6F, 0x26, page, 0x7E, 0x81, 0x4F)
            if i < net.bits:
                dest = Z + i
            elif i < net.bits + net.latches:
                dest = SET + i - net.bits
            elif i < net.bits + 2 * net.latches:
                dest = RESET + i - net.bits - net.latches
            else:
                dest = P + WRITE
            a.emit(0x79, 0xFE, 8 + int(level), 0x9F, 0xF6, 1, _st(dest))
            self.row(a.finish())
        for j in range(self.width):
            self.row(_pack(Z + 8 * j, QUERY + j))

    def latches(self):
        for j in range(self.net.latches):
            a = _Asm()
            a.emit(_ld(SET + j), 0x87, 0x3E, 1)
            a.jump("done", 0x30)
            a.emit(_ld(RESET + j), 0x87, 0x3E, 255)
            a.jump("done", 0x30)
            a.emit(_ld(hw.STATE + j // 8), 0xE6, 1 << (j % 8), 0x3E, 255)
            a.jump("done", 0x28)
            a.emit(0x3E, 1)
            a.label("done")
            a.emit(_st(Z + self.net.bits + j))
            self.row(a.finish())
            if j % 8 == 7:
                self.row(_pack(Z + self.net.bits + j - 7, P + j // 8))
        for j in range(self.net.latches // 8, 4):
            self.row(_set(P + j, 0))

    def top_two(self, a: _Asm, i: int, value: np.ndarray):
        # On improvement shift the current winner into second place.
        # Equal scores keep their original order.
        a.emit(0x21, _word(SECOND), 0xBE)
        a.jump("keep", 0x30)
        a.emit(0x47, 0x21, _word(hw.BEST), 0xBE)
        a.jump("second", 0x30)
        a.emit(
            0x7E,
            0x70,
            _st(SECOND),
            _ld(P + INDEX),
            _st(SECOND + 9),
            _ld(P + INDEX + 1),
            _st(SECOND + 10),
            0x21,
            _word(P + VALUE),
            0x11,
            _word(SECOND + 1),
            bytes((0x2A, 0x12, 0x1C)) * 8,
            0x21,
            _word(P + VALUE),
            _set(P + INDEX, i & 255),
            _set(P + INDEX + 1, i >> 8),
        )
        a.jump("write", 0x18)
        a.label("second")
        a.emit(
            _st(SECOND),
            _set(SECOND + 9, i & 255),
            _set(SECOND + 10, i >> 8),
            0x21,
            _word(SECOND + 1),
        )
        a.label("write")
        for v in value:
            a.emit(0x36, int(v) & 255, 0x2C)

    def mix(self, binary: bool):
        for j in range(8):
            a = _Asm()
            a.emit(_ld(P + VALUE + j), _st(SECOND + 11 + j))
            a.emit(_ld(SECOND), 0x21, _word(hw.BEST), 0x96)
            a.jump("tie", 0x28)
            a.emit(0xFE, 3 if binary else 5)
            a.jump("done", 0x30)
            a.emit(
                _ld(P + VALUE + j),
                0x47,
                0x87,
                0x80,
                0x21,
                _word(SECOND + 1 + j),
                0x86,
                0xCB,
                0x2F,
            )
            a.jump("average", 0x18)
            a.label("tie")
            a.emit(_ld(P + VALUE + j), 0x21, _word(SECOND + 1 + j), 0x86)
            a.label("average")
            a.emit(0xCB, 0x2F, _st(P + VALUE + j))
            a.label("done")
            self.row(a.finish())

    def retrieval(self):
        net = self.net
        binary = net.binary
        self.row(_set(hw.BEST, 255))
        if net.top == 2:
            self.row(_set(SECOND, 255))
        for i, (key, value) in enumerate(zip(net.keys, net.values, strict=True)):
            a = _Asm()
            if binary:
                a.emit(_hamming(pack(key).tobytes(), self.width))
            else:
                # Equal support. Subtract dot from support to get 2 * misses.
                a.emit(_dot(-key, int(np.count_nonzero(key))))
            if net.top == 2:
                self.top_two(a, i, value)
            else:
                a.emit(0x21, _word(hw.BEST), 0xBE)
                a.jump("keep", 0x30)
                a.emit(0x77, _set(P + INDEX, i & 255), _set(P + INDEX + 1, i >> 8))
                for j, v in enumerate(value):
                    a.emit(_set(P + VALUE + j, int(v) & 255))
            a.label("keep")
            self.row(a.finish())

        if net.top == 2:
            self.mix(binary)

    def episode(self):
        net = self.net
        for j in range(3):
            self.row(_set(P + DIST + j, net.bits + 1))
        for i in range(net.slots + 2):
            # Never query a stale battery slot. The two newest copies make
            # lag-1 and lag-2 reads independent of ring wrap and slot order.
            if i < net.slots:
                need, src, dst = i + 1, RING + i * self.width, P + DIST
            else:
                j = i - net.slots
                need, src, dst = (
                    j + 1,
                    hw.STATE + LAST + j * self.width,
                    P + DIST + j + 1,
                )
            body = (
                _hamming(src, self.width) + b"\x21" + _word(dst) + b"\xbe\x30\x01\x77"
            )
            self.reserve(len(body) + 13)
            self.write(
                self.check()
                + _ld(hw.STATE + COUNT)
                + bytes([0xFE, need, 0xDA])
                + _word(self.loc + 13 + len(body))
                + body
            )
        self.chunk = 0
        for i, weights in enumerate(net.read):
            self.reserve(128 + 3 * 256)
            a = _Asm()
            a.emit(0x0E, 128)
            for j, row in enumerate(weights):
                page = self.page(row.tobytes())
                a.emit(_ld(P + DIST + j), 0x6F, 0x26, page, 0x7E, 0x81, 0x4F)
            a.emit(_argmax(i, P + CONTEXT))
            self.row(a.finish())
        dst = Z + net.bits + net.latches
        for j in range(4):
            self.row(_set(dst + j, 255))
        self.row(
            _ld(P + CONTEXT) + bytes((0xC6, dst & 255, 0x6F, 0x26, dst >> 8, 0x36, 1))
        )

    def dispatch(self):
        for i, row in enumerate(self.net.router):
            self.row(_dot(row, 128) + _argmax(i, hw.NEXT_EXPERT))
        # Banked pointer table. The SM83 executes only the winning expert.
        n = len(self.net.router)
        self.reserve(64 + 4 * n)
        a = _Asm(self.loc)
        a.emit(_ld(hw.NEXT_EXPERT), 0x6F, 0x26, 0, 0x29, 0x29)
        a.jump("table", 0x11)
        a.emit(
            0x19, 0x2A, 0x4F, 0x2A, 0x47, 0x2A, 0x66, 0x6F, _jp(self.symbols["switch"])
        )
        a.label("table")
        self.write(a.finish())
        bank, table = self.bank, self.loc
        self.write(bytes(4 * n))
        for e, expert in enumerate(self.net.expert):
            self.chunk = 0
            self.put(bank, table + 4 * e, _word(self.bank) + _word(self.loc))
            for j, row in enumerate(expert):
                a = _Asm()
                a.emit(_dot(row, 128 + int(self.net.bias[e, j])))
                # Shared readout adds an integer weight for each positive
                # bipolar cell. No cell or button is special to the compiler.
                for k in np.flatnonzero(self.net.residual[:, j]):
                    a.emit(
                        0x21,
                        _word(Z + self.net.bits + int(k)),
                        0xCB,
                        0x7E,
                        0x20,
                        2,
                        0xC6,
                        int(self.net.residual[k, j]) & 255,
                    )
                a.emit(
                    0x21,
                    _word(P + VALUE + j),
                    0x86,
                    0x47,
                    0xEE,
                    128,
                    _st(hw.NEXT_LOGITS + 2 * j),
                    0x87,
                    0x9F,
                    _st(hw.NEXT_LOGITS + 2 * j + 1),
                    0x78,
                    _argmax(j, hw.NEXT_ACTION),
                )
                self.row(a.finish())
            self.reserve(8)
            self.write(_set(hw.STATUS, hw.READY) + _jp(self.symbols["leave"]))

    def network(self):
        self.new_bank()
        self.encoder()
        self.latches()
        self.symbols.update(hop_bank=self.bank, hop_start=self.loc)
        self.retrieval()
        self.symbols.update(hop_end_bank=self.bank, hop_end=self.loc)
        self.episode()
        self.dispatch()


def compile_cart(net: Net, path: Path, red: Path = Path("red.gb")) -> Cartridge:
    source = red.read_bytes()
    if hashlib.sha256(source).hexdigest() != hw.RED_SHA256:
        raise ValueError("expected clean US Red")
    linker = NeuralLink(net)
    build = linker.link(source)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(build.rom)
    return Cartridge(linker.cfg, {}, build, path)
