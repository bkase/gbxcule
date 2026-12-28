"""Link an OBS_V1 or OBS_V2c MT4 / top-1 MoE into a user-supplied US Red.

The SM83 runs one non-preemptible row group at a time during DelayFrame. A
deadline check spills just a far PC into battery RAM. There are no live registers
at these boundaries. The original VBlank poll owns the physical override and
publishes completed decisions atomically. All scratch, including the computation
stack, is in MBC5 SRAM bank 4. The game never sees a switched-out code bank.
"""

from __future__ import annotations

import hashlib
import struct
import zlib
from collections.abc import Iterator
from dataclasses import dataclass

import numpy as np

from gbxcule.rl.haunted_spec import (
    ACTION_MASKS,
    EMBED_GROUPS,
    GELU_LUT,
    HUD_V2C,
    HauntedConfig,
    Tensors,
    gumbel_table,
    validate_checkpoint,
)

RED_SHA256 = "5ca7ba01642a3b27b0cc0b5349b52792795b62d3ed977e98a09390659af96b7b"
BANK = 0x4000
DRIVER = 0x40
SRAM_BANK = 4
SRAM_SIZE = 128 * 1024
# Telemetry layout (all words little endian). Q values in STATE are signed.
MAGIC = 0xA000
STATUS, ACTION, EXPERT, EXPERT2 = 0xA002, 0xA003, 0xA004, 0xA005
DECISIONS, SABOTAGES, TICKS = 0xA006, 0xA008, 0xA00A
REMAIN, SABOTAGE, BUTTON = 0xA00C, 0xA00D, 0xA00E
STATE = 0xA020
LOGITS, RNG = 0xA0A0, 0xA0B0
OBS = 0xA100
TELEMETRY_SIZE = OBS + 138 - MAGIC
IDLE, HUMAN, CAPTURE, BUSY, READY = range(5)
SELECT_MASK = 0x04

# Aligned vectors use offset binary x+128. $A600 has room for 256 hidden units.
EMBED, X, NORM, NEXT_STATE, HIDDEN = 0xA200, 0xA300, 0xA400, 0xA500, 0xA600
BEST, NEXT_EXPERT, NEXT_ACTION = 0xA700, 0xA702, 0xA704
PC, ROM_BANK, NORM_RETURN = 0xA706, 0xA708, 0xA70A
NEXT_LOGITS, NEXT_RNG = 0xA730, 0xA740
GAME_SP, GAME_RAM, GAME_ENABLE = 0xA710, 0xA712, 0xA713
MODE, WAITED, START_DIV, ELAPSED = 0xA714, 0xA715, 0xA716, 0xA717
METER = 0xA719
SY, SX, WY, WX, BG, WIN, ROW = range(0xA720, 0xA727)
JOY_ENTRY, FIXED, ENTRY, LEAVE = 0x3FA6, 0xBE, 0x4000, 0x4100
BANK_ENTRY = 0x4500
# Each work bank starts with GELU and the four MT4 tables.
FIRST_CODE = 0x46
NORM_ENTRY = 0x4200
NORM_APPLY = 0x6000


def _word(x: int) -> bytes:
    return struct.pack("<H", x)


def _ld(addr: int) -> bytes:
    return b"\xfa" + _word(addr)


def _st(addr: int) -> bytes:
    return b"\xea" + _word(addr)


def _set(addr: int, value: int) -> bytes:
    return bytes((0x3E, value)) + _st(addr)


def _jp(addr: int) -> bytes:
    return b"\xc3" + _word(addr)


def _load_pair(addr: int, hi: int, lo: int) -> bytes:
    return _ld(addr) + bytes([lo]) + _ld(addr + 1) + bytes([hi])


class _Asm:
    """Small two-pass assembler for absolute branches and signed JR offsets."""

    def __init__(self, origin: int = 0):
        self.origin = origin
        self.data = bytearray()
        self.labels: dict[str, int] = {}
        self.fixups: list[tuple[int, str, bool]] = []

    @property
    def here(self) -> int:
        return self.origin + len(self.data)

    def emit(self, *parts: int | bytes | bytearray) -> None:
        for part in parts:
            if isinstance(part, int):
                self.data.append(part)
            else:
                self.data.extend(part)

    def label(self, name: str) -> None:
        if name in self.labels:
            raise ValueError(f"duplicate label {name}")
        self.labels[name] = self.here

    def jump(self, name: str, op: int = 0xC3) -> None:
        relative = op in (0x18, 0x20, 0x28, 0x30, 0x38)
        self.emit(op)
        self.fixups.append((len(self.data), name, relative))
        self.emit(bytes(1 if relative else 2))

    def finish(self) -> bytes:
        for pos, name, relative in self.fixups:
            if relative:
                delta = self.labels[name] - self.origin - pos - 1
                if not -128 <= delta <= 127:
                    raise ValueError(f"JR {name} out of range")
                self.data[pos] = delta & 255
            else:
                self.data[pos : pos + 2] = _word(self.labels[name])
        return bytes(self.data)


@dataclass(frozen=True)
class Build:
    rom: bytes
    banks_used: int
    symbols: dict[str, int]


class _CapacityError(ValueError):
    pass


class _Link:
    def __init__(
        self,
        cfg: HauntedConfig,
        tensors: Tensors,
        cadence: int,
        sampling_scale: float | None,
        seed: int,
        capture_frame: int,
        use_tables: bool,
        optimize: bool = False,
    ):
        self.optimize = optimize
        self.bank_entry = BANK_ENTRY
        self.capture_frame = capture_frame
        self.use_tables = use_tables
        self.pages: dict[int, int] = {}
        self.sampling_scale, self.seed = sampling_scale, seed
        self.cfg, self.t, self.cadence = cfg, tensors, cadence
        self.banks = [bytearray(BANK) for _ in range(FIRST_CODE - DRIVER)]
        self.symbols: dict[str, int] = {}
        self.tables = (GELU_LUT.astype(np.int16) + 128).astype(np.uint8).tobytes()
        for rate in cfg.mt4_decay_raws:
            # Q0.8 multiplication with ties away, folded into a byte lookup.
            self.tables += bytes(
                128 + ((abs(q) * rate + 128) >> 8) * (-1 if q < 0 else 1)
                for q in ((i ^ 128) - 128 for i in range(256))
            )
        self.loc = 0
        self.chunk = 0
        self.fixed()

    def put(self, bank: int, address: int, data: bytes) -> None:
        if not BANK <= address <= 2 * BANK - len(data):
            raise ValueError(f"bank {bank} overflow at {address:x} + {len(data)}")
        self.banks[bank - DRIVER][address - BANK : address - BANK + len(data)] = data

    def fixed(self) -> None:
        """Two unused ROM0 spans. Interrupts are already masked during VBlank."""
        f = _Asm(FIXED)
        # Red saves and picture decoding can leave SRAM enabled across VBlank.
        # Mirror its bank selects. Mask IE for this small window, preserving IME.
        f.label("select_ram")
        f.emit(
            0xC5, 0x47, 0xF0, 0xFF, 0x4F, 0x3E, 0, 0xE0, 0xFF, _set(0x4000, SRAM_BANK)
        )
        f.emit(0x78, _st(GAME_RAM), _st(0x4000), 0x79, 0xE0, 0xFF, 0x78, 0xC1, 0xC9)
        # Reset transient state even if an old cartridge save contains a far PC.
        f.label("boot")
        f.emit(
            0x47,
            _set(0, 10),
            _set(0x4000, SRAM_BANK),
            0xAF,
            _st(MAGIC),
            _st(GAME_RAM),
            _st(0x4000),
            _st(0),
            0x78,
            _jp(0x150),
        )
        self.fixed_code = f.finish()
        self.symbols.update(f.labels)
        a = _Asm(JOY_ENTRY)
        a.label("joy")
        a.emit(0xB0, 0xE0, 0xF8, 0xA7)  # replay OR B, pass through, clear carry
        a.jump("enter", 0x18)
        a.label("idle")
        # No VBlank can wake DelayFrame while LCDC.7 is clear. Return as
        # though the wait completed, without starting a STAT polling loop.
        a.emit(0xF0, 0x40, 0x07)
        a.jump("lcd_on", 0x38)
        a.emit(0xAF, 0xE0, 0xD6, 0xD9)
        a.label("lcd_on")
        a.emit(0x3E, 1, 0xE0, 0xD6, 0x37)
        a.label("enter")
        a.emit(_set(0x2000, DRIVER), _jp(ENTRY))
        a.label("restore")
        # MBC3 aliases bank 0 to 1. MBC5 really maps bank 0. Preserve
        # the mode in carry and leave Red's HRAM mirror untouched.
        a.emit(0xF0, 0xB8, 0x3C, 0x3D, 0x20, 1, 0x3C)
        a.label("restore_bank")
        a.emit(_st(0x2000), 0xD2, _word(0x195))
        # Test hVBlankOccurred before HALT in case an interrupt is pending.
        a.emit(0xFB, _jp(0x20B4))  # LDH A,[hVBlankOccurred] just after HALT
        a.label("switch")  # BC bank, HL code address, D optional parameter
        a.emit(
            0x78, _st(ROM_BANK + 1), _st(0x3000), 0x79, _st(ROM_BANK), _st(0x2000), 0xE9
        )
        a.label("deadline")
        # Return if LY < A. Otherwise spill PC *at* the five-byte check, so
        # a late entry on the next frame cannot skip the time check.
        a.emit(
            0x47,
            0xF0,
            0x44,
            0xB8,
            0xD8,
            0xE1,
            0x11,
            _word(65531),
            0x19,
            0x7D,
            _st(PC),
            0x7C,
            _st(PC + 1),
        )
        a.label("leave")
        a.emit(0xAF, _st(0x3000), _set(0x2000, DRIVER), _jp(LEAVE))
        self.trampoline = a.finish()
        self.symbols.update(a.labels)
        if f.here > 0x100 or a.here > 0x4000:
            raise ValueError(f"ROM0 trampoline overflow {f.here:x} {a.here:x}")

    def far(self, bank: int, pc: int) -> bytes:
        return b"\x01" + _word(bank) + b"\x21" + _word(pc) + _jp(self.symbols["switch"])

    def check(self, ly: int = 126) -> bytes:
        return bytes([0x3E, ly, 0xCD]) + _word(self.symbols["deadline"])

    def new_bank(self) -> None:
        if DRIVER + len(self.banks) >= 512:
            raise _CapacityError("program exceeds 8 MiB MBC5 capacity")
        self.banks.append(bytearray(BANK))
        self.put(self.bank, BANK, self.tables[: self.bank_entry - BANK])
        self.loc = self.bank_entry
        self.pages.clear()
        self.chunk = 0

    @property
    def bank(self) -> int:
        return DRIVER + len(self.banks) - 1

    def reserve(self, size: int) -> None:
        if self.loc + size + 9 > 0x8000 - 256 * len(self.pages):
            self.put(self.bank, self.loc, self.far(self.bank + 1, self.bank_entry))
            self.new_bank()

    def write(self, data: bytes) -> None:
        self.put(self.bank, self.loc, data)
        self.loc += len(data)

    def row(self, data: bytes, scale: int = 0, fixup: int = 0) -> None:
        # Maximum dense row is 256 trits, <2,000 M-cycles including
        # scaling. Smaller groups keep their overhead below one STAT line.
        self.reserve(len(data) + 5 + (256 if scale and scale not in self.pages else 0))
        if scale:
            # Cache exact one-byte magnitudes at the top of this bank. Slow
            # path and fast path round identically. Relocate after packing.
            if scale not in self.pages:
                page = 0x7F - len(self.pages)
                self.pages[scale] = page
                values = bytes((v * scale + 128) >> 8 for v in range(256))
                self.put(self.bank, page << 8, values)
            data = data[:fixup] + bytes([self.pages[scale]]) + data[fixup + 1 :]
        if not self.chunk or self.chunk + len(data) > (1000 if self.optimize else 720):
            self.write(self.check(120 if len(data) > 1100 else 126))
            self.chunk = 0
        self.write(data)
        self.chunk += len(data)

    def call_norm(self) -> None:
        self.reserve(40)
        self.write(self.check(140 - (36 * self.cfg.d_model + 350) // 114))
        addr = self.loc + 29
        self.write(
            _set(NORM_RETURN, self.bank & 255)
            + _set(NORM_RETURN + 1, self.bank >> 8)
            + _set(NORM_RETURN + 2, addr & 255)
            + _set(NORM_RETURN + 3, addr >> 8)
            + self.far(0x41, NORM_ENTRY)
        )
        self.chunk = 0

    def norm_tables(self) -> None:
        d = self.cfg.d_model
        squares = [(i - 128) ** 2 for i in range(256)]
        self.put(
            0x41,
            0x4000,
            bytes(v & 255 for v in squares) + bytes(v >> 8 for v in squares),
        )
        a = _Asm(NORM_ENTRY)
        a.emit(0x06, 0, 0x11, 0, 0, 0x26, 0x40)  # B:DE accumulates up to 128*127^2
        for i in range(d):
            a.emit(
                _ld(X + i),
                0x6F,
                0x7E,
                0x83,
                0x5F,
                0x24,
                0x7E,
                0x8A,
                0x57,
                0x30,
                1,
                0x04,
                0x25,
            )

        def tree(lo: int, hi: int) -> None:
            # rms >= k iff sum(x*x) >= d*(k*k - 1), even for non-power-of-two d.
            if lo == hi:
                a.emit(
                    0x16,
                    0x40 + (lo - 1) % 32,
                    self.far(0x42 + (lo - 1) // 32, NORM_APPLY),
                )
                return
            mid = (lo + hi + 1) // 2
            limit = d * (mid * mid - 1)
            a.emit(
                0x7B,
                0xD6,
                limit & 255,
                0x7A,
                0xDE,
                (limit >> 8) & 255,
                0x78,
                0xDE,
                limit >> 16,
            )
            a.jump(str(mid), 0xDA)
            tree(mid, hi)
            a.label(str(mid))
            tree(lo, mid - 1)

        tree(1, 127)
        self.put(0x41, NORM_ENTRY, a.finish())
        apply = _Asm()
        apply.emit(0x62)
        for i in range(d):
            apply.emit(_ld(X + i), 0x6F, 0x7E, _st(NORM + i))
        apply.emit(
            _load_pair(NORM_RETURN, 0x47, 0x4F),
            _load_pair(NORM_RETURN + 2, 0x67, 0x6F),
            _jp(self.symbols["switch"]),
        )
        for index in range(4):
            for page in range(32):
                rms = index * 32 + page + 1
                values = bytes(
                    128
                    + min(127, (abs(q) * 127 + 4 * rms) // (8 * rms))
                    * (-1 if q < 0 else 1)
                    for q in range(-128, 128)
                )
                self.put(0x42 + index, 0x4000 + 256 * page, values)
            self.put(0x42 + index, NORM_APPLY, apply.finish())

    def dot(self, weights: np.ndarray, src: int) -> bytes:
        """B:A = signed 16-bit dot. Pre-cancel the offset binary zero point.

        Carry/no-carry take exactly three M-cycles either way. The bound is
        256*127 for hidden, 138*128 for embeddings, 128*127 elsewhere.
        """
        init = -128 * int(weights.sum())
        code = bytearray([0x26, src >> 8, 0x06, (init >> 8) & 255, 0x3E, init & 255])
        indices = np.flatnonzero(weights)
        last = -2
        if self.optimize and indices.size:
            # Fuse LD H and the first LD L. With an even number of nonzeros
            # the prebias low byte is zero, so a leading ADD can be a load.
            last = first = int(indices[0])
            code = bytearray([0x21, first, src >> 8, 0x06, (init >> 8) & 255])
            if weights[first] > 0 and not init & 255:
                code.append(0x7E)
            else:
                code.extend((0x3E, init & 255))
                code.extend(
                    (0x86, 0x30, 1, 0x04)
                    if weights[first] > 0
                    else (0x96, 0x30, 1, 0x05)
                )
            indices = indices[1:]
        for raw_i in indices:
            i = int(raw_i)
            if i == last + 1:
                code.append(0x2C)  # INC L
            else:
                code.extend((0x2E, i))
            if weights[i] > 0:
                code.extend((0x86, 0x30, 1, 0x04))  # ADD [HL] / JR NC / INC B
            else:
                code.extend((0x96, 0x30, 1, 0x05))  # SUB [HL] / JR NC / DEC B
            last = i
        return bytes(code)

    def project(self, name: str, src: int, dst: int, *idx: int) -> None:
        # Rows write disjoint outputs. Sorting by scale reuses lookup pages.
        scales = self.t[name + "_scale"][idx]
        frequency = np.bincount(scales) if self.optimize else None
        for index in np.argsort(scales, kind="stable"):
            i = int(index)
            weights = self.t[name][(*idx, i)]
            scale = int(scales[i])
            fast = 0
            a = _Asm()
            if not scale or not weights.any():
                if self.optimize:
                    if name in ("enc", "up"):
                        self.row(_set(dst + i, 128))
                    elif name == "state_in":
                        page = 0x41 + i // (self.cfg.d_model // 4)
                        self.row(
                            _ld(STATE + i)
                            + bytes([0x6F, 0x26, page, 0x7E])
                            + _st(dst + i)
                        )
                    # Adding a zero residual leaves X intact.
                    continue
                a.emit(0xAF, 0x4F)
            else:
                a.emit(self.dot(weights, src))
                # HL = magnitude, C = sign mask. The state delta may cancel
                # the previous state and must NOT be clipped to 127 here.
                a.emit(0x6F, 0x60, 0x78, 0x87, 0x9F, 0x4F)
                a.jump("positive", 0x28)
                a.emit(0xAF, 0x95, 0x6F, 0x9F, 0x94, 0x67)
                a.label("positive")
                # A private 256-byte page per rare scale can cost more space
                # than the row itself. Reserve pages for repeated scales.
                if (
                    self.use_tables
                    and scale <= 127
                    and (frequency is None or not idx or frequency[scale] >= 2)
                ):
                    fast = scale
                    a.emit(0x7C, 0xA7)
                    a.jump("wide", 0x20)
                    a.emit(0x26)
                    a.label("lookup")
                    a.emit(0, 0x7E)
                    a.jump("scaled", 0x18)
                    a.label("wide")
                limit = 255 if name == "state_in" else 127
                threshold = (limit * 256 - 128 + scale - 1) // scale
                clamp = threshold <= int(np.count_nonzero(weights)) * 128
                if clamp:
                    a.emit(0x7D, 0xD6, threshold & 255, 0x7C, 0xDE, threshold >> 8)
                    a.jump("sat", 0x30)
                # Once below the threshold the shift/add product fits u16.
                if not self.optimize or scale & (scale - 1):
                    a.emit(0x54, 0x5D)
                for bit in bin(scale)[3:]:
                    a.emit(0x29)
                    if bit == "1":
                        a.emit(0x19)
                a.emit(0x7D, 0xC6, 128, 0x7C, 0xCE, 0)
                if clamp:
                    a.jump("scaled", 0x18)
                    a.label("sat")
                    a.emit(0x3E, limit)
                a.label("scaled")
            if name in ("up", "enc"):
                a.emit(0xA9, 0x91)  # restore sign
                if name == "up":
                    a.emit(0x6F, 0x26, 0x40, 0x7E)  # GELU + 128
                else:
                    a.emit(0xEE, 128)
            else:
                a.emit(0x47)
                if name == "state_in":
                    page = 0x41 + i // (self.cfg.d_model // 4)
                    a.emit(_ld(STATE + i), 0x6F, 0x26, page, 0x7E)
                else:
                    a.emit(_ld(dst + i))
                a.emit(0xCB, 0x79)  # BIT 7,C
                a.jump("subtract", 0x20)
                a.emit(0x80)
                a.jump("store", 0x30)
                a.emit(0x3E, 255)
                a.jump("store", 0x18)
                a.label("subtract")
                a.emit(0x90)
                a.jump("low", 0x38)
                a.jump("store", 0x20)
                a.label("low")
                a.emit(0x3E, 1)
                a.label("store")
            a.emit(_st(dst + i))
            self.row(a.finish(), fast, a.labels.get("lookup", 0))

    def argmax(self, weights: np.ndarray, dst: int) -> None:
        for i, w in enumerate(weights):
            a = _Asm()
            a.emit(self.dot(w, NORM), 0x4F, 0x78)
            if dst == NEXT_ACTION:
                # Keep the *raw* logits independently of the sampling mode.
                a.emit(
                    _st(NEXT_LOGITS + 2 * i + 1), 0x79, _st(NEXT_LOGITS + 2 * i), 0x78
                )
            a.emit(0xEE, 128, 0x47)  # biased B:C
            if i:
                a.emit(0x21, _word(BEST), 0x2A, 0x91, 0x7E, 0x98)
                a.jump("keep", 0x30)  # previous >= new, including ties
            a.emit(0x79, _st(BEST), 0x78, _st(BEST + 1), _set(dst, i))
            a.label("keep")
            self.row(a.finish())

    def moe(self, b: int) -> None:
        self.call_norm()
        self.argmax(self.t["router"][b], NEXT_EXPERT + b)
        # Four-byte far pointer per expert. Only the selected branch runs.
        n = self.cfg.n_experts
        self.reserve(64 + 4 * n)
        a = _Asm(self.loc)
        a.emit(_ld(NEXT_EXPERT + b), 0x6F, 0x26, 0, 0x29, 0x29)
        a.jump("table", 0x11)  # LD DE,table
        a.emit(
            0x19, 0x2A, 0x4F, 0x2A, 0x47, 0x2A, 0x66, 0x6F, _jp(self.symbols["switch"])
        )
        a.label("table")
        self.write(a.finish())
        table_bank, table = self.bank, self.loc
        self.write(bytes(4 * n))
        exits = []
        for e in range(n):
            self.chunk = 0
            self.put(table_bank, table + 4 * e, _word(self.bank) + _word(self.loc))
            self.project("up", NORM, HIDDEN, b, e)
            self.project("down", HIDDEN, X, b, e)
            self.reserve(9)
            exits.append((self.bank, self.loc))
            self.write(bytes(9))
        self.reserve(10)
        for bank, addr in exits:
            self.put(bank, addr, self.far(self.bank, self.loc))

    def network(self) -> None:
        self.new_bank()
        self.project("enc", EMBED, X)
        self.call_norm()
        self.project("state_in", NORM, NEXT_STATE)
        if self.optimize:
            # No later bank reads a decay table. Keep just the GELU page.
            self.bank_entry = BANK + 256
        self.project("state_out", NEXT_STATE, X)
        for b in range(self.cfg.n_blocks):
            self.moe(b)
        self.call_norm()
        self.argmax(self.t["head"], NEXT_ACTION)
        self.reserve(14)
        if self.sampling_scale is None:
            self.write(_set(STATUS, READY) + _jp(self.symbols["leave"]))
        else:
            self.write(self.check() + self.far(DRIVER, 0x4800))
            self.sampler(self.sampling_scale)

    def sampler(self, scale: float) -> None:
        table = gumbel_table(scale)
        self.put(
            DRIVER,
            0x7900,
            bytes(x & 255 for x in table) + bytes((x >> 8) & 255 for x in table),
        )
        a = _Asm(0x4800)
        a.emit(_load_pair(RNG, 0x47, 0x4F))
        for i in range(8):
            # BC ^= BC << 7, then >> 9, then << 8 (all modulo 65536).
            a.emit(0x60, 0x69, bytes([0x29]) * 7, 0x7C, 0xA8, 0x47, 0x7D, 0xA9, 0x4F)
            a.emit(0x78, 0xCB, 0x3F, 0xA9, 0x4F, 0xA8, 0x47)
            a.emit(
                0x68,
                0x26,
                0x79,
                _ld(NEXT_LOGITS + 2 * i),
                0x86,
                0x5F,
                0x24,
                _ld(NEXT_LOGITS + 2 * i + 1),
                0x8E,
                0xEE,
                128,
                0x57,
            )
            if i:
                a.emit(0x21, _word(BEST), 0x2A, 0x93, 0x7E, 0x9A)
                a.jump(f"keep{i}", 0x30)
            a.emit(0x7B, _st(BEST), 0x7A, _st(BEST + 1), _set(NEXT_ACTION, i))
            a.label(f"keep{i}")
        a.emit(
            0x79,
            _st(NEXT_RNG),
            0x78,
            _st(NEXT_RNG + 1),
            _set(STATUS, READY),
            _jp(LEAVE),
        )
        self.put(DRIVER, a.origin, a.finish())

    def observation(self) -> None:
        """Build a single hardware snapshot after Red's OAM DMA has returned."""
        a = _Asm(0x5000)
        self.symbols["capture"] = a.here
        shift = bytes([0x0F] * 3 + [0xE6, 31])  # (A >> 3)
        for reg, addr in ((0x42, SY), (0x43, SX), (0x4A, WY)):
            a.emit(0xF0, reg, shift, _st(addr))
        a.emit(0xF0, 0x4B, 0xD6, 7, 0x30, 1, 0xAF, shift, _st(WX))
        a.emit(0xF0, 0x40, 0xE6, 32)
        a.jump("window", 0x20)
        a.emit(_set(WY, 255))
        a.label("window")
        for bit, addr in ((8, BG), (64, WIN)):
            a.emit(0xF0, 0x40, 0xE6, bit, 0x3E, 0x98, 0x28, 2, 0x3E, 0x9C, _st(addr))
        a.emit(0x11, _word(OBS))
        for row in (*range(1, 18, 2), *(() if self.cfg.compact else (13, 15))):
            a.emit(0x3E, row)
            a.jump("row", 0xCD)

        if self.cfg.compact:
            # Share address setup across all samples on one scanline.
            # Increasing columns never cross from window back into BG.
            previous_row = -1
            for (row, col), i in sorted((rc, i) for i, rc in enumerate(HUD_V2C)):
                if previous_row != row:
                    a.emit(0x3E, row)
                    a.jump("address", 0xCD)
                    previous_row = row
                a.emit(0x3E, col, 0xB8)
                a.jump(f"hud_window{i}", 0x30)
                a.emit(0x81, 0xA9, 0xE6, 31, 0xA9, 0x6F)
                a.jump(f"hud_read{i}", 0x18)
                a.label(f"hud_window{i}")
                a.emit(_ld(ROW + 1), 0x67, _ld(ROW + 2), 0xC6, col, 0x6F)
                a.label(f"hud_read{i}")
                a.emit(0xF0, 0x41, 0xE6, 2, 0x20, 0xFA, 0x7E, _st(OBS + 90 + i))
            a.emit(0x11, _word(OBS + 110))

        # Zero padding, then collect in OAM order. Sample only at the *start*
        # of HBlank (not an arbitrary free dot before mode 2). INC L avoids
        # the DMG OAM corruption hazard of a 16-bit increment on $FExx.
        a.emit(0x21, _word(OBS + 110), 0xAF, bytes([0x22]) * 24, 0x21, _word(0xFE00))
        a.label("sprite")
        a.emit(0xF0, 0x44, 0xFE, 142)
        a.jump("retry", 0xD2)
        a.emit(0xF0, 0x41, 0xE6, 2, 0x28, 0xFA)
        a.emit(0xF0, 0x41, 0xE6, 2, 0x20, 0xFA)
        a.emit(0x46, 0x2C, 0x4E, 0x2C, 0x7E, 0x2C, 0x2C, 0xF5)
        for reg, bound in ((0x78, 144), (0x79, 160)):
            a.emit(reg, 0xD6, 8, 0xFE, bound)
            a.jump("reject", 0x30)
        for reg in (0x78, 0x79):
            a.emit(reg, shift, 0x12, 0x1C)
        a.emit(0xF1, 0x12, 0x1C, 0x7B, 0xFE, 134)
        a.jump("meta", 0x28)
        a.jump("next", 0x18)
        a.label("reject")
        a.emit(0xF1)
        a.label("next")
        a.emit(0x7D, 0xFE, 160)
        a.jump("sprite", 0x20)
        a.label("meta")
        a.emit(_ld(ACTION), _st(OBS + 134), _ld(SABOTAGE), _st(OBS + 135))
        a.emit(0xF0, 0x40, 0x0F, 0x0F, 0x0F, 0xE6, 15, _st(OBS + 136))
        a.emit(_ld(SX), 0xE6, 1, 0x87, 0x47, _ld(SY), 0xE6, 1, 0xB0, _st(OBS + 137))
        a.emit(
            _set(STATUS, BUSY),
            _set(PC, 0),
            _set(PC + 1, 0x60),
            _set(ROM_BANK, DRIVER),
            _set(ROM_BANK + 1, 0),
        )
        # Spend remaining cycles on the embedding. Its first instruction
        # checks LY and saves the continuation if the deadline is near.
        a.emit(_jp(0x6000))
        a.label("retry")
        a.emit(_jp(LEAVE))

        a.label("address" if self.cfg.compact else "row")
        # H:C = scrolled row including SCX. For a window row also calculate
        # H and (row_offset-WX) mod 256. The first window column cannot wrap.
        a.emit(_st(ROW), 0x21, _word(SY), 0x86, 0xE6, 31)
        row_offset = bytes([0x6F, 0x26, 0] + [0x29] * 5)
        a.emit(row_offset, _ld(BG), 0x84, 0x67, _ld(SX), 0xB5, 0x4F, 0x06, 255)
        a.emit(_ld(ROW), 0xE5, 0x21, _word(WY), 0x96)
        a.jump("bg", 0x38)
        a.emit(
            row_offset,
            _ld(WIN),
            0x84,
            _st(ROW + 1),
            _ld(WX),
            0x47,
            0x7D,
            0x90,
            _st(ROW + 2),
        )
        a.label("bg")
        a.emit(0xE1)
        if self.cfg.compact:
            a.emit(0xC9)
            a.label("row")
            a.jump("address", 0xCD)
        # Fast path for a row entirely from a single map. The tilemap
        # remains accessible for all 80 mode-2 dots after HBlank. A pair of
        # reads finishes within 19 M-cycles of the successful STAT read.
        a.emit(0x78, 0xFE, 19)
        a.jump("single", 0x30)
        a.emit(0xA7)
        a.jump("mixed", 0xC2)
        a.emit(_ld(ROW + 1), 0x67, _ld(ROW + 2), 0x4F)
        a.label("single")
        for col in range(0, 20, 4):
            a.emit(0x79, 0xC6, col, 0xA9, 0xE6, 31, 0xA9, 0x6F)
            a.emit(0xF0, 0x41, 0xE6, 2, 0x20, 0xFA, 0x7E, 0x12, 0x1C)
            a.emit(0x7D, 0xC6, 2, 0xAD, 0xE6, 31, 0xAD, 0x6F, 0x7E, 0x12, 0x1C)
        a.emit(0xC9)
        a.label("mixed")
        for col in range(0, 20, 2):
            a.emit(0x3E, col, 0xB8)
            a.jump(f"win{col}", 0x30)
            # Replace just the low five bits, wrapping inside a 32-tile row.
            a.emit(0x81, 0xA9, 0xE6, 31, 0xA9, 0x6F)
            a.jump(f"read{col}", 0x18)
            a.label(f"win{col}")
            a.emit(_ld(ROW + 1), 0x67, _ld(ROW + 2), 0xC6, col, 0x6F)
            a.label(f"read{col}")
            a.emit(0xF0, 0x41, 0xE6, 2, 0x20, 0xFA, 0x7E, 0x12, 0x1C)
        a.emit(0xC9)
        if a.here > 0x6000:
            raise ValueError("observation code overflow")
        self.put(DRIVER, a.origin, a.finish())
        self.input_stage()

    def input_stage(self) -> None:
        """Emit the feature transform entered after an atomic screen capture."""
        # Embedding pages convert signed int8 to the offset-binary input grid.
        self.put(
            DRIVER,
            0x7000,
            (self.t["embed"].astype(np.int16) + 128).astype(np.uint8).tobytes(),
        )
        a = _Asm(0x6000)
        for i, group in enumerate(EMBED_GROUPS):
            if i % 46 == 0:
                a.emit(self.check())
            a.emit(0x26, 0x70 + group, _ld(OBS + i), 0x6F, 0x7E, _st(EMBED + i))
        a.emit(self.far(FIRST_CODE, BANK_ENTRY))
        self.put(DRIVER, a.origin, a.finish())

    def driver(self) -> None:
        a = _Asm(ENTRY)
        # Carry distinguishes DelayFrame from VBlank. INC A leaves it intact.
        a.emit(_set(0x4000, SRAM_BANK), _ld(MAGIC), 0x3C, _set(0, 10))
        a.emit(0x08, _word(GAME_SP), 0x31, _word(0xBFFE), 0xC5, 0xD5, 0xE5)
        a.emit(0x3E, 0, 0x20, 2, 0x3E, 255, _st(GAME_ENABLE))
        a.emit(0x3E, 0, 0x17, _st(MODE), _ld(MAGIC), 0xFE, 0x48)
        a.jump("init", 0x20)
        a.emit(_ld(MAGIC + 1), 0xFE, 0x31)
        a.jump("dispatch", 0x28)
        a.label("init")
        a.emit(
            0x21,
            _word(MAGIC),
            0x06,
            32 + self.cfg.d_model,
            0xAF,
            0x22,
            0x05,
            0x20,
            0xFC,
        )
        a.emit(
            _set(MAGIC, 0x48), _set(MAGIC + 1, 0x31), _set(WAITED, 0), _set(METER, 0)
        )
        a.emit(_ld(GAME_RAM), 0xE6, 3, _st(GAME_RAM))
        a.emit(_set(RNG, self.seed & 255), _set(RNG + 1, self.seed >> 8))
        a.label("dispatch")
        a.emit(_ld(MODE), 0xA7, 0xC2, _word(0x4200), _jp(0x4250))
        if a.here > LEAVE:
            raise ValueError("driver entry overflow")
        self.put(DRIVER, ENTRY, a.finish())

        a = _Asm(LEAVE)
        # Accumulate elapsed DIV intervals for active slices only. No writes
        # to DIV/TIMA. Exact M-cycle measurements use separate external hooks.
        a.emit(_ld(METER), 0xA7)
        a.jump("restore", 0x28)
        a.emit(0xF0, 4, 0x21, _word(START_DIV), 0x96, 0x23, 0x86, 0x22, 0x30, 1, 0x34)
        a.label("restore")
        # Restore from the private stack. No game-stack bytes are scratch.
        a.emit(0xAF, _st(METER), _load_pair(GAME_SP, 0x67, 0x6F), 0xF9)
        a.emit(
            _load_pair(0xBFFA, 0x57, 0x5F),
            _load_pair(0xBFFC, 0x47, 0x4F),
            _load_pair(0xBFF8, 0x67, 0x6F),
        )
        a.emit(_ld(MODE), 0x0F, _ld(GAME_ENABLE), 0x3C, _ld(GAME_RAM), _st(0x4000))
        a.emit(0x20, 5, _set(0, 0), _jp(self.symbols["restore"]))
        self.put(DRIVER, LEAVE, a.finish())

        # Normal games invoke DelayFrame once per frame. Menus also use
        # tight input loops with no HALT. In those frames spend a bounded
        # slice after the poll, with a smaller budget for foreground code.
        a = _Asm(0x4200)
        a.emit(_set(WAITED, 1), _jp(0x4600))
        self.put(DRIVER, a.origin, a.finish())
        a = _Asm(0x4250)
        a.emit(0xF0, 0xF8, 0xA7)
        a.jump("ghost", 0x28)
        # Holding SELECT (bit 2) pauses the haunting for full human takeover
        # without leaking SELECT into Red's menus or item-swap shortcuts.
        a.emit(0xE6, 0xFF ^ SELECT_MASK, 0xE0, 0xF8)
        a.emit(_ld(STATUS), 0xFE, HUMAN)
        a.jump("held", 0x28)
        a.emit(0x21, _word(SABOTAGES), 0x34, 0x20, 2, 0x23, 0x34)
        a.label("held")
        a.emit(_set(STATUS, HUMAN), _set(SABOTAGE, 1), 0xAF, _st(REMAIN), _jp(LEAVE))
        a.label("ghost")
        a.emit(0xF0, 0x40, 0xE6, 128, 0xCA, _word(LEAVE))
        a.emit(_ld(REMAIN), 0xA7)
        a.jump("countdown", 0xC2)
        a.emit(_ld(STATUS), 0xFE, READY)
        a.jump("begin", 0xC2)
        # Publish all fields together. Aborting a partial pass never
        # advances the recurrent state or previous action.
        a.emit(0x21, _word(NEXT_STATE), 0x11, _word(STATE))
        a.emit(bytes([0x2A, 0xEE, 128, 0x12, 0x1C]) * self.cfg.d_model)
        for i in range(self.cfg.n_blocks):
            a.emit(_ld(NEXT_EXPERT + i), _st(EXPERT + i))
        a.emit(
            0x21,
            _word(NEXT_LOGITS),
            0x11,
            _word(LOGITS),
            bytes([0x2A, 0x12, 0x1C]) * (16 if self.sampling_scale is None else 18),
        )
        a.emit(_ld(NEXT_ACTION), _st(ACTION), 0x6F, 0x26, 0x78, 0x7E, _st(BUTTON))
        a.emit(_ld(ELAPSED), _st(TICKS), _ld(ELAPSED + 1), _st(TICKS + 1))
        a.emit(
            0x21,
            _word(DECISIONS),
            0x34,
            0x20,
            2,
            0x23,
            0x34,
            0xAF,
            _st(SABOTAGE),
            _st(STATUS),
        )
        a.emit(0x3E, self.cadence)
        a.label("countdown")
        a.emit(0x3D, _st(REMAIN), 0xFE, self.cadence - 8)
        a.jump("schedule", 0x38)
        # Begin the next pass in time to use the released frames. The held
        # button continues to come from the last committed decision.
        a.emit(_ld(BUTTON), 0xE0, 0xF8)
        a.label("schedule")
        a.emit(_ld(REMAIN), 0xFE, self.cadence - self.capture_frame)
        a.jump("end", 0x30)
        a.label("begin")
        a.emit(_ld(STATUS), 0xFE, CAPTURE)
        a.jump("end", 0x30)
        a.emit(_set(STATUS, CAPTURE), 0xAF, _st(ELAPSED), _st(ELAPSED + 1))
        a.label("end")
        a.emit(_ld(WAITED), 0xA7, 0x3E, 0, _st(WAITED), 0xC2, _word(LEAVE), _jp(0x4600))
        if a.here > 0x4600:
            raise ValueError("decision code overflow")
        self.put(DRIVER, a.origin, a.finish())
        self.put(DRIVER, 0x7800, bytes(ACTION_MASKS))

        a = _Asm(0x4600)
        a.emit(0xF0, 0x40, 0xE6, 128, 0xCA, _word(LEAVE))
        a.emit(_ld(STATUS), 0xFE, CAPTURE)
        a.jump("snapshot", 0x28)
        a.emit(0xFE, BUSY, 0xC2, _word(LEAVE))
        a.emit(0xF0, 0x44, 0xFE, 126, 0xD2, _word(LEAVE))
        a.label("work")
        a.emit(0xF0, 4, _st(START_DIV), _set(METER, 1))
        a.emit(
            _load_pair(ROM_BANK, 0x47, 0x4F),
            _load_pair(PC, 0x67, 0x6F),
            _jp(self.symbols["switch"]),
        )
        a.label("snapshot")
        a.emit(0xF0, 0x44, 0xFE, 56, 0xD2, _word(LEAVE))
        a.emit(0xF0, 4, _st(START_DIV), _set(METER, 1), _jp(self.symbols["capture"]))
        self.symbols.update(a.labels)
        self.put(DRIVER, a.origin, a.finish())

    def link(self, red: bytes) -> Build:
        self.norm_tables()
        self.observation()
        self.driver()
        self.network()
        out = bytearray(512 * BANK)
        out[: len(red)] = red
        out[0x101:0x104] = _jp(self.symbols["boot"])
        out[0x147:0x14A] = bytes([0x1B, 8, 4])
        out[0x192:0x195] = _jp(JOY_ENTRY)
        out[0x20AF:0x20B3] = b"\xf3" + _jp(self.symbols["idle"])
        out[FIXED : FIXED + len(self.fixed_code)] = self.fixed_code
        out[JOY_ENTRY : JOY_ENTRY + len(self.trampoline)] = self.trampoline
        # Audited LD [$4000],A sites in this exact source revision. Replace
        # with CALL select_ram. Never search and replace across arbitrary data.
        for addr in (
            0x169D,
            0x16EB,
            0x250D,
            0x60A8,
            0x3ECE1,
            0x7362D,
            0x7369A,
            0x736C7,
            0x73796,
            0x737EC,
            0x73819,
            0x7391A,
            0x73A35,
            0x73A3D,
            0x73A94,
            0x73A9C,
            0x73ADB,
            0x73B5C,
            0x73B8F,
        ):
            if red[addr : addr + 3] != _st(0x4000):
                raise ValueError("unexpected SRAM selector")
            out[addr : addr + 3] = b"\xcd" + _word(self.symbols["select_ram"])
        for bank, data in enumerate(self.banks, DRIVER):
            out[bank * BANK : (bank + 1) * BANK] = data
        out[0x14D] = (-sum(out[0x134:0x14D]) - 25) & 255
        out[0x14E:0x150] = bytes(2)
        out[0x14E:0x150] = (sum(out) & 65535).to_bytes(2, "big")
        return Build(bytes(out), len(self.banks), self.symbols)


def compile_rom(
    red: bytes,
    cfg: HauntedConfig,
    tensors: Tensors,
    cadence: int = 24,
    *,
    capture_frame: int | None = None,
    sampling_scale: float | None = None,
    seed: int = 1989,
    optimize: bool | None = None,
) -> Build:
    """Compile for a physical MBC5, 8 MiB ROM and 128 KiB battery SRAM."""
    if hashlib.sha256(red).hexdigest() != RED_SHA256:
        raise ValueError("wrong source ROM, expected the clean US Red SHA-256")
    if cadence not in (16, 24):
        raise ValueError("cadence must be 16 or 24")
    validate_checkpoint(cfg, tensors)
    if not 1 <= seed <= 65535:
        raise ValueError("expected a nonzero 16-bit seed")
    if capture_frame is None:
        capture_frame = max(1, cadence - 18)
    if not 1 <= capture_frame <= cadence:
        raise ValueError("capture_frame must be in [1, cadence]")
    args = (cfg, tensors, cadence, sampling_scale, seed, capture_frame)
    if optimize is None:
        optimize = cfg.n_experts >= 32
    try:
        return _Link(*args, use_tables=True, optimize=optimize).link(red)
    except _CapacityError:
        # Prioritize fitting all experts over cached row scales.
        return _Link(*args, use_tables=False, optimize=optimize).link(red)


def _edits(red: bytes, build: Build) -> Iterator[tuple[int, bytes]]:
    if hashlib.sha256(red).hexdigest() != RED_SHA256:
        raise ValueError("wrong patch source")
    pos = 0
    while pos < len(red):
        if red[pos] == build.rom[pos]:
            pos += 1
            continue
        start = pos
        while pos < len(red) and red[pos] != build.rom[pos]:
            pos += 1
        yield start, build.rom[start:pos]
    for bank in range(DRIVER, DRIVER + build.banks_used):
        yield bank * BANK, build.rom[bank * BANK : (bank + 1) * BANK]


def ips_patch(red: bytes, build: Build) -> bytes:
    """IPS literals contain only changed bytes and newly generated banks."""
    out = bytearray(b"PATCH")
    for pos, data in _edits(red, build):
        out.extend(pos.to_bytes(3, "big") + len(data).to_bytes(2, "big") + data)
    for pos in range((DRIVER + build.banks_used) * BANK, len(build.rom), BANK):
        # Write explicit RLE zeros, independent of the patcher's growth fill.
        out.extend(pos.to_bytes(3, "big") + bytes([0, 0, 0x40, 0, 0]))
    return bytes(out + b"EOF")


def _number(n: int) -> bytes:
    out = bytearray()
    while n >= 128:
        out.append(n & 127)
        n = (n >> 7) - 1
    out.append(n | 128)
    return bytes(out)


def bps_patch(red: bytes, build: Build) -> bytes:
    """BPS SourceRead for untouched runs, TargetCopy for the empty banks."""
    out = bytearray(b"BPS1" + _number(len(red)) + _number(len(build.rom)) + _number(0))
    cursor = 0
    for pos, data in _edits(red, build):
        if pos > cursor:
            out.extend(_number((pos - cursor - 1) << 2))
        out.extend(_number(((len(data) - 1) << 2) | 1) + data)
        cursor = pos + len(data)
    if cursor < len(build.rom):
        # One literal zero followed by a forward overlapping copy.
        out.extend(_number(1) + bytes(1))
        out.extend(
            _number(((len(build.rom) - cursor - 2) << 2) | 3) + _number(cursor << 1)
        )
    out.extend(struct.pack("<II", zlib.crc32(red), zlib.crc32(build.rom)))
    out.extend(struct.pack("<I", zlib.crc32(out)))
    return bytes(out)


def expand_pyboy_state(state: bytes) -> bytes:
    """Add twelve empty SRAM banks just before the DMG PyBoy state tail."""
    if len(state) < 100000 or not 9 <= state[0] <= 15 or state[4]:
        raise ValueError("expected an original DMG PyBoy save state")
    tail = 38 if state[0] == 15 else 2
    return state[:-tail] + bytes(SRAM_SIZE - 32768) + state[-tail:]
