"""Read-only conformance checks for the banked SM83 cartridge driver."""

from __future__ import annotations

import io
import struct
import zlib
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from pyboy import PyBoy

from gbxcule.rl import haunted_sm83 as hw
from gbxcule.rl.haunted_spec import (
    ACTION_MASKS,
    HauntedConfig,
    Tensors,
    extract_obs,
    forward_logits,
    sample_action,
)


def blank_sram(fill: str) -> bytes:
    if fill in ("00", "ff"):
        return bytes([int(fill, 16)]) * hw.SRAM_SIZE
    assert fill == "random"
    seed = 1989
    ram = bytearray()
    for _ in range(hw.SRAM_SIZE):
        seed = (1664525 * seed + 1013904223) & 0xFFFFFFFF
        ram.append(seed >> 24)
    return bytes(ram)


def boot(rom: bytes, fill: str) -> PyBoy:
    # A nameless buffer prevents PyBoy from discovering an adjacent battery file.
    game = PyBoy(io.BytesIO(rom), window="null", sound_emulated=False)
    game.set_emulation_speed(0)
    ram = blank_sram(fill)
    for i in range(16):
        bank = ram[8192 * i : 8192 * (i + 1)]
        game.memory[i, 0xA000:0xC000] = list(bank)
        assert bytes(game.memory[i, 0xA000:0xBFFF]) == bank[:-1]
        assert game.memory[i, 0xBFFF] == bank[-1]
    return game


def apply_ips(red: bytes, patch: bytes) -> bytes:
    source = io.BytesIO(patch)
    assert source.read(5) == b"PATCH"
    out = bytearray(red)
    while (pos := source.read(3)) != b"EOF":
        offset = int.from_bytes(pos, "big")
        size = int.from_bytes(source.read(2), "big")
        if size:
            data = source.read(size)
        else:
            size = int.from_bytes(source.read(2), "big")
            data = source.read(1) * size
        assert offset <= len(out) and len(data) == size > 0
        if offset < len(red):
            assert all(
                a != b for a, b in zip(red[offset : offset + size], data, strict=True)
            )
        out[offset : offset + size] = data
    assert not source.read()
    return bytes(out)


def apply_bps(red: bytes, patch: bytes) -> bytes:
    source = io.BytesIO(patch)

    def number() -> int:
        result = 0
        shift = 1
        while True:
            value = source.read(1)[0]
            result += (value & 127) * shift
            if value & 128:
                return result
            shift *= 128
            result += shift

    assert source.read(4) == b"BPS1" and number() == len(red)
    size = number()
    assert number() == 0
    out = bytearray()
    copy = 0
    while len(out) < size:
        op = number()
        length = (op >> 2) + 1
        if op & 3 == 0:
            out.extend(red[len(out) : len(out) + length])
        elif op & 3 == 1:
            out.extend(source.read(length))
        else:
            assert op & 3 == 3
            delta = number()
            copy += -(delta >> 1) if delta & 1 else delta >> 1
            for _ in range(length):
                out.append(out[copy])
                copy += 1
    assert struct.unpack("<III", source.read()) == (
        zlib.crc32(red),
        zlib.crc32(out),
        zlib.crc32(patch[:-4]),
    )
    return bytes(out)


@dataclass
class Cartridge:
    cfg: HauntedConfig
    tensors: Tensors
    build: hw.Build
    path: Path
    sampling: float | None = None
    seed: int = 1989
    cadence: int = 24


def word(data: bytes, address: int) -> int:
    return struct.unpack_from("<H", data, address - hw.MAGIC)[0]


def verify(cart: Cartridge, rows: Iterator[tuple[bytes, int]], *, minimum: int) -> int:
    state = np.zeros(cart.cfg.d_model, np.int8)
    prev = last = 0
    seed = cart.seed
    sabotage = False
    experts = set()
    for data, button in rows:
        count = word(data, hw.DECISIONS)
        if data[2] == hw.HUMAN:
            sabotage = True
            assert data[12] == 0 and data[13]
        if count != last:
            assert count == last + 1
            obs = data[256:]
            assert tuple(obs[-4:-2]) == (prev, int(sabotage))
            scores, route, state = forward_logits(cart.cfg, cart.tensors, obs, state)
            assert scores.tobytes() == data[0xA0:0xB0]
            if cart.sampling:
                prev, seed = sample_action(scores, seed, cart.sampling)
                assert seed == word(data, hw.RNG)
            else:
                prev = int(np.argmax(scores))
            assert (data[3], tuple(data[4 : 4 + len(route)])) == (prev, route)
            assert data[12] == cart.cadence - 1 and button == ACTION_MASKS[prev]
            experts.add(route)
            sabotage = False
            last = count
        # During an abort even the partially written state must remain private.
        assert data[32 : 32 + cart.cfg.d_model] == state.tobytes()
    assert last >= minimum
    if minimum >= 200:
        assert len(experts) >= 3
    return last


class Probe:
    """Read-only hardware instrumentation, never an action source."""

    def __init__(self, game: PyBoy, cart: Cartridge, *, audit_memory: bool = True):
        self.g, self.cart = game, cart
        self.audit_memory = audit_memory
        self.elapsed = 0
        self.start: int | None = None
        self.costs: list[int] = []
        self.full_costs: list[int] = []
        self.gaps: list[int] = []
        self.releases: list[int] = []
        self.polls = self.outer = self.entry = 0
        self.hijacked = False
        self.records: list[tuple[bytes, int]] = []
        self.captures = 0
        self.physical = 0
        self.wram = b""
        self.vram = b""
        self.oam = b""
        self.registers = ()
        self.source = b""
        self.hook = ""
        self.count = 0
        self.held = 0
        self.slices = 0
        self.inputs: set[int] = set()
        self.error: Exception | None = None
        self.pickup: int | None = None
        self.delivery: int | None = None
        for name in ("joy", "idle", "restore", "capture", "work"):
            address = cart.build.symbols[name]
            game.hook_register(
                0 if address < 0x4000 else hw.DRIVER, address, self.observe, name
            )
        game.hook_register(hw.DRIVER, hw.LEAVE, self.observe, "leave")

    def observe(self, event: str) -> None:
        # Cython reports callback exceptions as unraisable. Rethrow from tick.
        try:
            self.check(event)
        except Exception as exc:
            self.error = exc

    def check(self, event: str) -> None:
        g = self.g
        m = g.memory
        r = g.register_file
        if event in ("joy", "idle", "restore"):
            regs = (r.B, r.C, r.D, r.E, r.HL, r.SP, m[0xFFB8])
            wram = bytes(m[0xC000:0xE000]) if self.audit_memory else b""
            if event != "restore":
                self.entry = g._cycles()
                self.hook = event
                self.wram = wram
                if self.audit_memory:
                    self.vram = bytes(m[0x8000:0xA000])
                    self.oam = bytes(m[0xFE00:0xFEA0])
                self.registers = regs
                if event == "joy":
                    self.physical = r.A | r.B
                    self.inputs.add(self.physical)
                    if self.physical:
                        self.elapsed = 0
                return
            assert self.wram == wram and self.registers == regs
            if self.audit_memory:
                assert self.vram == bytes(m[0x8000:0xA000])
                assert self.oam == bytes(m[0xFE00:0xFEA0])
            self.slices += 1
            # Include the entry JP (4), restore's bank mapping and JP NC (16 or
            # 15), and the idle path's DI/EI/JP (6). Exclude original Red.
            self.outer += (g._cycles() - self.entry) // 4 + (
                20 if self.hook == "joy" else 25
            )

            if self.hook == "joy":
                data = bytes(m[4, hw.MAGIC : hw.OBS + 138])
                button = m[0xFFF8]
                if self.physical:
                    assert (
                        button == (self.physical & ~hw.SELECT_MASK)
                        and data[2] == hw.HUMAN
                    )
                    self.held = self.polls = self.outer = 0
                    self.hijacked = True
                elif not m[0xFF40] & 128:
                    assert button == 0
                else:
                    self.polls += 1
                    count = word(data, hw.DECISIONS)
                    if count != self.count:
                        if self.hijacked:
                            self.releases.append(self.polls)
                        elif self.count:
                            self.gaps.append(self.polls)
                        self.hijacked = False
                        self.full_costs.append(self.outer)
                        self.outer = self.polls = 0
                        self.costs.append(self.elapsed)
                        assert abs(word(data, hw.TICKS) * 64 - self.elapsed) < 2500
                        self.elapsed = 0
                        self.count = count
                        self.held = 8
                    assert button == (ACTION_MASKS[data[3]] if self.held else 0)
                    self.held = max(0, self.held - 1)
                self.records.append((data, button))
        elif event == "leave" and self.start is not None:
            self.elapsed += (g._cycles() - self.start) // 4
            self.start = None
            if self.source and m[4, hw.STATUS] in (hw.BUSY, hw.READY):
                assert self.source == bytes(m[4, hw.OBS : hw.OBS + 138])
                self.captures += 1
            self.source = b""
        elif event in ("capture", "work"):
            self.start = g._cycles()
            if event == "capture":
                self.source = extract_obs(
                    m[0x8000:0xA000],
                    m[0xFE00:0xFEA0],
                    m[0xFF00:0xFF4C],
                    m[4, hw.ACTION],
                    m[4, hw.SABOTAGE],
                    compact=self.cart.cfg.compact,
                ).tobytes()
