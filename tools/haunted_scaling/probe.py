"""Measure a standalone SM83 extraction kernel. No ROM patch or game execution."""

import ctypes as ct
import json
from collections import defaultdict

import numpy as np

from .forks import archive
from .replay import OUT, compile_host
from .screen import HUD, Screen, observe, ppu

BASE = 0xB800
RRCA = 0x0F
JP_C, JP_NC, JP_Z = 0xDA, 0xD2, 0xCA


def slow_kernel():
    """Unroll 32 Q8.8 updates. Keep h + 0x8000 as an unsigned SRAM word."""
    code = bytearray()
    put = code.extend
    for band, shift in enumerate((1, 3, 5, 7)):
        for col in range(8):
            i = 8 * band + col
            put([0x21, 138 + 2 * i, BASE >> 8])  # ld hl,state
            # DE = biased old state. Carry:BC = 17-bit (tile << 8) - DE.
            put([0x2A, 0x5F, 0xAF, 0x93, 0x4F, 0x56])  # E=low, C=-E, D=high
            put([0xFA, 12 * col, BASE >> 8, 0x9A, 0x47])
            put([0xCB, 0x18, 0xCB, 0x19])  # rr b / rr c, consuming sign
            put([0xCB, 0x28, 0xCB, 0x19] * (shift - 1))  # sra b / rr c
            put([0x79, 0x83, 0x5F, 0x78, 0x8A, 0x32, 0x57, 0x73])  # h += BC
            # Add 128 to the low byte and subtract the bias in the high byte.
            put([0x7B, 0xC6, 128, 0x7A, 0xCE, 128, 0xEA, 202 + i, BASE >> 8])
    return bytes(code)


def kernel(*, recurrent=False):
    """Assemble OBS_V2c into a scratch bank. Control bytes 134/135 persist."""
    code = bytearray()
    put = code.extend

    def address(word):
        put(word.to_bytes(2, "little"))

    def branch(condition):
        code.append(condition)
        address(0)
        return len(code) - 2

    def resolve(at):
        code[at : at + 2] = len(code).to_bytes(2, "little")

    def store(offset):
        code.append(0xEA)  # ld [a16],a
        address(BASE + offset)

    positions = [(r, c) for r in range(1, 18, 2) for c in range(0, 20, 2)]
    rows = defaultdict(list)
    for dest, (r, c) in enumerate(positions + list(HUD)):
        rows[r].append((c, dest))

    def row_address():
        # A holds row mod 32, D holds map high. Put column-zero address
        # in H:E while leaving B and C (the scroll offsets) untouched.
        put([RRCA] * 3 + [0x5F, 0xE6, 3, 0xB2, 0x67, 0x7B, 0xE6, 224, 0x5F])

    def div8(port, reg):
        put([0xF0, port, RRCA, RRCA, RRCA, 0xE6, 31, reg])

    # BG pass. B=SCX/8, C=SCY/8, D=$98 or $9c.
    div8(0x43, 0x47)
    div8(0x42, 0x4F)
    put([0xF0, 0x40, RRCA, 0xE6, 4, 0xF6, 0x98, 0x57])
    for r, columns in rows.items():
        put([0x79, 0xC6, r, 0xE6, 31])
        row_address()
        for c, dest in columns:
            put([0x78, 0xC6, c, 0xE6, 31, 0xB3, 0x6F, 0x7E])
            store(dest)
    # Overlay the Window in descending row/column order. Once a condition
    # fails, every smaller row or column fails as well.
    put([0xF0, 0x40, 0xCB, 0x6F])  # bit 5,a
    disabled = branch(JP_Z)
    put([0xCB, 0x37, 0xE6, 4, 0xF6, 0x98, 0x57])  # swap a
    div8(0x4A, 0x4F)
    put([0xF0, 0x4B, 0xD6, 7, 0x30, 1, 0xAF, RRCA, RRCA, RRCA, 0xE6, 31, 0x47])
    end = [disabled]
    for r in sorted(rows, reverse=True):
        put([0x3E, r, 0x91])  # ld a,r / sub c
        end.append(branch(JP_C))
        row_address()
        skip = []
        for c, dest in sorted(rows[r], reverse=True):
            put([0x3E, c, 0x90])  # ld a,c / sub b
            skip.append(branch(JP_C))
            put([0xB3, 0x6F, 0x7E])  # or e / ld l,a / ld a,[hl]
            store(dest)
        for at in skip:
            resolve(at)
    for at in end:
        resolve(at)

    put([0x21, 110, 0xB8, 0xAF] + [0x22] * 24 + [0x2E, 110])
    end = []
    for offset in range(0, 160, 4):
        # Unsigned (y-8)<144 and (x-8)<160. No stack or WRAM scratch.
        put([0xFA, offset, 0xFE, 0xD6, 8, 0xFE, 144])
        skip_y = branch(JP_NC)
        put([0x47, 0xFA, offset + 1, 0xFE, 0xD6, 8, 0xFE, 160])
        skip_x = branch(JP_NC)
        put([0x4F])  # ld c,a
        for reg in [0x78, 0x79]:
            put([reg, 0xC6, 8, RRCA, RRCA, RRCA, 0xE6, 31, 0x22])
        put([0xFA, offset + 2, 0xFE, 0x22, 0x7D, 0xFE, 134])
        end.append(branch(JP_Z))
        resolve(skip_x)
        resolve(skip_y)
    for at in end:
        resolve(at)

    put([0xF0, 0x40, RRCA, RRCA, RRCA, 0xE6, 15])
    store(136)
    put(
        [
            0xF0,
            0x42,
            RRCA,
            RRCA,
            RRCA,
            0xE6,
            1,
            0x47,
            0xF0,
            0x43,
            RRCA,
            RRCA,
            0xE6,
            2,
            0xB0,
        ]
    )
    store(137)
    if recurrent:
        put(slow_kernel())
    code.append(0x76)  # sentinel, excluded from timing
    return bytes(code)


def compiled(*, recurrent=False):
    fn = compile_host().h3_probe
    fn.argtypes = [ct.c_void_p] * 5 + [ct.c_int]
    fn.restype = ct.c_int
    program = kernel(recurrent=recurrent)
    assert len(program) < 16384
    rom = np.frombuffer(program.ljust(32768, b"\0"), np.uint8)
    state = np.zeros((4, 8), np.int32)
    shifts = np.array([1, 3, 5, 7])[:, None]

    def measure(screen):
        n = len(screen.maps)
        expected = observe(
            screen, np.arange(n) % 8, np.arange(n) % 2, version="compact"
        )
        if recurrent:
            expected = np.pad(expected, ((0, 0), (0, 96)))
        out = np.zeros_like(expected)
        out[:, 134:136] = expected[:, 134:136]
        ticks = np.empty(n, int)
        for i in range(n):
            if recurrent:
                out[i, 138:202].view("<u2")[:] = (state + 32768).ravel()
                tile = expected[i, :90:12].astype(np.int32) - 128
                state[:] += ((tile << 8) - state) >> shifts
                expected[i, 138:202].view("<u2")[:] = (state + 32768).ravel()
                expected[i, 202:] = ((state + 128) >> 8).ravel()
            ticks[i] = fn(
                rom.ctypes.data,
                *(x[i].ctypes.data for x in screen),
                out[i].ctypes.data,
                out.shape[1],
            )
        if (ticks < 0).any():
            raise RuntimeError("SM83 probe failed")
        if not np.array_equal(out, expected):
            i, j = np.argwhere(out != expected)[0]
            raise AssertionError((i, j, out[i, j], expected[i, j], ticks[i]))
        return ticks

    return measure


def stress():
    rng = np.random.default_rng(42)
    n = 512
    maps = rng.integers(256, size=(n, 2048), dtype=np.uint8)
    oam = rng.integers(256, size=(n, 160), dtype=np.uint8)
    regs = rng.integers(256, size=(n, 12), dtype=np.uint8)
    # Full overlay, 32 late x rejects and the last 8 visible.
    regs[0, [0, 10, 11]] = [0xE9, 0, 0]
    oam[0] = np.array([8, 0, 0, 0] * 32 + [8, 8, 0, 0] * 8, np.uint8)
    return Screen(maps, oam, regs)


def benchmark(recurrent):
    worst = compiled(recurrent=recurrent)(stress())
    measure = compiled(recurrent=recurrent)
    ram = archive("ram")
    ticks = np.concatenate(
        [measure(ppu(ram[i : i + 1024])) for i in range(0, len(ram), 1024)]
    )
    stats = dict(
        bytes=len(kernel(recurrent=recurrent)) - 1,
        frames=len(ticks),
        min=int(ticks.min()),
        median=float(np.median(ticks)),
        p99=float(np.percentile(ticks, 99)),
        max=int(ticks.max()),
        stress_max=int(worst.max()),
    )
    return stats


def main():
    stats = dict(compact=benchmark(False), compact_slow=benchmark(True))
    print(stats)
    (OUT / "cycles.json").write_text(json.dumps(stats, indent=2) + "\n")


if __name__ == "__main__":
    main()
