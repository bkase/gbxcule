"""Reproducible capacity model plus a measured special case for the nav student."""

import ctypes as ct
import json
from math import ceil

import numpy as np

from .navnet import EXPERTS
from .probe import BASE
from .replay import OUT, compile_host


def project(d, ff, slots, e):
    """Projection only. V3 64x32 gbllm kernel fixture at 400 permille zeros."""
    shared = d * (32 + 2 * slots + e + 8)
    rows = d + slots + d + e + 8
    expert = 2 * d * ff
    active = shared + expert
    # Count two bytes per row for the scale, then reserve four runtime
    # banks, with 1024 B padding/trampolines in each remaining code bank.
    all_rows = rows + e * (d + ff)
    code = ceil((shared + expert * e) * 9013 / 2048) + 2 * all_rows
    banks = 4 + ceil(code / 15360)
    linear = ceil(active * 11030 / 2048)
    # Explicit engineering allowances for the parts outside the fixture.
    # Includes observed stress cost of compact + slow features, rounded up.
    estimate = linear + 6500 + 15000 + 32 * (rows + d + ff)
    return dict(
        d=d,
        ff=ff,
        slots=slots,
        experts=e,
        macs=active,
        banks=banks,
        estimated_m=estimate,
        linear_m=linear,
        mbc3=banks <= 64 and estimate < 100000,
        mbc5=banks <= 448 and estimate < 100000,
    )


def emit_expert(up, down):
    """Straight-line SM83. Binary inputs, int8 ReLU, signed 16-bit logits."""
    code = bytearray()
    put = code.extend
    for layer, weights in enumerate((up, down)):
        source = 32 * layer
        for row, w in enumerate(weights.T):
            # Input lives on a single SRAM page. All hidden preactivations
            # are in [-32,32], so only the logits need a signed high byte.
            put([0x26, BASE >> 8, 0xAF])  # ld h,$b8 / xor a
            if layer:
                code.append(0x47)  # ld b,a
            last = -2
            for col in np.flatnonzero(w):
                if col == last + 1:
                    code.append(0x2C)  # inc l
                else:
                    put([0x2E, source + col])  # ld l,offset
                last = col
                positive = w[col] > 0
                code.append(0x86 if positive else 0x96)  # add/sub [hl]
                if layer:
                    put([0x30, 1, 0x04 if positive else 0x05])  # jr nc / inc or dec b
            if not layer:
                put([0xCB, 0x7F, 0x28, 1, 0xAF])  # bit 7,a / jr z / xor a
                put([0xEA, 32 + row, BASE >> 8])
            else:
                put(
                    [0xEA, 64 + 2 * row, BASE >> 8, 0x78, 0xEA, 65 + 2 * row, BASE >> 8]
                )
    code.append(0x76)
    return bytes(code)


def measure():
    fn = compile_host().h3_probe
    fn.argtypes = [ct.c_void_p] * 5 + [ct.c_int]
    fn.restype = ct.c_int
    net = np.load(OUT / "nav.npz")
    samples = np.load(OUT / "aggregate.npy")
    dummy = bytes(2048)
    sizes = []
    timings = []
    for e in range(EXPERTS):
        up, down = net["up"][e], net["down"][e]
        program = emit_expert(up, down)
        sizes.append(len(program) - 1)
        code = program.ljust(32768, b"\0")
        data = samples[samples[:, 32] == e, :32]
        logits = (data.astype(np.int16) @ up).clip(0, 127) @ down
        out = np.zeros(138, np.uint8)
        for x, expected in zip(data, logits, strict=True):
            out[:32] = x
            t = fn(code, dummy, dummy, dummy, out.ctypes.data, out.size)
            if t < 0 or not np.array_equal(out[64:80].view("<i2"), expected):
                raise RuntimeError(f"SM83 expert {e} mismatch")
            timings.append(t)
    return dict(
        measured=len(timings),
        bytes=sum(sizes),
        expert_bytes=sizes,
        min=min(timings),
        median=float(np.median(timings)),
        max=max(timings),
    )


def main():
    configs = [
        (16, 32, 16),
        (24, 48, 24),
        (32, 64, 32),
        (40, 80, 40),
        (48, 96, 48),
        (64, 128, 64),
        (96, 192, 96),
        (128, 256, 128),
    ]
    projections = [project(*p, e) for p in configs for e in (16, 32, 64, 128)]
    result = dict(nav=measure(), projections=projections)
    (OUT / "sizing.json").write_text(json.dumps(result, indent=2) + "\n")
    print(result["nav"])
    for profile in projections:
        print(*list(profile.values()))


if __name__ == "__main__":
    main()
