"""Isolated alternatives using H3's CPU-only Blood instruction harness.

The input is a bipolar address or an already computed gate pulse. These costs
exclude observation, gate projection, scheduling and the policy readout.
"""

from __future__ import annotations

import ctypes as ct

import numpy as np

from gbxcule.rl.haunted_sm83 import _Asm, _ld, _st, _word
from tools.haunted_scaling.replay import compile_host

BASE = 0xB800


def execute(program: bytes, inputs: np.ndarray, expected: np.ndarray) -> dict:
    """Each row is an independent invocation. HALT sentinel excluded."""
    fn = compile_host().h3_probe
    fn.argtypes = [ct.c_void_p] * 5 + [ct.c_int]
    fn.restype = ct.c_int
    assert len(program) < 0x4000 and inputs.shape[1] <= 2048
    rom = np.frombuffer((program + b"\x76").ljust(32768, b"\0"), np.uint8)
    blank = np.zeros(2048, np.uint8).ctypes.data_as(ct.c_void_p)
    out = np.ascontiguousarray(inputs.copy(), np.int8)
    costs = []
    for x in out:
        duration = fn(rom.ctypes.data, blank, blank, blank, x.ctypes.data, x.size)
        if duration < 0:
            raise RuntimeError(f"kernel timeout/trap {duration}")
        costs.append(duration)
    np.testing.assert_array_equal(out[:, : expected.shape[1]], expected)
    return dict(
        bytes=len(program),
        min_m=min(costs),
        max_m=max(costs),
        total_m=sum(costs),
        n=len(costs),
        mismatches=0,
    )


def hebb(patterns: np.ndarray) -> np.ndarray:
    """One projected step on negative pairwise correlation, no self-links."""
    x = patterns.astype(np.int16)
    w = np.sign(x.T @ x).astype(np.int8)
    np.fill_diagonal(w, 0)
    return w


def relax(query: np.ndarray, weights: np.ndarray, sweeps: int = 1) -> np.ndarray:
    x = query.copy()
    for _ in range(sweeps):
        for i, w in enumerate(weights):
            field = x @ w
            x[:, i] = np.where(field, np.sign(field), x[:, i])
    return x


def attractor(weights: np.ndarray) -> bytes:
    """Gauss-Seidel sweep. Ties retain the old state."""
    a = _Asm()
    a.emit(0x26, BASE >> 8)
    for i, row in enumerate(weights):
        a.emit(0xAF)
        for j in np.flatnonzero(row):
            a.emit(0x2E, int(j), 0x86 if row[j] > 0 else 0x96)
        a.jump(str(i), 0x28)
        a.emit(0x87, 0x9F, 0xF6, 1, _st(BASE + i))
        a.label(str(i))
    return a.finish()


def mt4(gates: np.ndarray, rates: np.ndarray) -> np.ndarray:
    """Q0.8 MT4 with the same learned signed pulses as the hard latch.

    A pulse adds +/-254 before saturation. With no pulse use the exact
    ties-away decay of haunted_spec, including nonzero fixed points.
    """
    state = np.zeros(len(rates), np.int32)
    result = np.empty_like(gates, np.int8)
    for i, gate in enumerate(gates):
        decay = np.sign(state) * ((np.abs(state) * rates + 128) >> 8)
        state = (decay + 254 * gate.astype(np.int32)).clip(-127, 127)
        result[i] = state
    return result


def update(n: int, rates: np.ndarray | None) -> bytes:
    """Return one unrolled hard or leaky state update. Input [state, pulses]."""
    a = _Asm()
    for i in range(n):
        a.emit(_ld(BASE + n + i), 0xA7)
        a.jump(f"quiet{i}", 0x28)
        if rates is not None:
            a.emit(0x87, 0x9F, 0xEE, 0x7F, 0xFE, 0x80, 0x20, 1, 0x3C)
        a.emit(_st(BASE + i))
        if rates is not None:
            a.jump(f"next{i}", 0x18)
        a.label(f"quiet{i}")
        if rates is not None:
            a.emit(_ld(BASE + i), 0x6F, 0x26, 0x10 + i // (n // 4), 0x7E, _st(BASE + i))
        a.label(f"next{i}")
    if rates is not None:
        assert len(a.data) < 4096
        # Jump around the lookup pages to the HALT sentinel.
        a.emit(0xC3, _word(0x1400), bytes(4096 - a.here - 3))
        q = np.arange(256, dtype=np.uint8).view(np.int8).astype(np.int32)
        for rate in rates[:: n // 4]:
            a.emit(
                (np.sign(q) * ((np.abs(q) * rate + 128) >> 8)).astype(np.int8).tobytes()
            )
    return a.finish()
