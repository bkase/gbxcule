"""Workstream 4 verification tests: timers + interrupts vs PyBoy."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from bench.harness import diff_states, normalize_cpu_state
from gbxcule.backends.pyboy_single import PyBoySingleBackend
from gbxcule.backends.warp_vec import WarpVecCpuBackend
from gbxcule.kernels.cpu_step import CYCLES_PER_FRAME

from .conftest import require_rom

ROM_DIR = Path(__file__).parent.parent / "bench" / "roms" / "out"


def _verify_no_mismatch(
    rom_path: Path,
    *,
    steps: int = 8,
    mem_regions: tuple[tuple[int, int], ...] = (),
    check_cpu: bool = True,
) -> None:
    ref = PyBoySingleBackend(
        str(rom_path),
        frames_per_step=1,
        release_after_frames=0,
        obs_dim=32,
    )
    dut = WarpVecCpuBackend(
        str(rom_path),
        frames_per_step=1,
        release_after_frames=0,
        obs_dim=32,
    )
    try:
        ref.reset()
        dut.reset()
        actions = np.zeros((1,), dtype=np.int32)
        for step_idx in range(steps):
            ref.step(actions)
            dut.step(actions)
            if check_cpu:
                ref_state = normalize_cpu_state(ref.get_cpu_state(0))
                dut_state = normalize_cpu_state(dut.get_cpu_state(0))
                diff = diff_states(ref_state, dut_state)
                assert diff is None, f"Mismatch at step {step_idx}: {diff}"
            for lo, hi in mem_regions:
                ref_bytes = ref.read_memory(0, lo, hi)
                dut_bytes = dut.read_memory(0, lo, hi)
                assert ref_bytes == dut_bytes, (
                    f"Memory mismatch at step {step_idx} ({lo:04X}:{hi:04X})"
                )
    finally:
        ref.close()
        dut.close()


def test_verify_timer_div_basic() -> None:
    require_rom(ROM_DIR / "TIMER_DIV_BASIC.gb")
    ref = PyBoySingleBackend(
        str(ROM_DIR / "TIMER_DIV_BASIC.gb"),
        frames_per_step=1,
        release_after_frames=0,
        obs_dim=32,
    )
    dut = WarpVecCpuBackend(
        str(ROM_DIR / "TIMER_DIV_BASIC.gb"),
        frames_per_step=1,
        release_after_frames=0,
        obs_dim=32,
    )
    try:
        ref.reset()
        dut.reset()
        actions = np.zeros((1,), dtype=np.int32)
        for step_idx in range(1):
            ref.step(actions)
            dut.step(actions)
            ref_state = normalize_cpu_state(ref.get_cpu_state(0))
            dut_state = normalize_cpu_state(dut.get_cpu_state(0))
            diff = diff_states(ref_state, dut_state)
            assert diff is None, f"Mismatch at step {step_idx}: {diff}"
            ref_bytes = ref.read_memory(0, 0xFF04, 0xFF06)
            dut_bytes = dut.read_memory(0, 0xFF04, 0xFF06)
            assert ref_bytes == dut_bytes, (
                f"DIV/TIMA mismatch at step {step_idx}: "
                f"{ref_bytes[0]:02X}/{ref_bytes[1]:02X} != "
                f"{dut_bytes[0]:02X}/{dut_bytes[1]:02X}"
            )
    finally:
        ref.close()
        dut.close()


@pytest.mark.parametrize(
    ("code", "sp", "irq", "write_at"),
    [
        pytest.param(b"\xe0\x07", 0xFFFE, False, 8, id="ldh"),
        pytest.param(b"\x08\x07\xff", 0x0505, False, 12, id="ld-sp-first"),
        pytest.param(b"\x08\x06\xff", 0x0505, False, 16, id="ld-sp-second"),
        pytest.param(b"\xc5", 0xFF08, False, 8, id="push-first"),
        pytest.param(b"\xc5", 0xFF09, False, 12, id="push-second"),
        pytest.param(b"\xcd\x00\xc0", 0xFF08, False, 16, id="call"),
        pytest.param(b"\xc7", 0xFF08, False, 8, id="rst"),
        # A NOP precedes normal entry. HALT's wake tick counts as its first wait.
        pytest.param(b"\x00", 0xFF08, True, 12, id="irq-first"),
        pytest.param(b"\x00", 0xFF09, True, 16, id="irq-second"),
        pytest.param(b"", 0xFF08, True, 8, id="halt-irq-first"),
        pytest.param(b"", 0xFF09, True, 12, id="halt-irq-second"),
    ],
)
def test_tac_write_cycle(code: bytes, sp: int, irq: bool, write_at: int) -> None:
    rom = ROM_DIR / "ALU_LOOP.gb"
    require_rom(rom)
    dut = WarpVecCpuBackend(str(rom), num_envs=2, frames_per_step=1, obs_dim=32)
    try:
        dut.reset()
        assert dut._pc is not None and dut._sp is not None
        assert dut._a is not None and dut._b is not None and dut._c is not None
        assert dut._ime is not None and dut._halted is not None
        assert dut._cycle_in_frame is not None and dut._div_counter is not None
        # Both bytes of the return address select TAC=5 (DIV bit 3).
        pc = 0xC505 - len(code)
        dut._pc.numpy()[:] = pc
        dut._sp.numpy()[:] = sp
        dut._a.numpy()[:] = dut._b.numpy()[:] = dut._c.numpy()[:] = 5
        dut._ime.numpy()[:] = int(irq)
        dut._halted.numpy()[:] = int(not code)
        # Stop after this instruction, including any interrupt entry.
        dut._cycle_in_frame.numpy()[:] = CYCLES_PER_FRAME - 1
        for env in range(2):
            dut.write_memory(env, pc, code)
            dut.write_memory(env, 0xFF05, b"\x00\x00\x00")
            dut.write_memory(env, 0xFF0F, bytes([irq]))
            dut.write_memory(env, 0xFFFF, bytes([irq]))
            # An edge at the write boundary still sees the disabled timer;
            # one machine cycle later it must increment TIMA.
            dut._div_counter.numpy()[env] = (-write_at - 4 * env) % 16

        dut.step(np.zeros(2, dtype=np.int32))
        for env in range(2):
            assert dut.read_memory(env, 0xFF07, 0xFF08) == b"\x05"
            assert dut.read_memory(env, 0xFF05, 0xFF06) == bytes([env])
    finally:
        dut.close()


def test_verify_timer_irq_halt() -> None:
    require_rom(ROM_DIR / "TIMER_IRQ_HALT.gb")
    _verify_no_mismatch(
        ROM_DIR / "TIMER_IRQ_HALT.gb",
        steps=8,
        mem_regions=((0xC000, 0xC020), (0xFF04, 0xFF10)),
    )


def test_verify_ei_delay() -> None:
    require_rom(ROM_DIR / "EI_DELAY.gb")
    _verify_no_mismatch(
        ROM_DIR / "EI_DELAY.gb",
        steps=8,
        mem_regions=((0xC000, 0xC020),),
    )
