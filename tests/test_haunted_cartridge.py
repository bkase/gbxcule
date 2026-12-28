"""Run a patched US Red with only NOOP and real JOYP input bursts.

The reference reads telemetry after execution. It never feeds decisions to the
emulator. Set HAUNTED_CUDA_TEST=1 to also run the locked, time-limited GPU test.
"""

from __future__ import annotations

import io
import json
import os
import struct
import subprocess
from pathlib import Path

import numpy as np
import pytest
from pyboy import PyBoy

from gbxcule.core.cartridge import CartType, parse_cartridge_header
from gbxcule.rl import haunted_sm83 as hw
from gbxcule.rl.haunted_spec import (
    ACTION_MASKS,
    HauntedConfig,
    dummy_checkpoint,
    extract_obs,
    forward,
    load_checkpoint,
    rms_norm_clip,
    save_checkpoint,
)
from gbxcule.rl.haunted_verify import Cartridge, Probe
from gbxcule.rl.haunted_verify import apply_bps as _apply_bps
from gbxcule.rl.haunted_verify import apply_ips as _apply_ips
from gbxcule.rl.haunted_verify import verify as _verify
from gbxcule.rl.haunted_verify import word as _word

ROOT = Path(__file__).resolve().parents[1]
ROM = ROOT / "red.gb"
STATE = ROOT / "states/rl_oak_parcel/start.state"
TARGET = ROOT / "target"
CLI = TARGET / "gbxcule"
BUTTONS = ("", "a", "b", "start", "up", "down", "left", "right")
requires_red = pytest.mark.skipif(not ROM.exists(), reason="install local US red.gb")


def test_composition_and_sprite_boundaries() -> None:
    regs = bytearray(128)
    regs[0x40] = 0xE1
    regs[0x42:0x44] = bytes([255, 248])
    regs[0x4A:0x4C] = bytes([8, 23])
    vram = bytearray(8192)
    vram[0x1800 + 31] = 77
    vram[0x1C00] = 42
    vram[0x1C00 + 12 * 32 + 16] = 23
    oam = bytearray(160)
    for i, (y, x) in enumerate(
        ((7, 8), (8, 7), (8, 8), (152, 16), (16, 168), (151, 167))
    ):
        oam[4 * i : 4 * i + 4] = bytes((y, x, i, 255))
    obs = extract_obs(vram, oam, regs, 6, 1)
    assert obs.shape == (138,)
    assert tuple(obs[:2]) == (77, 42)
    assert obs[99] == obs[69] == 23
    assert obs[110:134].tobytes() == bytes([1, 1, 2, 18, 20, 5]) + bytes(18)
    assert tuple(obs[-4:]) == (6, 1, 12, 3)
    regs[0x4B] = 0
    assert extract_obs(vram, oam, regs)[0] == 42
    regs[0x40] = 0x89
    assert extract_obs(vram, oam, regs)[1] == 0


def test_checkpoint_and_integer_edges(tmp_path: Path) -> None:
    cfg = HauntedConfig(d_model=12, d_ff=17, n_experts=3, n_blocks=2)
    t = dummy_checkpoint(cfg)
    save_checkpoint(tmp_path, cfg, t)
    restored, other = load_checkpoint(tmp_path)
    assert restored == cfg
    assert all(np.array_equal(v, other[k]) for k, v in t.items())
    assert (tmp_path / "enc_scale.bin").read_bytes() == struct.pack(
        "<12H", *t["enc_scale"]
    )
    (tmp_path / "embed.bin").write_bytes(bytes(2048))
    with pytest.raises(ValueError, match="SHA-256"):
        load_checkpoint(tmp_path)
    t["up"].fill(2)
    with pytest.raises(ValueError, match="ternary"):
        save_checkpoint(tmp_path, cfg, t)
    for w in t.values():
        w.fill(0)
    assert np.array_equal(rms_norm_clip([0, 0, 0, 0]), [0] * 4)
    # Half-away rounding in all four contiguous MT4 bands, ties select row 0.
    h = np.array([1, -1, 1, 2, -2, 2, 4, -4, 4, 8, -8, 8])
    a, e, new = forward(cfg, t, bytes(138), h)
    assert (a, e) == (0, (0, 0))
    assert np.array_equal(new, h)
    with pytest.raises(ValueError, match="source ROM"):
        hw.compile_rom(bytes(1024), cfg, t)


@pytest.fixture(scope="module", params=(8, 32))
def cartridge(request: pytest.FixtureRequest) -> Cartridge:
    if not ROM.exists():
        pytest.skip("install local US red.gb")
    cfg = HauntedConfig(n_experts=request.param)
    path = TARGET / ("haunted_test.gb" if request.param == 8 else "haunted_test32.gb")
    save_checkpoint(path.with_suffix(".ckpt"), cfg, dummy_checkpoint(cfg))
    cfg, t = load_checkpoint(path.with_suffix(".ckpt"))
    build = hw.compile_rom(ROM.read_bytes(), cfg, t)
    path.write_bytes(build.rom)
    return Cartridge(cfg, t, build, path)


def test_patch_and_header(cartridge: Cartridge) -> None:
    red = ROM.read_bytes()
    build = cartridge.build
    rom = build.rom
    # Re-enter at the instruction boundary after HALT. A pending VBlank
    # may already have cleared hVBlankOccurred when interrupts are enabled.
    restore = build.symbols["restore_bank"]
    assert rom[restore + 6 : restore + 8] == bytes((0xFB, 0xC3))
    resume = struct.unpack_from("<H", rom, restore + 8)[0]
    assert rom[resume - 1 : resume + 3] == bytes((0x76, 0xF0, 0xD6, 0xA7))
    spec = parse_cartridge_header(rom)
    assert (
        spec.cart_type == CartType.MBC5_RAM_BATTERY
        and spec.has_battery
        and spec.has_ram
    )
    assert spec.rom_bank_count == 512 and spec.ram_bank_count == 16
    assert spec.ram_byte_length == 131072 and rom[0x149] == 4
    assert len(rom) == spec.rom_byte_length
    check = 0
    for value in rom[0x134:0x14D]:
        check = (check - 1 - value) & 255
    assert rom[0x14D] == check
    assert (sum(rom[:0x14E]) + sum(rom[0x150:])) & 65535 == int.from_bytes(
        rom[0x14E:0x150], "big"
    )
    ips, bps = hw.ips_patch(red, build), hw.bps_patch(red, build)
    assert _apply_ips(red, ips) == _apply_bps(red, bps) == rom
    cartridge.path.with_suffix(".ips").write_bytes(ips)
    cartridge.path.with_suffix(".bps").write_bytes(bps)


def _inputs(frames: int = 6000) -> bytes:
    # Repeated menu, cancel, movement, interact. Include mid-inference takeover.
    actions = bytearray(frames)
    for start in range(0, frames, 400):
        for offset, action, n in ((99, 3, 7), (199, 2, 7), (299, 4, 13), (349, 1, 4)):
            index = start + offset
            if index + n <= frames:
                actions[index : index + n] = bytes([action]) * n
    return bytes(actions)


def _trace(
    cart: Cartridge,
    inputs: bytes,
    tmp_path: Path,
    *,
    backend: str = "cpu",
    timing: str = "pyboy",
    score_parcel: bool = False,
) -> list[dict]:
    if not CLI.exists():
        pytest.skip(
            "build target/gbxcule per blood/README.md for CPU and CUDA conformance"
        )
    path = tmp_path / "inputs.bin"
    path.write_bytes(inputs)
    cmd = [
        str(CLI),
        "verify-trace",
        "--rom",
        str(cart.path),
        "--state",
        str(STATE),
        "--cart-region",
        "8000:818a",
        "--mem-region",
        "c000:c001",
        "--frames-per-step",
        "1",
        "--steps",
        str(len(inputs)),
        "--inputs",
        str(path),
        "--backend",
        backend,
        "--timing",
        timing,
    ]
    if score_parcel:
        cmd.extend(["--wram-region", "d31d:d74f"])
    if backend == "cuda":
        cmd = [
            "flock",
            "--no-fork",
            "/tmp/t3-gb10-gpu.lock",
            "timeout",
            "--signal=KILL",
            "2.8s",
            *cmd,
        ]
    result = json.loads(subprocess.check_output(cmd))
    rows = [row for (row,) in result["steps"]]
    assert len(rows) == len(inputs) and not any(r["trap"] for r in rows)
    return rows


@pytest.mark.parametrize("timing", ("pyboy", "sm83"))
def test_blood_cpu(cartridge: Cartridge, tmp_path: Path, timing: str) -> None:
    inputs = _inputs()
    rows = _trace(cartridge, inputs, tmp_path, timing=timing)
    records = [(bytes.fromhex(r["cart_hex"]), r["joy_input"]) for r in rows]
    for action, (data, button) in zip(inputs, records, strict=True):
        if action:
            assert data[2] == hw.HUMAN and button == ACTION_MASKS[action]
    n = _verify(cartridge, iter(records), minimum=200)
    assert _word(records[-1][0], hw.SABOTAGES) == 60
    print("Blood", timing, cartridge.cfg.n_experts, "experts", n, "exact decisions")


@pytest.mark.skipif(
    os.getenv("HAUNTED_CUDA_TEST") != "1", reason="opt in on a shared GB10"
)
def test_blood_cuda(cartridge: Cartridge, tmp_path: Path) -> None:
    inputs = bytes(19) + bytes([4]) * 4 + bytes(30)
    gpu = _trace(cartridge, inputs, tmp_path, backend="cuda", timing="warp")
    assert gpu == _trace(cartridge, inputs, tmp_path, timing="warp")
    _verify(
        cartridge,
        ((bytes.fromhex(r["cart_hex"]), r["joy_input"]) for r in gpu),
        minimum=2,
    )


def _run(cart: Cartridge, inputs: bytes, *, parcel: bool = False) -> Probe:
    g = PyBoy(str(cart.path), window="null", sound_emulated=False)
    try:
        g.set_emulation_speed(0)
        g.load_state(io.BytesIO(hw.expand_pyboy_state(STATE.read_bytes())))
        probe = Probe(g, cart)
        old = 0
        for frame, action in enumerate(inputs):
            if action != old:
                if old:
                    g.button_release(BUTTONS[old])
                if action:
                    g.button_press(BUTTONS[action])
                old = action
            assert g.tick(render=False)
            if probe.error is not None:
                raise probe.error
            if parcel:
                # External scoring only. Never feed game state into the ROM.
                flags = g.memory[0xD74E]
                occupied = 2 * min(20, g.memory[0xD31D])
                bag = 0x46 in g.memory[0xD31E:0xD346][:occupied:2]
                if probe.pickup is None:
                    if flags & 2 and bag:
                        probe.pickup = frame
                elif flags & 3 == 3 and not bag:
                    probe.delivery = frame
                    break
        return probe
    finally:
        g.stop(save=False)


def test_pyboy(cartridge: Cartridge) -> None:
    probe = _run(cartridge, _inputs())
    n = _verify(cartridge, iter(probe.records), minimum=200)
    assert probe.captures >= n and probe.slices > 5900
    assert _word(probe.records[-1][0], hw.SABOTAGES) == 60
    assert {0, 1, 2, 8, 64} <= probe.inputs
    assert set(probe.gaps) == {24}
    assert len(probe.releases) == 60 and max(probe.releases) <= 24
    assert max(probe.full_costs) < 120000
    print(
        "Full driver M-cycles min/mean/max",
        min(probe.full_costs),
        np.mean(probe.full_costs),
        max(probe.full_costs),
        "release latency",
        min(probe.releases),
        max(probe.releases),
    )

    print(
        "PyBoy",
        cartridge.cfg.n_experts,
        "experts",
        cartridge.build.banks_used,
        "banks",
        n,
        "decisions",
        probe.slices,
        "WRAM comparisons",
        min(probe.costs),
        np.mean(probe.costs),
        max(probe.costs),
        "M-cycles min/mean/max",
    )


@requires_red
def test_sampling_two_blocks_and_saturation(tmp_path: Path) -> None:
    cfg = HauntedConfig(28, 40, 4, 2)
    t = dummy_checkpoint(cfg, seed=89, density=0.46)
    t["embed"][::2, ::2] = -128
    for name, w in t.items():
        if name.endswith("_scale"):
            w[..., ::7] = 65535
            w[..., 1::7] = 0
            w[..., 2::7] = 256
            w[..., 3::7] = 1
    b = hw.compile_rom(ROM.read_bytes(), cfg, t, 16, sampling_scale=0.02, seed=65535)
    cart = Cartridge(cfg, t, b, tmp_path / "sample.gb", 0.02, 65535, 16)
    cart.path.write_bytes(b.rom)
    probe = _run(cart, _inputs(500))
    _verify(cart, iter(probe.records), minimum=22)


@requires_red
def test_ninth_bank_bit_and_maximum_fan_in(tmp_path: Path) -> None:
    cfg = HauntedConfig(64, 256, 32)
    t = dummy_checkpoint(cfg, density=1)
    # Force the last expert and the full signed dot range.
    for name, w in t.items():
        w.fill(65535 if name.endswith("_scale") else 1)
    t["embed"].fill(-128)
    t["router"][0, -1].fill(-1)
    t["head"][7].fill(-1)
    build = hw.compile_rom(ROM.read_bytes(), cfg, t)
    assert build.banks_used > 205
    cart = Cartridge(cfg, t, build, tmp_path / "high.gb")
    cart.path.write_bytes(build.rom)
    probe = _run(cart, bytes(130))
    _verify(cart, iter(probe.records), minimum=1)
    assert probe.records[-1][0][4] == 31


@requires_red
def test_all_physical_buttons_and_combination(tmp_path: Path) -> None:
    cfg = HauntedConfig()
    build = hw.compile_rom(ROM.read_bytes(), cfg, dummy_checkpoint(cfg))
    path = tmp_path / "buttons.gb"
    path.write_bytes(build.rom)
    g = PyBoy(str(path), window="null", sound_emulated=False)
    try:
        g.set_emulation_speed(0)
        # Real boot must invalidate a far PC from a previous battery save.
        g.memory[4, hw.MAGIC : hw.MAGIC + 3] = [0x48, 0x31, hw.BUSY]
        g.memory[4, hw.PC : hw.PC + 2] = [0, 0]
        for _ in range(220):
            assert g.tick(render=False)
        assert g.memory[4, hw.DECISIONS] >= 2
        g.load_state(io.BytesIO(hw.expand_pyboy_state(STATE.read_bytes())))
        for key, mask in zip(
            ("a", "b", "select", "start", "right", "left", "up", "down"),
            (1, 2, 4, 8, 16, 32, 64, 128),
            strict=True,
        ):
            g.button_press(key)
            assert g.tick(render=False)
            assert g.memory[0xFFF8] == (mask & ~hw.SELECT_MASK)
            assert g.memory[4, hw.STATUS] == hw.HUMAN
            g.button_release(key)
        # Holding SELECT pauses the haunting across idle and driven frames.
        g.button_press("select")
        for _ in range(48):
            assert g.tick(render=False)
            assert g.memory[0xFFF8] == 0
            assert g.memory[4, hw.STATUS] == hw.HUMAN
        g.button_press("right")
        assert g.tick(render=False)
        assert g.memory[0xFFF8] == 16
        assert g.memory[4, hw.STATUS] == hw.HUMAN
        assert g.memory[4, hw.DECISIONS] == 0
        g.button_release("right")
        g.button_release("select")
        g.button_press("left")
        g.button_press("b")
        assert g.tick(render=False)
        assert g.memory[0xFFF8] == 34
        assert g.memory[4, hw.SABOTAGES] == 1
        g.button_release("left")
        g.button_release("b")
        for _ in range(24):
            assert g.tick(render=False)
            if g.memory[4, hw.DECISIONS]:
                break
        assert g.memory[4, hw.DECISIONS] == 1
        assert g.memory[4, hw.OBS + 135] == 1
    finally:
        g.stop(save=False)


@requires_red
def test_trained_parcel_under_takeovers(tmp_path: Path) -> None:
    """Optional demonstration with H2's sparse s2/hard-0050 checkpoint."""
    directory = os.getenv("HAUNTED_PARCEL_CKPT")
    if not directory:
        pytest.skip("set HAUNTED_PARCEL_CKPT to the sparse Parcel checkpoint")
    cfg, t = load_checkpoint(directory)
    b = hw.compile_rom(ROM.read_bytes(), cfg, t, capture_frame=16, sampling_scale=0.032)
    cart = Cartridge(cfg, t, b, tmp_path / "parcel.gb", 0.032)
    cart.path.write_bytes(b.rom)
    actions = bytearray(28000)
    for when, action, length in (
        (400, 6, 19),
        (980, 3, 5),
        (1040, 2, 5),
        (1740, 5, 24),
        (2875, 1, 5),
        (3940, 7, 21),
        (6250, 3, 5),
        (6312, 2, 5),
        (9100, 5, 16),
    ):
        actions[when : when + length] = bytes([action]) * length
    probe = _run(cart, bytes(actions), parcel=True)
    n = _verify(cart, iter(probe.records), minimum=200)
    print(
        "Parcel pickup/delivery frames",
        probe.pickup,
        probe.delivery,
        "decisions",
        n,
        "banks",
        b.banks_used,
        "active cycles",
        min(probe.costs),
        np.mean(probe.costs),
        max(probe.costs),
        "full cycles",
        min(probe.full_costs),
        np.mean(probe.full_costs),
        max(probe.full_costs),
    )
    assert probe.pickup is not None and probe.delivery is not None
    assert _word(probe.records[-1][0], hw.SABOTAGES) == 9
    assert max(probe.full_costs) < 120000
    if CLI.exists():
        # Independent LCD and interrupt schedulers can change which poll
        # captures a moving sprite, so check each emulator's own trajectory.
        rows = _trace(cart, bytes(actions), tmp_path, score_parcel=True)
        records = []
        pickup = delivery = None
        for frame, row in enumerate(rows):
            records.append((bytes.fromhex(row["cart_hex"]), row["joy_input"]))
            wram = bytes.fromhex(row["wram_hex"])
            flags = wram[-1]
            bag = 0x46 in wram[1 : 1 + 2 * min(20, wram[0]) : 2]
            if pickup is None:
                if flags & 2 and bag:
                    pickup = frame
            elif flags & 3 == 3 and not bag:
                delivery = frame
                break
        assert pickup is not None and delivery is not None
        assert _word(records[-1][0], hw.SABOTAGES) == 9
        n = _verify(cart, iter(records), minimum=200)
        print("Blood Parcel pickup/delivery frames", pickup, delivery, "decisions", n)


@requires_red
@pytest.mark.parametrize("compact", [False, True])
def test_sm83_window_seams(tmp_path: Path, compact: bool) -> None:
    """Isolate the capture routine with maps and scrolls uncommon in Red."""
    cfg = HauntedConfig(4, 1, 1, compact=compact)
    build = hw.compile_rom(ROM.read_bytes(), cfg, dummy_checkpoint(cfg))
    rom = bytearray(build.rom)
    # Enter with the private stack and banks installed. Loop after the
    # snapshot so no game code can change the test's randomized PPU state.
    entry = bytes.fromhex("f3 3e0a ea0000 3e04 ea0040 31febf 3e40 ea0020 c3")
    entry += struct.pack("<H", build.symbols["capture"])
    rom[0x150 : 0x150 + len(entry)] = entry
    done = hw.DRIVER * hw.BANK + 0x2000
    rom[done : done + 2] = bytes.fromhex("18 fe")
    path = tmp_path / "window.gb"
    path.write_bytes(rom)
    g = PyBoy(str(path), window="null", sound_emulated=False)
    try:
        g.set_emulation_speed(0)
        state = bytearray(hw.expand_pyboy_state(STATE.read_bytes()))
        assert state[0] == 15
        state[15:19] = bytes.fromhex("50 01 00 00")  # PC, IME, halted
        rng = np.random.default_rng(24)
        lcd = 31 + 8192 + 160
        for wx in (0, 7, 15, 30, 145, 200):
            for lcdc in (0xE1, 0xA9, 0x89):
                state[31:lcd] = rng.bytes(8192 + 160)
                state[lcd] = lcdc
                state[lcd + 7 : lcd + 11] = bytes((251, 249, 11, wx))
                g.load_state(io.BytesIO(state))
                m = g.memory
                obs = extract_obs(
                    m[0x8000:0xA000],
                    m[0xFE00:0xFEA0],
                    m[0xFF00:0xFF4C],
                    compact=compact,
                )
                assert g.tick(render=False)
                assert m[4, hw.STATUS] == hw.BUSY
                assert bytes(m[4, hw.OBS : hw.OBS + 138]) == obs.tobytes()
    finally:
        g.stop(save=False)


def test_expanded_pyboy_state_layout(tmp_path: Path) -> None:
    from gbxcule.core.state_io import load_pyboy_state

    data = STATE.read_bytes()
    expanded = hw.expand_pyboy_state(data)
    assert len(expanded) == len(data) + 98304
    path = tmp_path / "expanded.state"
    path.write_bytes(expanded)
    state = load_pyboy_state(path, expected_cart_ram_size=131072)
    assert state.cart_ram == data[-38 - 32768 : -38] + bytes(98304)
    assert (
        state.rombank,
        state.rambank,
        state.rambank_enabled,
        state.memorymodel,
    ) == tuple(data[-38 - 32768 - 4 : -38 - 32768])
