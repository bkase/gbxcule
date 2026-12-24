"""Regressions for power on, early polling and recovery from the Options menu."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from gbxcule.rl import haunted_sm83 as hw
from gbxcule.rl.haunted_spec import (
    HUD_V2C,
    HauntedConfig,
    dummy_checkpoint,
    extract_obs,
    load_checkpoint,
    save_checkpoint,
)
from gbxcule.rl.haunted_verify import Cartridge, Probe, boot, verify, word

ROOT = Path(__file__).resolve().parents[1]
FIXTURE = ROOT / "tests/fixtures/haunted_coldboot"


def test_compact_observation_and_old_manifest(tmp_path: Path):
    regs = bytearray(128)
    vram = bytearray(8192)
    for tile, (row, col) in enumerate(HUD_V2C, 1):
        vram[0x1800 + row * 32 + col] = tile
    compact = extract_obs(vram, bytes(160), regs, compact=True)
    legacy = extract_obs(vram, bytes(160), regs)
    assert compact[90:110].tobytes() == bytes(range(1, 21))
    assert legacy[90:110].tobytes() == legacy[60:80].tobytes()
    assert compact[:90].tobytes() == legacy[:90].tobytes()
    assert compact[110:].tobytes() == legacy[110:].tobytes()
    cfg = HauntedConfig()
    save_checkpoint(tmp_path, cfg, dummy_checkpoint(cfg))
    assert (
        "compact" not in json.loads((tmp_path / "manifest.json").read_text())["config"]
    )
    assert load_checkpoint(tmp_path)[0] == cfg
    assert load_checkpoint(FIXTURE)[0] == HauntedConfig(120, 160, 3, compact=True)


@pytest.fixture(scope="module")
def cart() -> Cartridge:
    red = ROOT / "red.gb"
    if not red.exists():
        pytest.skip("install local US red.gb")
    cfg, t = load_checkpoint(FIXTURE)
    build = hw.compile_rom(
        red.read_bytes(), cfg, t, seed=2, capture_frame=20, sampling_scale=0.17
    )
    return Cartridge(cfg, t, build, ROOT / "target/haunted_coldboot_red.gb", 0.17, 2)


def test_no_interrupts_lcd_disabled_and_uninitialized_bank_mirror(cart: Cartridge):
    rom = bytearray(cart.build.rom)
    assert cart.build.symbols["boot"] == 0xD9
    # Run the genuine boot trampoline, then isolate the two game calls
    # before any game bank switch. No interrupts can wake a stuck HALT.
    rom[0x150:0x153] = bytes.fromhex("c30003")
    harness = bytes.fromhex(
        "f3 31fedf af e0ff e040 e0b8 "  # DI, stack, IE=LCDC=hLoadedROMBank=0
        "3e01 e0d6 cdaf20 f3 cd5f01 "  # DelayFrame, DI, ReadJoypad
        "fa0040 ea00c0 18fe"  # report mapped ROM bank
    )
    rom[0x300 : 0x300 + len(harness)] = harness
    rom[0] = 0x11
    rom[0x4000] = 0x77
    game = boot(bytes(rom), "ff")
    try:
        m = game.memory
        m[4, hw.MAGIC : hw.MAGIC + 3] = [0x48, 0x31, hw.BUSY]
        m[4, hw.PC : hw.PC + 2] = [0, 0]
        m[4, hw.ACTION] = 7
        assert game.tick(150, False, False)
        assert m[0xC000] == 0x77 and m[0xFFB8] == 0
        assert m[0xFFD6] == m[0xFFF8] == 0
        assert bytes(m[4, hw.MAGIC : hw.MAGIC + 8]) == b"H1" + bytes(6)
        assert m[4, hw.GAME_RAM] == 0
        assert all(m[i, 0xA000] == m[i, 0xBFFF] == 255 for i in (*range(4), 15))
    finally:
        game.stop(save=False)


@pytest.mark.parametrize("fill", ["00", "ff", "random"])
def test_options_takeover_and_blank_new_game(cart: Cartridge, fill: str):
    game = boot(cart.build.rom, fill)
    try:
        probe = Probe(game, cart)
        # Fixed physical input, even when the driver is mid-inference.
        for f in range(4800):
            if f == 740:
                game.button_press("down")
            if f == 750:
                game.button_release("down")
                game.button_press("a")
            if f == 797:
                game.button_release("a")
            assert game.tick(1, False, False)
            if probe.error:
                raise probe.error
            if game.memory[0xD35E] == 37:
                break
        assert game.memory[0xD35E] == 37
        assert len(probe.releases) == 1 and probe.releases[0] <= 24
        assert word(probe.records[-1][0], hw.SABOTAGES) == 1
        assert any(
            data[0x101:0x105] == bytes.fromhex("84939284") and data[3] == 2
            for data, _ in probe.records
        )
        n = verify(cart, iter(probe.records), minimum=100)
        assert probe.captures >= n and max(probe.full_costs) < 120000
    finally:
        game.stop(save=False)
