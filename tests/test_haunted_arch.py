"""CPU-only scaling, screen threshold networks and recovery tests."""

from __future__ import annotations

import json
import shutil
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from gbxcule.rl import haunted_sm83 as hw
from gbxcule.rl.haunted_spec import (
    MT4_DECAY_RAWS,
    MT4_SLOW_RAWS,
    HauntedConfig,
    dummy_checkpoint,
    forward,
    load_checkpoint,
    save_checkpoint,
)
from gbxcule.rl.haunted_verify import Cartridge, verify
from tools.haunted_arch import bench, terrain
from tools.haunted_arch.blood import instrument
from tools.haunted_arch.campaign import inputs, progress
from tools.haunted_arch.forest import Leaf, Split, fit, predict
from tools.haunted_arch.link import address, compile_policy, verify_policy
from tools.haunted_arch.policy import PHASE, SIZE, Policy, Rule, _battle

RED = Path("red.gb")
requires_red = pytest.mark.skipif(not RED.exists(), reason="install local US red.gb")


@pytest.mark.parametrize("rates", [MT4_DECAY_RAWS, MT4_SLOW_RAWS, (0, 1, 127, 255)])
def test_mt4_checkpoint(tmp_path: Path, rates: tuple[int, int, int, int]) -> None:
    cfg = HauntedConfig(8, 4, 2, mt4_decay_raws=rates)
    t = dummy_checkpoint(cfg, density=0)
    save_checkpoint(tmp_path, cfg, t)
    manifest = json.loads((tmp_path / "manifest.json").read_bytes())
    assert ("mt4_decay_raws" in manifest["config"]) == (rates != MT4_DECAY_RAWS)
    restored, loaded = load_checkpoint(tmp_path)
    assert restored == cfg and hash(restored) == hash(cfg)
    for v in range(128):
        _, _, new = forward(restored, loaded, bytes(138), [v, -v] * 4)
        expected = [
            sign * ((v * rate + 128) // 256) for rate in rates for sign in (1, -1)
        ]
        assert new.tolist() == expected


@pytest.mark.parametrize(
    "bad", [[1, 2, 3], [True, 0, 0, 0], [1, 2, 3, -1], [1, 2, 3, 256]]
)
def test_reject_bad_rates(bad: Any) -> None:
    with pytest.raises(ValueError, match="Q0.8"):
        HauntedConfig(mt4_decay_raws=bad)


def test_interventions_and_inherited_badges() -> None:
    assert inputs("lab", 600, True) == bench.challenge(600)
    keys = inputs("lab", 196000, True, True)
    assert keys[95000:95600] == keys[195000:195600] == bench.challenge(600)
    assert not any(inputs("cold", 100000, False, True))
    trace = bench.Trace("test")
    trace.frames = [0, 59]
    trace.scores = [bytes([134, 4, 4, mask, 0, 3, 0, 0, 41]) for mask in (7, 15)]
    assert progress(trace, "Erika")["badge_frames"] == {"Erika": 59}


@pytest.mark.parametrize("extended", [False, True])
def test_cave_oscillation(extended: bool) -> None:
    policy = Policy(
        experts={"walk": (Leaf(7),)},
        secondary=[Rule([], "walk", ())],
        east=[Rule([], "walk", ())],
        four_screen_memory=extended,
    )
    state = bytes([28]) + bytes(SIZE - 1)
    counts = []
    for tile in (1, 2, 3, 4, 1, 2, 3, 4):
        obs = bytearray(138)
        obs[89] = tile
        _, _, state = policy.forward(bytes(obs), state)
        counts.append(state[2])
    assert counts == [0] * 4 + ([1, 2, 3, 4] if extended else [0] * 4)


@pytest.mark.parametrize("mark", [0, 4])
def test_blank_pp_while_crossing_growl(mark: int) -> None:
    policy = Policy(experts={"move-0": (Leaf(4),), "move-1": (Leaf(5),)})
    _battle(policy, blank_mark=mark)
    state = bytes([33]) + bytes(SIZE - 1)
    obs = bytearray([127] * 138)
    obs[62] = obs[72] = 124
    obs[96] = 237
    if mark:
        obs[90:92] = bytes([132, 142])  # EO is shared by Meowth and Geodude.
    obs[63], obs[73], obs[100] = 130, 139, 149
    _, expert, state = policy.forward(bytes(obs), state)
    assert expert == 0 and state[5] == mark
    # The first slot now shows 28 PP. Avoid going straight back to Growl.
    obs[95], obs[96], obs[94], obs[53] = 237, 127, 248, 254
    _, expert, _ = policy.forward(bytes(obs), state)
    assert expert == 0


def test_battle_flash_does_not_replace_last_visible_crop(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    screens = np.zeros((3, 138), np.uint8)
    screens[:, 110:112] = 9
    screens[1, :88] = 255
    poses = np.zeros((3, 8192), np.uint8)
    poses[:, 0x1362] = [22, 22, 21]
    monkeypatch.setattr(terrain, "archive", lambda: (screens, [1, 1, 1], poses))
    assert list(terrain.path(0, 2, terrain.UP, reject_fades=True)) == [
        (0, terrain.LEFT),
        (2, terrain.UP),
    ]


def test_sparse_signed_path_units() -> None:
    # Expand the conjunction layer explicitly, including a negative vote.
    expert = (Split(0, 100, Leaf(4), Split(1, 50, Leaf(1, 4), Leaf(2))), Leaf(4))
    for x0 in (0, 99, 100, 255):
        for x1 in (0, 49, 50, 255):
            z = np.array([x0 < 100, x1 < 50], int)
            active = np.array([[1, 0], [-1, 1], [-1, -1]]) @ z >= [1, 1, 0]
            expected = np.zeros(8, int)
            expected[[4, 1, 2]] = active
            expected[4] += 1 - int(active[1])
            assert np.array_equal(predict(expert, bytes([x0, x1])), expected)
    rows = np.eye(4, dtype=np.uint8) * 237
    y = np.array([5, 5, 1, 4])
    trained = fit(rows, y)
    assert [predict(trained, row.tobytes()).argmax() for row in rows] == y.tolist()
    assert address(137) == hw.OBS + 137 and address(PHASE) == hw.STATE
    for invalid in (-1, 138 + SIZE):
        with pytest.raises(ValueError, match="C.1"):
            address(invalid)


@requires_red
@pytest.mark.parametrize("count,banks", [(32, 62), (64, 113), (128, 217)])
def test_packed_banks_and_takeovers(tmp_path: Path, count: int, banks: int) -> None:
    cfg = HauntedConfig(32, 64, count, compact=True, mt4_decay_raws=MT4_SLOW_RAWS)
    weights = dummy_checkpoint(cfg, density=0.6)
    build = hw.compile_rom(RED.read_bytes(), cfg, weights)
    assert build.banks_used == banks and len(build.rom) == 512 * hw.BANK
    cart = Cartridge(cfg, weights, build, tmp_path / "scale.gb")
    trace = bench.pyboy(cart, bench.challenge(600))
    assert verify(cart, iter(trace.records), minimum=15) == len(trace.frames)
    assert {4, 20, 32}.issubset(trace.physical)
    assert len(trace.frames) == len(trace.active) == len(trace.full)


@requires_red
def test_mbc5_high_bit_and_zero_rows(tmp_path: Path) -> None:
    cfg = HauntedConfig(32, 64, 128, compact=True, mt4_decay_raws=(0, 1, 128, 255))
    t = dummy_checkpoint(cfg, density=0.6)
    t["embed"].fill(64)
    t["enc"].fill(1)
    t["state_in"][::2] = 0
    t["state_out"].fill(0)
    t["router"].fill(0)
    t["router"][0, -1] = 1
    t["up"][0, -1, ::2] = 0
    t["down"][0, -1, ::2] = 0
    build = hw.compile_rom(RED.read_bytes(), cfg, t)
    assert hw.DRIVER + build.banks_used > 256
    cart = Cartridge(cfg, t, build, tmp_path / "high.gb")
    trace = bench.pyboy(cart, bytes(160))
    verify(cart, iter(trace.records), minimum=4)
    assert {data[4] for data, _ in trace.records} == {127}


@requires_red
@pytest.mark.parametrize(
    "banks,precheck", [(1, False), (2, False), (3, False), (3, True)]
)
def test_visual_memory_and_pause(tmp_path: Path, banks: int, precheck: bool) -> None:
    policy = Policy()
    policy.experts["first"] = (Leaf(1),)
    policy.experts["escape"] = (Leaf(2),)
    policy.experts["walk"] = (Split(0, 128, Leaf(5, 1), Leaf(4, 1)), Leaf(6))
    walk = Rule([], "walk", ())
    policy.rules = [Rule([(PHASE, 0)], "first", ((PHASE, 18),)), walk]
    if banks >= 2:
        policy.secondary = [walk]
    if banks == 3:
        policy.four_screen_memory = True
        policy.east_start = 28 if precheck else 27
        policy.precheck = precheck
        policy.secondary = [Rule([], "escape", ((PHASE, 28),))]
        if precheck:
            policy.secondary.insert(0, Rule([(PHASE, 27)], "walk", ()))
        policy.east = [walk]
    cart = compile_policy(policy, tmp_path / "threshold.gb")
    assert cart.build.banks_used == 2 + banks
    runs = [bench.pyboy(cart, bench.challenge(600))]
    if precheck and shutil.which("blood"):
        runner = tmp_path / "blood_cpu"
        instrument(cart.build.symbols, runner)
        runs.append(bench.native(cart, bench.challenge(600), runner=runner))
    for trace in runs:
        verify_policy(policy, trace.records)
        report = trace.report(cart)
        assert report["routes"][0] == 1 and report["routes"][2] >= 15
        assert report["routes"][1] == int(banks == 3)
        assert report["select_polls"] and report["chord_polls"]
