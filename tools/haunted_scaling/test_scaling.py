"""CPU contract tests. No Red ROM, route archive or initialized GPU needed."""

import ctypes as ct
import shutil

import numpy as np
import pytest
import torch

from .audit import bands, history, score
from .battle import Examples, Memory, Tactics
from .experiment import awarded, hijack
from .field import ParcelLatch
from .navigation import Latch
from .navnet import Experts, classify, hard
from .probe import compiled, stress
from .replay import compile_host
from .screen import HUD, compose, observe, ppu
from .sizing import emit_expert, project


def test_window_clip_wrap_and_oam():
    ram = np.zeros((2, 16896), dtype=np.uint8)
    screen = ppu(ram)
    screen.maps[0, 1024 + 31 * 32 + 31] = 31
    screen.maps[0, 1024] = 42
    screen.maps[1, 0] = 8
    screen.maps[1, 32 + 1] = 9
    screen.registers[0, [0, 2, 3]] = [8, 255, 255]
    screen.registers[1, [0, 10, 11]] = [32, 7, 0]
    screen.oam[0, :12] = [7, 8, 11, 0, 8, 168, 13, 0, 151, 167, 14, 240]
    screen.oam[1, :40] = np.tile([8, 8, 32, 1], 10)
    tiles, visible, _ = compose(screen)
    assert tiles[:, 0, 0].tolist() == [31, 8]
    assert tiles[:, 1, 1].tolist() == [42, 9]
    assert visible[0, 0].tolist() == [151, 167, 14, 240]
    assert visible[0, 1:].sum() == 0 and (visible[1, :, 2] == 32).all()
    v1 = observe(screen, [6, 7], 1, version="v1")
    assert v1[0, 110:113].tolist() == [18, 20, 14]
    assert v1[0, -4:].tolist() == [6, 1, 1, 3]
    assert np.array_equal(v1[:, 60:80], v1[:, 90:110])
    grid = {(r, c) for r in range(1, 18, 2) for c in range(0, 20, 2)}
    assert len(set(HUD) - grid) == 20


def test_c1_boundary_invariant_to_wram_and_cpu():
    rng = np.random.default_rng(72)
    ram = rng.integers(256, size=(5, 16896), dtype=np.uint8)
    altered = ram.copy()
    altered[:, 8192:16384] ^= 255
    altered[:, 16716:] ^= 255
    for name, width in (("compact", 138), ("v1", 138), ("v2", 146)):
        x = observe(ppu(ram), 0, 0, version=name)
        assert x.shape == (5, width)
        np.testing.assert_array_equal(x, observe(ppu(altered), 0, 0, version=name))


def test_alias_metrics_allow_multiple_equivalent_buttons():
    keys = np.array([[3], [3], [4], [4]], np.uint8)
    actions = np.array([0, 1, 3, 4])
    matches = np.eye(8, dtype=bool)[actions]
    matches[:2, 2] = True
    result = score(keys, actions, matches)
    assert result["action_errors"] == 2
    assert result["screen_errors"] == 1
    assert result["conflicting"] == 2 and result["disjoint"] == 1


def test_recurrent_keys_are_causal():
    x = np.zeros((35, 90), np.uint8)
    a = bands(x, (1, 3, 5, 7))
    x[10:] = 255
    np.testing.assert_array_equal(a[:10], bands(x, (1, 3, 5, 7))[:10])
    assert a[0, ::8].tolist() == [-64, -16, -4, -1]
    assert history(np.array([7, 1, 2]), 2).tolist() == [[8, 0], [2, 8], [3, 2]]


def test_navigation_wrap_and_hijack():
    latch = Latch(np.array([[240, 128]], np.uint8), np.array([[0, 128]], np.uint8))
    assert latch.goal.tolist() == [[48, 128]]
    screen = ppu(np.zeros((1, 16896), np.uint8))
    screen.registers[:, 2] = 144
    f, r, t = latch.encode(screen, np.array([5]), np.bool_(True))
    assert f.shape == (1, 32) and f.max() == 1 and f.min() == 0
    assert r.item() == 13 and t.item() == 4
    screen.registers[:, 0] = 32
    _, r, t = latch.encode(screen, np.array([4]), np.bool_(False))
    assert r.item() == 15 and t.item() == 2
    assert latch.goal.tolist() == [[48, 128]]


def test_tactical_router_uses_visible_cursor_pp_and_corrections():
    x = np.zeros((1, 138), np.uint8)
    x[:, [62, 72]] = 124
    x[:, [63, 99, 73, 100]] = [145, 134, 130, 149]
    x[:, 95] = 237
    x[:, 53] = 249
    model = Tactics(x, np.ones(1, np.uint8))
    mem = Memory(1)
    ex = model.encode(x, mem)
    assert model.act(ex).item() == 1
    x[:, [94, 53]] = [127, 246]
    ex = model.encode(x, mem)
    assert ex.teacher.item() == 5 and ex.route.item() == 14
    model.update(Examples(*ex))
    assert model.act(ex).item() == 5
    assert set(np.unique(model.weights)) <= {-1, 0, 1}


def test_scoring_and_sabotage_labels():
    w = np.zeros((3, 8192), np.uint8)
    w[0, 0x1356] = 2
    w[1, 0x1747 + 2305 // 8] = 1 << (2305 % 8)
    w[2, 0x15A2] = 1
    assert awarded(w, np.array([1, 12, 13])).all()
    assert not awarded(w, np.array([0, 10, 8])).any()
    actions = hijack(np.random.default_rng(1), 16, 12)
    assert actions.shape == (12, 16)
    assert (actions[:, 2::4] >= 4).all()
    assert (actions[:, 1::4] <= 3).all()


def test_hard_integer_routes_match_ste():
    torch.manual_seed(35)
    model = Experts()
    x = torch.randint(0, 2, (80, 32)).float()
    route = torch.arange(80) % 16
    y = model(x, route)
    up, down = [hard(w.detach()).to(torch.int8).numpy() for w in model.parameters()]
    pred = classify(x.numpy(), route.numpy(), up, down)
    np.testing.assert_array_equal(pred, y.argmax(1).numpy())
    y.sum().backward()
    assert model.up.grad is not None


def test_landmark_is_contextual_and_survives_takeover():
    obs = np.zeros((4321, 146), np.uint8)
    obs[138, 0] = 1
    obs[430:453, 0] = 2
    obs[2441:2461, 0] = 3
    obs[2419, 0] = 4
    obs[4319, 0] = 5
    latch = ParcelLatch(obs, np.zeros(len(obs), np.uint8), 1, pewter=True)
    screen = ppu(np.zeros((1, 16896), np.uint8))
    row = np.zeros((1, 138), np.uint8)
    row[0, [110, 112]] = [9, 4]
    choices = np.zeros(1, np.uint8)
    for label, expected in [(3, 0), (1, 1), (2, 2), (4, 2), (3, 3)]:
        row[0, 0] = label
        latch.apply(screen, row, choices, np.zeros(1))
        assert latch.phase[0] == expected
        if label == 4:
            assert choices.item() == 1
    for _ in range(75):
        row[0, 0] = 1
        latch.apply(screen, row, choices, np.zeros(1))
    assert latch.phase[0] == 3


def test_capacity_separates_active_cost_and_rom():
    a = project(32, 64, 32, 16)
    b = project(32, 64, 32, 128)
    assert a["mbc3"] and b["mbc5"] and not b["mbc3"]
    assert b["macs"] - a["macs"] == 32 * (128 - 16)
    assert project(64, 128, 64, 16)["linear_m"] > 100000


@pytest.mark.skipif(not shutil.which("g++"), reason="Requires the CPU C++ compiler")
def test_sm83_c1_and_signed_ternary_logits():
    cycles = compiled()(stress())
    assert 0 < cycles.min() <= cycles.max() < 8000
    slow = compiled(recurrent=True)(stress())
    assert slow.max() < 8000
    assert np.all(slow - cycles == 1696)
    up = np.ones((32, 32), np.int8)
    up[:, -1] = -1
    down = np.ones((32, 8), np.int8)
    down[:, 1::2] = -1
    code = emit_expert(up, down).ljust(32768, b"\0")
    fn = compile_host().h3_probe
    fn.argtypes = [ct.c_void_p] * 5 + [ct.c_int]
    fn.restype = ct.c_int
    blank = bytes(2048)
    out = np.zeros(138, np.uint8)
    out[:32] = 1
    assert 0 < fn(code, blank, blank, blank, out.ctypes.data, out.size) < 8000
    assert out[64:80].view("<i2").tolist() == [992, -992] * 4
