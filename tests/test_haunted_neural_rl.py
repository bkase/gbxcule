"""Release tests for the gated C.1 cartridge. The CUDA case takes the GB10 lease."""

import hashlib
import json
import os
import shutil
import subprocess
from dataclasses import replace
from itertools import product
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pytest
import torch

from gbxcule.rl import blood_cuda
from gbxcule.rl import haunted_sm83 as hw
from gbxcule.rl.blood_haunted_env import HauntedEnv
from gbxcule.rl.haunted_spec import gumbel_table
from gbxcule.rl.haunted_verify import apply_bps, apply_ips, blank_sram, boot, word
from tools.haunted_neural_rl import CHECKPOINT, HERE
from tools.haunted_neural_rl.ablate import (
    compare,
    fixtures,
    frontier_probes,
    native,
    reference,
    tensor,
    without_pp,
)
from tools.haunted_neural_rl.gpu import experiment
from tools.haunted_neural_rl.league import reproduce, separate
from tools.haunted_neural_rl.link import compile_cart, validate
from tools.haunted_neural_rl.model import (
    BASE,
    Experts,
    Policy,
    expert_id,
    pack,
    slot,
    update,
)
from tools.haunted_neural_rl.native import LEAGUE, Check, blood, inputs, pyboy
from tools.haunted_neural_rl.packed import activation, tables, trits

RELEASE = "d7e399372f0946396348cecf0ec4c789ce37c5240368f1b6ca5e9e7fb1bd954d"
ASCENT = "69549b364273dec37937fc47421575277da850f631d591207e5c6b06811c480b"
FIVE_BADGES = "d23486009687e48a95db98c8c7491f502416c8c987e08016f64655f89bfce076"
LEGACY = "b2e0c286f2ff2733f34992aa95b39a7bf9a3fa0e573dd62e7875b0858227ceb6"


@pytest.fixture(scope="module")
def artifact(tmp_path_factory):
    if not Path("red.gb").is_file():
        pytest.skip("Local US Red required")
    with patch.dict(os.environ, CUDA_VISIBLE_DEVICES=""):
        return compile_cart(tmp_path_factory.mktemp("neural") / "neural.gb")


def test_gates_have_gradients_and_never_decay():
    torch.default_generator.manual_seed(2026)
    h = torch.arange(16).float() % 2
    for _ in range(1000):
        h = update(h, torch.zeros_like(h))
    assert torch.equal(h, torch.arange(16) % 2)
    assert update(h, torch.ones_like(h)).all()
    assert not update(h, -torch.ones_like(h)).any()
    model = Experts(3, 4)
    y, z = model(h)
    (y.sum() + ((z - (1 - h)) ** 2).sum()).backward()
    for parameter in model.parameters():
        assert parameter.grad is not None and parameter.grad.abs().sum() > 0


def test_all_four_trit_products():
    # Exhaust all signed inputs, weights and thresholded hidden nibbles.
    lut = dict(tables())
    weights = np.array(list(product((-1, 0, 1), repeat=4)))
    columns = trits(weights)
    assert len(np.unique(columns)) == 81
    for vector in weights:
        page, op = activation(vector, 0)[2:]
        assert op in (0x86, 0x96)
        row = np.frombuffer(lut[page << 8], "i1")[columns]
        np.testing.assert_array_equal(row if op == 0x86 else -row, weights @ vector)
    for nibble in range(16):
        bits = np.array([int(c) for c in f"{nibble:04b}"])
        row = np.frombuffer(lut[(0x7F - nibble) << 8], "i1")[columns]
        np.testing.assert_array_equal(row, weights @ bits)


def test_bank_isolation():
    with np.load(CHECKPOINT / "memory.npz") as w:
        for name in ("up", "head", "value", "gate"):
            assert np.isin(w[name], [-1, 0, 1]).all()
        codes = np.unique(w["context"], axis=0)
        assert len(codes) == 8 and w["gate"].shape[-1] == 16
        for code in codes:
            competitors = codes[codes[:, 0] == code[0]]
            distance = (competitors != code).sum(1)
            assert np.all(distance[distance > 0] == 8)
        # No mutation of a learned command can be hidden by the decoder.
        commands = w["gate"]
        h = np.where(commands == 0, w["context"][:, None, :], commands > 0)
        assert (h[:, :, None, :] == codes).all(-1).any(-1).all()
        assert BASE + len(commands) == 85


def test_frozen_checkpoint_and_compaction(artifact, tmp_path):
    for name in ("memory.npz", "gates.npz"):
        shutil.copy(CHECKPOINT / name, tmp_path / name)
    original = compile_cart(tmp_path / "packed.gb", tmp_path)
    assert original.build.banks_used == 85
    assert (
        hashlib.sha256(original.build.rom).hexdigest()
        == "8113f310bfcd857015fadd915d442e0547f2fb5249b43acbd1bd30c3ad797ee0"
    )
    full = artifact.memory
    for key, value in original.memory.items():
        current = full[key]
        if key == "gate":
            assert np.argwhere((current[: len(value)] != value).any(-1)).tolist() == [
                [51, 32]
            ]
        else:
            np.testing.assert_array_equal(
                value,
                current if current.shape == value.shape else current[: len(value)],
            )
    shutil.copy(CHECKPOINT / "extension.npz", tmp_path / "extension.npz")
    compact = compile_cart(tmp_path / "five.gb", tmp_path)
    assert compact.build.banks_used == 175
    assert hashlib.sha256(compact.build.rom).hexdigest() == (
        "b0f3db64688e6a0209c1ffa4e46be2e17972e5b163b5b1610e8f7030f4aa6582"
    )
    for key, value in compact.memory.items():
        current = full[key]
        if key == "gate":
            assert np.argwhere((current[: len(value)] != value).any(-1)).tolist() == [
                [416, 55]
            ]
        else:
            np.testing.assert_array_equal(
                value,
                current if current.shape == value.shape else current[: len(value)],
            )
    shutil.copy(CHECKPOINT / "frontier.npz", tmp_path / "frontier.npz")
    ascent = compile_cart(tmp_path / "ascent.gb", tmp_path)
    assert hashlib.sha256(ascent.build.rom).hexdigest() == ASCENT
    assert len(full["context"]) + BASE == 2220
    assert len(np.unique(full["context"], axis=0)) == 274
    for key, value in ascent.memory.items():
        current = (
            full[key] if full[key].shape == value.shape else full[key][: len(value)]
        )
        if key == "gate":
            assert np.argwhere((current != value).any(-1)).tolist() == [[1738, 19]]
        else:
            np.testing.assert_array_equal(current, value)
    for e, context in enumerate(full["context"], BASE):
        assert expert_id(full, slot(e), pack(context)) == e
    invalid = {k: v.copy() for k, v in full.items()}
    invalid["context"][-1] = invalid["context"][71]
    with pytest.raises(ValueError, match="directory"):
        validate(invalid)


def test_image_and_patch_roundtrips(artifact):
    rom = artifact.build.rom
    assert hashlib.sha256(rom).hexdigest() == RELEASE
    assert len(rom) == 8 * 1024 * 1024
    assert rom[0x147:0x14A] == bytes([0x1B, 8, 4])
    assert hw.SRAM_BANK == 4 and hw.SRAM_SIZE == 128 * 1024
    assert artifact.build.banks_used == 417
    # Large directories spill past the sampler. Even its zero high bytes
    # affect stochastic decisions on a later latch transition.
    sampler = np.asarray(gumbel_table(0.17), dtype="<i2").view("u1").reshape(-1, 2)
    base = hw.DRIVER * hw.BANK + 0x3900
    assert rom[base : base + 512] == sampler.T.tobytes()
    red = Path("red.gb").read_bytes()
    assert apply_bps(red, hw.bps_patch(red, artifact.build)) == rom
    assert apply_ips(red, hw.ips_patch(red, artifact.build)) == rom


def test_unsafe_key_is_rejected(artifact):
    invalid = {k: v.copy() for k, v in artifact.memory.items()}
    invalid["cols"][0, 0] = 138
    with pytest.raises(ValueError, match="outside"):
        validate(invalid)


@pytest.mark.parametrize("name", ["confirmB_hold18", "confirmP_hold22"])
def test_release_traces(name):
    with np.load(HERE / "traces" / f"{name}.npz") as trace:
        assert str(trace["rom"]) == LEGACY
        assert hashlib.sha256(trace["inputs"].tobytes()).hexdigest() == str(
            trace["input_digest"]
        )
        assert trace["release"].sum() >= 150
        assert np.all(np.diff(trace["frame"]) > 0)
        assert trace["badges"][-1] == 7
        m = trace["area"]
        # A move slot and an actual crossing separate teaching and using Cut.
        cut = np.where((trace["moves"] == 15).any(1))[0][0]
        index = cut
        for area in (96, 95, 94, 5, 89):
            index += np.where(m[index:] == area)[0][0]
        tree = (m == 5) & (trace["x"] == 15) & (trace["y"] == 18)
        index += np.where(tree[index:])[0][0]
        index += np.where(
            (m[index:] == 92)
            & (trace["battle"][index:] == 2)
            & (trace["y"][index:] <= 3)
        )[0][0]
        surge = np.where(trace["badges"] & 4)[0][0]
        assert index < surge and 20 in m[surge:]
        if name == "confirmP_hold22":
            i = np.where(
                (m == 82)
                & (trace["expert"] == 84)
                & (trace["action"] == 5)
                & (trace["pp"][:, 0] == 0)
            )[0][0]
            assert trace["pp"][i, 1] == 10 and trace["pp"][-1, 1] < 10


@pytest.mark.parametrize(
    ("suffix", "prefix"), [("P_hold22", 58891), ("B_hold18", 60227)]
)
def test_extended_traces(suffix, prefix):
    traces = HERE / "traces"
    with (
        np.load(traces / f"confirm{suffix}.npz") as old,
        np.load(traces / f"audit{suffix}.npz") as live,
    ):
        assert str(live["rom"]) == FIVE_BADGES
        assert hashlib.sha256(live["inputs"].tobytes()).hexdigest() == str(
            live["input_digest"]
        )
        assert live["release"].sum() >= 150
        assert np.all(np.diff(live["frame"]) > 0)
        for field in old.files:
            if old[field].ndim:
                np.testing.assert_array_equal(old[field][:prefix], live[field][:prefix])
        assert np.any(old["latches"][prefix] != live["latches"][prefix])
        assert live["ticks"].max() * 64 <= 108000
        events = json.loads(str(live["milestones"]))
        ordered = [
            "brock",
            "misty",
            "cut",
            "surge",
            "route9",
            "route10",
            "rock_tunnel",
            "rock_b1f",
            "lavender",
            "route8",
            "west_path",
            "celadon",
            "celadon_gym",
            "erika",
            "game_corner",
            "hideout",
            "lift_key",
            "silph_scope",
            "tower",
            "dig",
            "tower_6f",
            "tower_7f",
            "fuji_house",
            "flute",
            "route12",
            "snorlax",
            "route13",
            "route14",
            "route15",
            "fuchsia",
            "fuchsia_gym",
            "koga",
            "safari_gate",
            "safari_zone",
            "teeth",
            "secret_house",
            "hm03",
            "warden",
            "hm04",
        ]
        assert np.all(np.diff([events[k] for k in ordered]) > 0)
        assert live["badges"][-1] == 31
        bag = live["bag"]
        for key, item, area in (
            ("lift_key", 74, 202),
            ("silph_scope", 72, 202),
            ("flute", 73, 149),
            ("teeth", 64, 219),
            ("hm03", 198, 222),
            ("hm04", 199, 155),
        ):
            first = np.flatnonzero((bag == item).any(1))[0]
            assert live["frame"][first] == events[key] and live["area"][first] == area
        assert 64 not in bag[-1] and {198, 199} <= set(bag[-1])
        i = np.flatnonzero(live["badges"] & 16)[0]
        assert live["area"][i] == 157 and live["frame"][i] == events["koga"]
        i = np.flatnonzero(live["badges"] & 8)[0]
        assert live["area"][i] == 134 and live["frame"][i] == events["erika"]
        assert live["expert"].max() > 255


@pytest.mark.parametrize(
    ("suffix", "prefix"), [("P_hold22", 78172), ("B_hold18", 78210)]
)
def test_frontier_traces(suffix, prefix):
    traces = HERE / "traces"
    with (
        np.load(traces / f"audit{suffix}.npz") as old,
        np.load(traces / f"ascent{suffix}.npz") as live,
    ):
        assert str(live["rom"]) == ASCENT
        assert hashlib.sha256(live["inputs"].tobytes()).hexdigest() == str(
            live["input_digest"]
        )
        assert live["release"].sum() >= 215
        assert np.all(np.diff(live["frame"]) > 0)
        assert live["ticks"].max() * 64 <= 108000
        for key in old.files:
            if old[key].ndim:
                np.testing.assert_array_equal(old[key][:prefix], live[key][:prefix])
        assert np.any(old["latches"][prefix] != live["latches"][prefix])
        events = json.loads(str(live["milestones"]))
        ordered = [
            "hm04",
            "left_warden",
            "fresh_water",
            "saffron",
            "silph",
            "card_key",
            "silph_7f",
            "silph_rival",
            "lapras",
            "surf",
            "strength",
            "silph_11f",
            "silph_giovanni",
            "silph_victory",
            "saffron_gym",
            "sabrina",
            "diglett_cave",
            "pallet_return",
            "route21",
            "cinnabar",
            "mansion",
            "secret_key",
            "cinnabar_gym",
            "blaine",
            "viridian_gym",
            "giovanni",
            "route22",
            "route22_rival",
            "route22_victory",
            "route23",
            "victory_road",
            "strength_active",
            "victory_2f",
        ]
        assert np.all(np.diff([events[k] for k in ordered]) > 0)
        party = live["party"]
        assert party.shape == (len(live["frame"]), 8)
        assert party[-1, :3].tolist() == [2, 180, 19]
        assert {57, 70} <= set(party[-1, 3:7])
        assert not party[:, -1].any()
        for key, area, condition in (
            ("fresh_water", 126, (live["bag"] == 60).any(1)),
            ("card_key", 210, (live["bag"] == 48).any(1)),
            ("lapras", 212, party[:, 2] == 19),
            ("surf", 212, (party[:, 3:7] == 57).any(1)),
            ("strength", 212, (party[:, 3:7] == 70).any(1)),
            ("sabrina", 178, live["badges"] & 32),
            ("secret_key", 216, (live["bag"] == 43).any(1)),
            ("blaine", 166, live["badges"] & 64),
            ("giovanni", 45, live["badges"] & 128),
        ):
            i = np.flatnonzero(condition)[0]
            assert live["frame"][i] == events[key] and live["area"][i] == area
        assert live["badges"][-1] == 255
        assert live["expert"].max() > 1700
        assert live["obs"].shape == (len(party), 138)
        np.testing.assert_array_equal(live["obs"][:, 135], live["release"])
        field = live["field"]
        assert field.shape == (len(party), 2)
        for key, area, condition in (
            ("surf_crossing", 32, field[:, 0] == 2),
            ("route22_rival", 33, live["battle"] == 2),
            ("strength_active", 108, field[:, 1] & 1),
            ("victory_2f", 194, live["badges"] == 255),
        ):
            i = np.flatnonzero((live["area"] == area) & condition.astype(bool))[0]
            assert live["frame"][i] == events[key]
        assert live["area"][-1] == 194 and live["hp"][-1] > 0


@pytest.mark.parametrize(
    ("suffix", "prefix"), [("P_hold22", 90151), ("B_hold18", 89714)]
)
def test_league_traces(suffix, prefix):
    traces = HERE / "traces"
    with (
        np.load(traces / f"ascent{suffix}.npz") as old,
        np.load(traces / f"hof{suffix}.npz") as live,
        np.load(traces / f"zero{suffix}.npz") as zero,
    ):
        assert str(live["fill"]) == "ff" and str(zero["fill"]) == "00"
        assert set(live.files) == set(zero.files)
        for key in live.files:
            if key != "fill":
                np.testing.assert_array_equal(live[key], zero[key])
        for key in (
            "frame",
            "area",
            "x",
            "y",
            "hp",
            "badges",
            "obs",
            "action",
            "expert",
            "latches",
            "ticks",
        ):
            np.testing.assert_array_equal(live[key][:prefix], old[key][:prefix])
        assert live["area"][prefix] == 194
        assert live["expert"][prefix] == BASE + 1738
        assert (live["latches"][prefix] != old["latches"][prefix]).any()
        assert_induction(live)
        if suffix == "P_hold22":
            active, full = live["cycles"].T
            assert len(full) == len(live["frame"])
            assert np.all((active > 0) & (active <= full))
            assert full.max() <= 115_000


def assert_induction(trace):
    assert str(trace["rom"]) == RELEASE
    frames = trace["frame"]
    assert len(frames) == int(trace["verified"]) > 100_000
    assert np.all(np.diff(frames) > 0)
    assert trace["obs"].shape == (len(frames), 138)
    np.testing.assert_array_equal(trace["release"], trace["obs"][:, 135])
    keys = trace["inputs"].tobytes()
    assert keys == inputs(str(trace["profile"]), str(trace["backend"]), len(keys))
    assert hashlib.sha256(keys).hexdigest() == str(trace["input_digest"])
    polls = json.loads(str(trace["polls"]))
    assert polls["4"] > 35000 and polls["20"] > 35000 and trace["release"].sum() > 300
    events = json.loads(str(trace["milestones"]))
    area, battle = trace["area"], trace["battle"]
    sequence = [
        "giovanni",
        "victory_road",
        "strength_active",
        "victory_2f",
        "strength_2f",
        "victory_3f",
        "strength_3f",
        "route23_north",
        "indigo",
        "lobby",
        "hp_pp174",
        "fire_blast",
    ]
    for label, room in (("strength_2f", 194), ("strength_3f", 198)):
        i = np.searchsorted(frames, events[label])
        assert area[i - 1] == area[i] == room
        assert (trace["field"][i - 1 : i + 1, 1] & 1).tolist() == [0, 1]
    for room, label in LEAGUE.items():
        start, end = label + "_battle", label + "_victory"
        sequence.extend((start, end))
        lo, hi = np.searchsorted(frames, [events[start], events[end]])
        assert (area[lo : hi + 1] == room).all() and (battle[lo:hi] == 2).all()
        assert battle[hi] == 0 and trace["hp"][hi] > 0
    sequence.extend(("hall_room", "hall_of_fame"))
    assert np.all(np.diff([events[k] for k in sequence]) > 0)
    first = np.flatnonzero(trace["party"][:, -1] == 1)[0]
    assert frames[first] == events["hall_of_fame"]
    assert (area[first:] == 118).all() and (trace["badges"][first:] == 255).all()


def test_league_replay_fit(artifact):
    assert reproduce() == 8
    # Relearn the Champion party-menu transfer. Mask the learned row and
    # protect every earlier example routed to its parent expert.
    w = artifact.memory
    with np.load(HERE / "traces" / "hofB_hold18.npz") as live:
        transition = np.flatnonzero((live["latches"] == [10, 2]).all(1))[0]
        e = int(live["expert"][transition]) - BASE
        obs = live["obs"][:, w["cols"][e]]
        previous = obs[:transition][live["expert"][:transition] == e + BASE]
        key = separate(obs[transition], previous, w["keys"][e, :-1])
        np.testing.assert_array_equal(key, w["keys"][e, -1])
        with pytest.raises(ValueError, match="conflict|margin"):
            separate(obs[transition], obs[[transition]], w["keys"][e, :-1])


def test_extra_takeover_during_oak_speech():
    traces = HERE / "traces"
    with (
        np.load(traces / "hofB_hold18.npz") as old,
        np.load(traces / "hofB_hold18+3256100.npz") as changed,
    ):
        assert_induction(changed)
        start = 3_256_100
        delta = np.flatnonzero(old["inputs"] != changed["inputs"])
        np.testing.assert_array_equal(delta, np.arange(start, start + 240))
        assert changed["release"].sum() == old["release"].sum() + 1
        times = json.loads(str(changed["milestones"]))
        assert times["champion_victory"] < start < times["hall_room"]
        assert (
            times["hall_of_fame"] != json.loads(str(old["milestones"]))["hall_of_fame"]
        )


def controls():
    keys = bytearray(3800)
    keys[1400:1520] = bytes([8]) * 120
    keys[1520:1640] = bytes([9]) * 120
    return bytes(keys)


def test_blank_power_on_private_initialization(artifact):
    starts = []
    for fill in ("ff", "00", "random"):
        game = boot(artifact.build.rom, fill)
        try:
            game.tick(1600, False, False)
            d = bytes(game.memory[4, hw.MAGIC : hw.OBS])
            assert d[:2] == b"H1" and word(d, hw.DECISIONS) > 10
            assert d[32:34] == bytes(2)
            starts.append((word(d, hw.DECISIONS), word(d, hw.RNG), d[32:160]))
            expected = blank_sram(fill)
            assert (
                bytes(game.memory[5, 0xA000:0xBFFF])
                == expected[5 * 8192 : 6 * 8192 - 1]
            )
        finally:
            game.stop(save=False)
    assert starts[0] == starts[1] == starts[2]


def test_select_interrupt_and_release(artifact):
    check = Check(artifact)
    stats = {}
    for _, key, button, data, _ in pyboy(artifact, controls(), stats, True):
        check.event(key, button, data)
    assert {4, 20} <= set(check.seen)
    assert not check.release and check.count > 40
    assert stats["full_max"] <= 108000


def test_guard_detects_direct_and_indirect_access(artifact, tmp_path):
    if not Path("target/neural_cpu").is_file():
        pytest.skip("Build the instrumented Blood verifier with build.sh")
    check = Check(artifact)
    for _, key, button, data, _ in blood(artifact, controls(), tmp_path / "keys"):
        check.event(key, button, data)
    assert check.count > 40 and {4, 20} <= set(check.seen)
    # Replace a five-byte deadline check. The rest of the ROM is valid,
    # so a guard that accidentally skips the fast path will fail this test.
    origin = hw.DRIVER * hw.BANK + 0x2000
    bad = replace(artifact, path=tmp_path / "fault.gb")
    for probe in (
        b"\xfa\x00\xc0",
        b"\xea\xff\xdf",
        b"\x21\x22\xe0\x7e",
        b"\x21\x00\xc0\x77",
        b"\x3e\xc0\xe0\x46",  # DMA from WRAM
        b"\x3e\xf0\xe0\x46",  # DMA from echo RAM
    ):
        image = bytearray(artifact.build.rom)
        image[origin : origin + 5] = probe.ljust(5, b"\0")
        bad.path.write_bytes(image)
        with pytest.raises(subprocess.CalledProcessError):
            list(blood(bad, controls(), tmp_path / "fault.keys"))


def check_ablations(actual, removed):
    y, e, h = actual
    assert y.argmax(1)[:8].tolist() == [2, 4, 5, 1, 1, 5, 4, 5]
    assert e[1] == 11 and e[2] >= BASE
    assert np.any(h[3, :2] != h[4, :2])
    assert y.argmax(1)[8:24].tolist() == [5, 1, 1, 1] * 4
    assert e[43:47].tolist() == [47] * 4
    assert h[43:47, :2].view("u1").tolist() == [[122, 7], [139, 247]] * 2
    with np.load(HERE / "late_probes.npz") as probes:
        end = 47 + len(probes["experts"])
        np.testing.assert_array_equal(e[47:end], probes["experts"])
        np.testing.assert_array_equal(h[47:end, :2].view("u1"), probes["post"])
        assert e[47:end].max() > 255
    for i, (_, _, post, expert) in enumerate(frontier_probes(), start=end):
        np.testing.assert_array_equal(h[i, :2].view("u1"), post)
        assert e[i] == expert
    assert e[40:43].tolist() == [8, 8, 0] and h[40, 96] == 0
    assert y.argmax(1)[24:40].tolist() == ([1] * 16 if removed else [5, 1, 1, 1] * 4)


def test_native_counterfactuals(artifact, tmp_path):
    for removed, cart in enumerate((artifact, without_pp(tmp_path))):
        x, h = fixtures(cart)
        expected = reference(cart, x, h)
        compare(expected, tensor(Policy(cart.tensors, cart.memory), x, h, "cpu"))
        actual = native(cart, x, h)
        compare(expected, actual)
        check_ablations(actual, removed)


@pytest.mark.skipif(
    os.environ.get("CUDA_VISIBLE_DEVICES") == "" or not torch.version.cuda,
    reason="Explicit GPU run only",
)
def test_locked_cuda(artifact, tmp_path):
    library = Path("target/haunted_wave2_rl.so")
    if not library.is_file():
        pytest.skip("Build the local C.1 shared library first")
    # Link, prepare probes, and evaluate CPU references before taking a lease.
    cases = []
    with patch.dict(os.environ, CUDA_VISIBLE_DEVICES=""):
        for cart in (artifact, without_pp(tmp_path)):
            x, h = fixtures(cart)
            cases.append(
                (Policy(cart.tensors, cart.memory), x, h, reference(cart, x, h))
            )
    blood_cuda.LIBRARY = library.resolve()
    with experiment(
        "cuda_test", "CUDA/SM83 counterfactual parity and live C.1 smoke"
    ) as (lease, result):
        with lease.slice():
            env = HauntedEnv(
                16,
                seed=531,
                goal="kanto",
                compact=True,
                auto_reset=False,
                limit=100,
                capture=20,
            )
        for removed, (model, x, h, expected) in enumerate(cases):
            with lease.slice(), torch.no_grad():
                actual = tensor(model, x, h, "cuda")
            result["ablated" if removed else "full"] = compare(expected, actual)
            check_ablations(actual, removed)
        actor = cases[0][0]
        start = lease.total
        with lease.slice(), torch.no_grad():
            state = torch.zeros((16, 128), device="cuda", dtype=torch.int8)
            for _ in range(4):
                y, _, state = actor(env.obs, state)
                env.step(y.argmax(-1).byte())
            assert not env.machine.live.trapped.item()
        result.update(steps=64, sps=64 / (lease.total - start))
    assert 0 < lease.peak <= 3
