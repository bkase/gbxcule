"""CPU conformance of the long campaign, including expansion bank 256."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from gbxcule.rl import haunted_sm83 as hw
from tools.haunted_arch import hof_campaign as campaign
from tools.haunted_arch import hof_movie as movie
from tools.haunted_arch.atlas import crop
from tools.haunted_arch.bench import Trace, challenge
from tools.haunted_arch.forest import Leaf, Split
from tools.haunted_arch.hof import Page, battle, field_move, upgrade
from tools.haunted_arch.link import address, compile_policy, tree_code, verify_policy
from tools.haunted_arch.policy import PHASE, SIZE, Policy, Rule, train

RED = Path("red.gb")
LEDGER = Path("tools/haunted_arch/measurements_hof.jsonl")
requires_red = pytest.mark.skipif(not RED.is_file(), reason="local US Red required")


def test_pad_schedules_are_open_loop():
    assert not any(campaign.pad("clean", 30000))
    periodic = campaign.pad("periodic")
    fixed = campaign.pad("fixed")
    for window in range(95000, len(periodic) - 599, 100000):
        assert periodic[window : window + 600] == challenge(600)
    for window in (22200, *campaign.FIXED):
        assert fixed[window : window + 600] == challenge(600)
    for mode, t in campaign.EXTRA.items():
        burst = campaign.pad(mode)
        assert burst[:t] == fixed[:t] and burst[t + 600 :] == fixed[t + 600 :]
        assert burst[t : t + 600] == challenge(600)
    with pytest.raises(ValueError):
        campaign.pad("unknown")


def test_features_are_confined_to_c1():
    assert {address(i) for i in range(138 + SIZE)} == {
        *range(hw.OBS, hw.OBS + 138),
        *range(hw.STATE, hw.STATE + SIZE),
    }
    for col in (-1, 138 + SIZE, 0xD356, 0xD5A2):
        with pytest.raises(ValueError, match="C.1"):
            tree_code(Split(col, 1, Leaf(0), Leaf(1)), hw.BANK)


def paged_policy():
    # Exercise both legacy Cut phases, a far indirect jump and a tail-call.
    policy = Policy(four_screen_memory=True)
    policy.experts["escape"] = (Leaf(2),)
    for i in range(1, 256):
        policy.experts[str(i)] = (Leaf(1),)
    policy.rules = [Rule([], "1", ((PHASE, 100),))]
    policy.secondary = [Rule([], "escape", ())]
    policy.east = [
        Rule([(PHASE, 100)], "2", ((PHASE, 101),)),
        Rule([], "3", ((PHASE, 254),)),
    ]
    policy.pages = {
        i: [Rule([], "escape", ())] for i in range(38, 254) if i not in (100, 101)
    }
    policy.pages[254] = [Rule([], "@255", ())]
    policy.pages[255] = [Rule([(135, 1)], "4", ()), Rule([], "255", ())]
    return policy


@requires_red
@pytest.mark.parametrize("fill", ["00", "ff"])
def test_high_page_and_select(tmp_path: Path, fill: str):
    policy = paged_policy()
    cart = compile_policy(policy, tmp_path / "high.gb")
    assert hw.DRIVER + cart.build.banks_used > 256
    assert all(p["identical"] for p in campaign.release(policy, cart)["patch"].values())
    trace, _ = campaign.pyboy(cart, bytes(600) + challenge(1200), fill)
    verify_policy(policy, trace.records)
    routes = [d[4] for d, _ in trace.records if d[2] != hw.HUMAN]
    assert routes[:4] == [1, 2, 3, 255]
    assert 4 in routes and {4, 20, 32} <= set(trace.physical)
    assert len(campaign.takeovers(trace)) > 1
    assert trace.report(cart)["active_m"]["mean"] < 100000


@requires_red
def test_bad_bank_and_reserved_pages(tmp_path: Path):
    p = paged_policy()
    p.experts["extra"] = (Leaf(0),)
    with pytest.raises(ValueError, match="expert byte"):
        compile_policy(p, tmp_path / "big.gb")
    del p.experts["extra"]
    p.pages[100] = [Rule([], "escape", ())]
    with pytest.raises(ValueError, match="early routers"):
        compile_policy(p, tmp_path / "cut.gb")


def test_strength_encounter_takes_battle_route():
    policy = Policy(experts={"run": (Leaf(7),), "escape": (Leaf(2),)})
    battle(policy)
    field_move(Page(policy, 156), "strength", 157)
    state = bytes([156]) + bytes(SIZE - 1)
    obs = bytearray(138)
    obs[60] = 124
    obs[105:107] = bytes((133, 136))
    scores, _, after = policy.forward(bytes(obs), state)
    assert scores.argmax() == 7 and after[0] == 156


def test_progress_excludes_defeated_league_attempts():
    t = Trace("test")
    for frame, room in enumerate((245, 246, 174, *campaign.ROOMS, 118), start=100):
        sample = bytearray(len(campaign.DETAIL))
        sample[0], sample[3] = room, 255
        if room in campaign.ROOMS:
            sample[43 + campaign.ROOMS.index(room)] = 2
        t.scores.append(bytes(sample))
        t.frames.append(frame)
        t.active.append(10000)
    p = campaign.progression(t, [(100, 255, 0), (118, 255, 1)])
    assert p["league_attempts"] == 2
    assert list(p["league"].values()) == list(range(103, 108))
    assert p["hall_frame"] == 118 and p["final_map"] == 118


@pytest.mark.parametrize("key,mode", [(0, 0), (32, 1), (4, 2), (20, 2)])
def test_recording_layout(key: int, mode: int):
    raw = campaign.SHOT.pack(1234567, 100000, 10775, key, 200, 181, 255, 118, 97, 1)
    sample = movie.Sample(*campaign.SHOT.unpack(raw))
    assert sample.mode == mode
    frame = movie.annotated(sample, bytes([128]) * (160 * 144), "", 1234567)
    assert frame.size == (640, 800) and frame.getpixel((0, 96)) == (128, 128, 128)


@requires_red
@pytest.mark.skipif(
    not Path("target/haunted_h3/ram.npy").is_file()
    or not Path("target/haunted_coldboot/examples/31.bin").is_file(),
    reason="requires the offline campaign demonstration and intro examples",
)
def test_retrain_release(tmp_path: Path):
    policy = upgrade(train())
    # A partially scrolled gate still shows the entrance border. The
    # observer can miss the stationary tile on a map transfer.
    obs = bytearray(138)
    obs[0] = obs[3] = obs[6] = 16
    obs[44], obs[110], obs[137] = 17, 9, 1
    _, _, state = policy.forward(bytes(obs), bytes([105]) + bytes(SIZE - 1))
    assert state[0] == 106
    # Locked versus opened Cinnabar gate. Only the former should retry.
    for example, destination in ((75803, 121), (75903, 122)):
        obs[:90] = crop(example, 12, 11).tobytes()
        obs[137] = 0
        _, _, state = policy.forward(bytes(obs), bytes([122]) + bytes(SIZE - 1))
        assert state[0] == destination
    cart = compile_policy(policy, tmp_path / "hof.gb")
    release = campaign.release(policy, cart)
    assert release["banks"] <= 448 and release["experts"] <= 256
    records = map(json.loads, LEDGER.read_text().splitlines())
    assert release == next(row for row in records if row["kind"] == "release")
    trace, _ = campaign.pyboy(cart, campaign.pad("periodic", 25000), "00")
    verify_policy(policy, trace.records)
    assert len(trace.frames) > 900
    assert {4, 20} <= set(trace.physical)


@requires_red
def test_blood_bus_detects_forbidden_read_and_echo_write(tmp_path: Path):
    """Negative controls. Same instruction length for SRAM, WRAM and echo."""
    import shutil
    import subprocess

    from tools.haunted_arch.blood import instrument

    if not shutil.which("blood"):
        pytest.skip("Blood compiler required")
    cart = compile_policy(paged_policy(), tmp_path / "audit.gb")
    runner = tmp_path / "runner"
    instrument(cart.build.symbols, runner)
    keys = tmp_path / "pad.bin"
    keys.write_bytes(bytes(300))
    start = (hw.DRIVER + 1) * hw.BANK
    assert cart.build.rom[start : start + 3] == bytes((0x3E, 110, 0xCD))
    for op, addr in ((0xFA, hw.STATE), (0xFA, 0xD356), (0xEA, 0xE100)):
        blob = bytearray(cart.build.rom)
        # Replace one five-byte deadline call with LD plus two NOPs.
        blob[start : start + 5] = bytes([op, addr & 255, addr >> 8, 0, 0])
        blob[0x14E:0x150] = bytes(2)
        blob[0x14E:0x150] = (sum(blob) & 65535).to_bytes(2, "big")
        campaign.validate_rom(bytes(blob))
        cart.path.write_bytes(blob)
        res = subprocess.run(
            [runner, cart.path, keys, "cold", "00"], capture_output=True
        )
        if addr == hw.STATE:
            assert res.returncode == 0 and res.stdout
        else:
            assert res.returncode and b"CPU trap" in res.stderr


def test_published_matrix():
    rows = list(map(json.loads, LEDGER.read_text().splitlines()))
    (release,) = [r for r in rows if r["kind"] == "release"]
    (film,) = [r for r in rows if r["kind"] == "video"]
    runs = {
        (r["backend"], r["mode"], r["sram"]): r for r in rows if r["kind"] == "cold"
    }
    for backend in ("pyboy", "blood_sm83"):
        for mode in campaign.MODES:
            zero = runs[backend, mode, "00"]
            assert {**zero, "sram": "ff"} == runs[backend, mode, "ff"]
    for mode in campaign.EXTRA:
        assert runs["blood_sm83", mode, "00"]["success"]
    for (_, mode, _), r in runs.items():
        assert r["success"] and r["parity"] and r["teams"] == 1
        assert r["rom_sha256"] == release["rom_sha256"] == film["rom_sha256"]
        assert r["input_sha256"] == campaign.digest(campaign.pad(mode))
        assert r["final_mask"] == 255 and r["final_map"] == 118
        frames = [*r["badge_frames"].values(), *r["league"].values(), r["hall_frame"]]
        assert len(frames) == 14 and frames == sorted(set(frames))
        assert r["decisions"] == sum(r["routes"]) > 65535
        assert r["active_m"]["mean"] < 100000
        assert len(r["holds"]) == r["hijacks"]
    assert film["hall_frame"] == runs["pyboy", "periodic", "00"]["hall_frame"]
    assert sum(film["modes"].values()) == int(film["stream"]["nb_frames"])
