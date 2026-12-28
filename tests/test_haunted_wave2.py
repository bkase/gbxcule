"""CPU regressions for the Wave 2 screen-only cartridge."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pytest

from gbxcule.rl import haunted_sm83 as hw
from gbxcule.rl.haunted_spec import forward_logits, load_checkpoint
from gbxcule.rl.haunted_verify import apply_bps, apply_ips
from tools.haunted_wave1.native import inputs
from tools.haunted_wave2 import DEFAULT, HERE
from tools.haunted_wave2.data import Graph
from tools.haunted_wave2.link import compile_cart
from tools.haunted_wave2.model import encode
from tools.haunted_wave2.native import Check, pyboy

SHA = "4f673e60928fd0e93ed91d49731ab675b4cc0d7e3af736ee0bad7909ebaad5c0"
TRACE = HERE / "traces"


@pytest.fixture(scope="module")
def artifact(tmp_path_factory):
    if not Path("red.gb").exists():
        pytest.skip("Local Red cartridge required")
    return compile_cart(
        DEFAULT, tmp_path_factory.mktemp("rom") / "wave2.gb", 61, 0.17, 20, ship=True
    )


def test_wave2_checkpoint():
    cfg, t = load_checkpoint(DEFAULT)
    assert cfg.compact and cfg.n_experts == 14 and cfg.n_blocks == 1
    assert not t["state_in"][:96].any()
    assert t["enc"].shape == (128, 138)
    assert np.all(np.isin(t["router"], [-1, 0, 1]))
    assert set(np.flatnonzero(t["enc"][:, 110:134].any(0))) == {0, 1, 2, 12, 14}


def test_wave2_rom_and_patches(artifact):
    build = artifact.build
    assert len(build.rom) == 8 * 1024 * 1024
    assert build.banks_used == 65
    assert hashlib.sha256(build.rom).hexdigest() == SHA
    red = Path("red.gb").read_bytes()
    assert apply_ips(red, hw.ips_patch(red, build)) == build.rom
    assert apply_bps(red, hw.bps_patch(red, build)) == build.rom


def test_wave2_first_commits_and_takeover(artifact):
    # Cold boot without any initialized gameplay RAM or external state.
    keys = inputs("hold22", "pyboy", 3500)
    stats = {}
    check = Check(artifact)
    for _, key, button, data, _ in pyboy(artifact, keys, stats, True):
        check.event(key, button, data)
    assert check.count > 40
    assert stats["captures"] >= check.count
    assert stats["full_max"] < 120000


def test_wave2_menu_recognizes_both_pp_digits():
    cfg, t = load_checkpoint(DEFAULT)
    # The four terminal OBS_V2c observations from the Wave 1 PP stalls.
    # Hold the privately replayed screen context fixed and vary only tens.
    with np.load(TRACE / "observations.npz") as fixture:
        assert fixture["pp"].shape == (4, 138)
        for s in fixture["pp"]:
            assert tuple(s[[53, 94]]) == (246, 127)
            for digit, command in [(127, 5), (247, 1), (248, 1), (249, 1)]:
                z = s.copy()
                z[94] = digit
                y, route, _ = forward_logits(cfg, t, z, fixture["context"])
                assert route == (12,)
                assert y.argmax() == command


def test_wave2_nurse_and_story_gates():
    cfg, t = load_checkpoint(DEFAULT)
    with np.load(TRACE / "observations.npz") as data:
        screens = data["screen"]
        states = data["state"]
        routes = [
            forward_logits(cfg, t, x, h)[1][0]
            for x, h in zip(screens, states, strict=True)
        ]
        assert routes[2:] == [1, 0, 8, 8, 8, 7, 7, 6, 9, 10, 11, 11]
        # The old nurse projection also fired on this Route 4 screen.
        assert encode(t, data["road"][None])[0, 121] == -127
        assert states[4, 110] < 0
        _, _, healed = forward_logits(cfg, t, screens[5], states[5])
        assert healed[110] > 0
        _, _, fighting = forward_logits(cfg, t, data["pp"][0], healed)
        assert fighting[110] < 0


def test_wave2_empirical_costs():
    # The rejected action loses to a longer observed detour. An isolated
    # observation has no action, even if its location is adjacent.
    e = np.array([[100, 5, 120], [100, 7, 111], [111, 4, 120], [997, 5, 999]])
    assert Graph(e, {}).actions(120)[100] == 5
    route = Graph(e, {(100, 5): 3}).actions(120)
    assert route == {120: 1, 100: 7, 111: 4}


@pytest.mark.parametrize(
    "name,profile,frame,cut",
    [("cutP", "hold22", 1303728, 1492850), ("cutB", "hold18", 1311062, 1392955)],
)
def test_wave2_verified_traces(name, profile, frame, cut):
    records = [
        json.loads(line)
        for line in (HERE / "experiments.jsonl").read_text().splitlines()
    ]
    run = next(p for p in records if p["name"] == name)
    row = next(p for p in run["native"] if p["profile"] == profile)
    marks = row["marks"]
    assert run["rom"] == SHA
    assert (
        marks["brock"]
        < marks["hp_pp64"]
        < marks["misty"]
        < marks["35"]
        < marks["36"]
        < marks["88"]
        < marks["ticket"]
        == frame
    )
    assert (
        frame
        < marks["dig"]
        < marks["5"]
        < marks["94"]
        < marks["95"]
        < marks["96"]
        < marks["101"]
        < marks["hm01"]
        < marks["cut"]
        == cut
    )
    assert row["select_polls"] > 1000 and row["releases"] > 100
    if name == "cutP":
        assert row["mcycles"]["full_max"] < 120000
    with np.load(TRACE / f"poweron_{name}_{profile}.npz") as data:
        assert str(data["rom_sha256"]) == SHA
        assert row["verified"] == row["decisions"] == len(data["frame"])
        assert data["badges"][0] == 0 and data["badges"][-1] == 3
        assert np.all(np.diff(data["frame"]) > 0)
        assert np.count_nonzero(data["released"]) == row["releases"]
        assert data["physical"].tobytes() == inputs(
            profile, run["kind"], run["config"]["frames"]
        )
        assert {10, 11, 12, 13} <= set(data["expert_id"])
        learned = np.flatnonzero((data["moves"] == 15).any(1))
        assert data["frame"][learned[0]] == cut
        healed = np.searchsorted(data["frame"], marks["hp_pp64"])
        assert data["hp"][healed, 0] == data["hp"][healed, 1]
        assert data["hp"][healed - 1, 0] < data["hp"][healed, 0]
        assert data["pp"][healed - 1].sum() < data["pp"][healed].sum()


def test_wave2_recovery_schedules():
    runs = map(json.loads, (HERE / "experiments.jsonl").read_text().splitlines())
    first = next(q for q in runs if q["name"] == "regression")
    assert first["rom"] == SHA
    frames = {q["profile"]: q["marks"]["delivered"] for q in first["native"]}
    assert all(frames[k] < 100000 for k in ("10", "11", "17", "18", "30"))


def test_wave2_swarm():
    with np.load(TRACE / "swarm_trace_cutLive.npz") as data:
        assert data["expert_id"].shape == data["map"].shape == (260, 64)
        assert data["select"].any() and data["sticky"].any()
        assert np.all(data["expert_id"] < 14)


def test_wave2_gym_trace_is_an_anchor_not_a_cold_boot():
    with np.load(TRACE / "anchor_cutLive_28621.npz") as gym:
        badges = gym["badges"]
        assert badges.shape == (260, 48) and np.all(badges[0] == 3)
        np.testing.assert_array_equal(
            (badges[-1].reshape(3, 16) == 7).sum(1), [1, 1, 1]
        )
        with np.load(TRACE / "swarm_trace_cutLive.npz") as sparse:
            _, i, j = np.intersect1d(gym["lane"], sparse["lane"], return_indices=True)
            assert len(i)
            for field in set(gym.files) - {"lane"}:
                np.testing.assert_array_equal(gym[field][:, i], sparse[field][:, j])


def test_wave2_published_evidence():
    records = [
        json.loads(line)
        for line in (HERE / "experiments.jsonl").read_text().splitlines()
    ]
    runs = {r["name"]: r for r in records}
    assert len(runs) == len(records)
    assert all(r["hypothesis"] and r["outcome"] for r in records)
    for name, n, boulder, cascade in (("matchP", 8, 6, 4), ("matchB", 10, 5, 1)):
        run = runs[name]
        assert run["rom"] == SHA
        assert len(run["native"]) == n
        assert sum("brock" in q["marks"] for q in run["native"]) == boulder
        assert sum("misty" in q["marks"] for q in run["native"]) == cascade
    for run in records:
        for q in run.get("native", []):
            if "published_trace" in q:
                with np.load(HERE / q["published_trace"]) as trace:
                    assert str(trace["rom_sha256"]) == run["rom"]
                    assert q["verified"] == len(trace["frame"])
