"""CPU-only regression checks on the published Phase 3 evidence. No ROM needed."""

import sys
import zlib
from base64 import b64decode
from collections import Counter
from hashlib import sha256
from pathlib import Path
from random import Random

import numpy as np
from PIL import GifImagePlugin, Image

if __package__ in (None, "", "alphaglitch"):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from tools.alphaglitch.engine import ROOT, TELEMETRY
from tools.alphaglitch.optimize_speedrun import BASE, STAGES
from tools.alphaglitch.render_speedrun import GIF, LIMIT
from tools.alphaglitch.search import OUT, RESET, expand, load, opening
from tools.alphaglitch.unguided_qd import OUTPUT, balanced, descriptors


def test_coverage_sampling():
    lanes = np.zeros(4, dtype=TELEMETRY)
    lanes["cur_map"] = [2, 2, 2, 7]
    lanes["x"] = [1, 1, 2, 5]
    lanes["wram_hash"] = np.arange(4, dtype=np.uint64) + np.uint64(2**63)
    keys = descriptors(lanes)
    assert len(set(keys)) == 4 and keys[1][-1] == 2**63 + 1
    for seed in range(8):
        picked = balanced(zip(keys, range(4), strict=True), 3, Random(seed))
        assert 3 in picked[:2] and 2 in picked
        assert len({keys[i][:-1] for i in picked}) == 3


def test_cold_movie_and_milestones(monkeypatch):
    monkeypatch.chdir(ROOT)
    summary = load(OUT / "phase3_summary.json")
    proof = summary["verification"]
    path = OUT / "hof_route_best.json"
    script = load(path)
    report = load(OUT / "hof_pyboy.json")
    a, b = opening(script)
    assert script["events"].count(RESET) == 1
    assert sha256(path.read_bytes()).hexdigest() == proof["movie_sha256"]
    assert (
        sha256(BASE.read_bytes()).hexdigest()
        == load(OUT / "discovery_summary.json")["routes"][0]["movie_sha256"]
    )
    assert [len(a), len(b)] == proof["boot_frames"]
    frames = {k: v["frames"] for k, v in summary["phase3"].items()}
    assert len(a) == frames["boot0"]
    assert len(a) + len(b) == report["frames"] == frames["finish"]
    assert len(a) + len(b.rstrip(b"\0")) == frames["last_input"]
    assert frames["finish"] < summary["phase2"]["finish"]["frames"]
    assert summary["route"]["one_tick_earlier"]["credits_mons"] == 0
    checks = proof["checks"]
    assert proof["mismatched_bytes"] == 0 and proof["milestones"] == len(checks)
    for r, c in zip(report["milestones"], checks, strict=True):
        for key in ("label", "frame", "boot"):
            assert r[key] == c[key]
        assert len(c["bus_sha256"]) == len(c["sram_sha256"]) == 64
        if "screenshot" in r:
            with Image.open(r["screenshot"]) as im:
                assert im.size == (160, 144)
    assert (
        checks[-1]["sram_sha256"]
        == checks[-2]["sram_sha256"]
        == report["final_sram_sha256"]
    )
    by_frame = {r["total_frame"]: r for r in report["milestones"]}
    assert [
        by_frame[i]["credits_mons"] for i in summary["route"]["credit_frames"]
    ] == list(range(1, 16))
    assert by_frame[frames["hall"]]["cur_map"] == 0x76
    assert by_frame[frames["flag"]]["hof_flag"] == 1
    assert by_frame[frames["last_input"]]["mask"] == summary["final_button_mask"]
    assert GIF.stat().st_size <= LIMIT
    with Image.open(GIF) as gif:
        assert isinstance(gif, GifImagePlugin.GifImageFile)
        assert gif.is_animated and gif.size[0] * 144 == gif.size[1] * 160
        gif.seek(gif.n_frames - 1)
        with Image.open(report["milestones"][-1]["screenshot"]) as last:
            assert (
                gif.convert("RGB").resize(last.size, Image.Resampling.NEAREST).tobytes()
                == last.convert("RGB").tobytes()
            )


def test_archive_and_accounting(monkeypatch):
    monkeypatch.chdir(ROOT)
    qd = load(OUTPUT)
    result = load(OUT / "phase3_summary.json")
    search = result["search"]
    total = Counter()
    assert set(STAGES) == set(search["work_by_stage"])
    for work in search["work_by_stage"].values():
        total.update(work)
    assert dict(total) == search["guided"]
    for row in qd["modes"]:
        total.update(row["work"])
        assert row["work"]["trajectories"] == qd["lanes"] * row["rounds"]
        assert sum(row["cells_by_map"].values()) == row["unique_states"]
        assert 1 + sum(g["new"] for g in row["generations"]) == row["unique_states"]
        boots = [zlib.decompress(b64decode(s)) for s in row["prefix_zlib_base64"]]
        assert len(boots) == (1 if row["mode"] == "clean" else 2)
        assert list(map(len, boots)) == row["root_lengths"]
        assert set(row["maps"]) == {d["state"]["cur_map"] for d in row["discoveries"]}
        for d in row["discoveries"]:
            assert d["verified"]["frames"] == sum(map(len, boots)) + len(
                expand(d["suffix"])
            )
    assert dict(total) == search["including_unguided"]
    assert total["frames"] + total["setup_frames"] == search["total_ticks_with_setup"]
