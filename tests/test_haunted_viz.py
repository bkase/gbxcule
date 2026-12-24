"""CPU-only, including real SM83 execution when the supplied dump is available."""

from __future__ import annotations

import json
import shutil
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from gbxcule.rl.haunted_verify import boot
from tools.haunted_viz import build_report as report
from tools.haunted_viz import render_ghost_mosaic as mosaic
from tools.haunted_viz import render_kanto_trails as trails
from tools.haunted_viz.capture import (
    SEEDS,
    SELECT,
    capture,
    compile_cart,
    play,
    schedule,
)
from tools.haunted_viz.kanto import LCD, Kanto, tiles
from tools.haunted_viz.media import AMBER, encode
from tools.haunted_viz.traces import generations, read

requires_red = pytest.mark.skipif(
    not Path("red.gb").is_file(), reason="requires the local US Red dump"
)


def test_manual_takeovers():
    schedules = {schedule(seed, 44000) for seed in SEEDS}
    assert len(schedules) == 16
    for keys in schedules:
        mask = np.frombuffer(keys, np.uint8)
        assert np.count_nonzero((mask[1:] > 0) & (mask[:-1] == 0)) == 8
        assert SELECT in mask  # Neutral pause
        assert np.any((mask & SELECT > 0) & (mask != SELECT))  # Full manual control
        assert np.any((mask & SELECT == 0) & (mask != 0))  # Ordinary sabotage


@requires_red
def test_coldboot_mosaic(tmp_path: Path):
    run = capture(tmp_path, frames=841, jobs=4, stride=64)
    assert run["rom_sha256"] == (
        "4a94dcf1f1b2a4d7b74ad6a2807e2dd65efdcbbcb464eaa49c80e4d8937a8349"
    )
    assert all(lane["decisions"] > 0 and not lane["finished"] for lane in run["lanes"])
    assert run["lanes"][0]["select_polls"] > 0
    assert compile_cart(rom=tmp_path / "haunted.gb").seed == 2
    with pytest.raises(ValueError, match="differs"):
        compile_cart(rom=tmp_path / "capture.json")
    movie = mosaic.Mosaic(tmp_path)
    assert movie.rows[0]["mask"][768] & SELECT
    assert read(tmp_path)[0].mode[768] == 2
    assert read(tmp_path / "lane00.npz")[0].mode[768] == 2
    frame = movie.draw(768)
    assert frame.size == mosaic.SIZE
    assert frame.getpixel((36, 131)) == tuple(bytes.fromhex(AMBER[1:]))
    palette = np.array(mosaic.PALETTE, np.uint8).reshape(256, 3)
    actual = np.asarray(frame)[148:436, 38:358]
    expected = palette[movie.screens[0][12]].repeat(2, axis=0).repeat(2, axis=1)
    np.testing.assert_array_equal(actual, expected)
    assert sum(1 for _ in movie.frames()) == 15
    for key in ("sabotage", "delivery"):
        with Image.open(tmp_path / f"mosaic_{key}.png") as saved:
            assert saved.size == movie.draw(0).size


@requires_red
def test_atlas_matches_game_vram():
    atlas = Kanto()
    assert len(atlas.origins) == 36
    assert atlas.world().size == (5440, 5760)
    game = boot(compile_cart().build.rom, "ff")
    # Stationary camera samples from three different maps in the actual film.
    views = {4800: 0, 18070: 12, 19000: 1}
    try:
        for f, _ in play(game, schedule(3, 19001)):
            if f not in views:
                continue
            mem = game.memory
            m, y, x = mem[0xD35E], mem[0xD361], mem[0xD362]
            assert m == views[f]
            vram = np.array(mem[0x9800:0x9C00]).reshape(32, 32)
            scroll = -(mem[0xFF42] // 8), -(mem[0xFF43] // 8)
            screen = np.roll(vram, scroll, axis=(0, 1))[:18, :20]
            top, left = 2 * y - 8, 2 * x - 8
            ids = atlas.tile_ids(m)[top : top + 18, left : left + 20]
            np.testing.assert_array_equal(ids, screen)
            # Signed tile addressing in LCDC. Animated water/flowers can be
            # on a different frame to the ROM even when their IDs match.
            gfx = tiles(bytes(mem[0x9000:0x9800]) + bytes(mem[0x8800:0x9000]))
            live = LCD[gfx[screen]]
            pixels = np.asarray(atlas.image(m))
            cells = pixels.reshape(pixels.shape[0] // 8, 8, -1, 8, 3)
            static = cells.transpose(0, 2, 1, 3, 4)[top : top + 18, left : left + 20]
            use = (ids != 3) & (ids != 20)
            np.testing.assert_array_equal(static[use], live[use])
    finally:
        game.stop(save=False)


def trace_file(tmp_path: Path) -> Path:
    path = tmp_path / "training.npz"
    np.savez(
        path,
        map_id=np.full((6, 2), 12),
        x=np.array([8, 8, 7, 6, 7, 8]),
        y=12,
        sabotage=[0, 1, 1, 0, 0, 0],
        paused=[0, 0, 0, 0, 0, 0],
        generation=3,
    )
    return path


def test_training_formats_and_snapback(tmp_path: Path):
    path = tmp_path / "sample.json"
    path.write_text(
        json.dumps({"trace": [dict(step=0, map_id=0, x=3, y=5, mask=4, generation=1)]})
    )
    runs = generations([trace_file(tmp_path), path])
    assert list(runs) == [1, 3]
    assert runs[1][0].mode.tolist() == [0]  # Kanto's badge mask is not SELECT
    assert len(runs[3]) == 2
    track = runs[3][0]
    assert trails.snapback(track) == (1, 3, 5)
    track.maps[4] = 1
    assert trails.snapback(track) is None
    assert (3, 4) not in list(trails.segments(track, 5, 0))
    path.write_text(
        json.dumps(
            dict(
                training_node=10,
                trace=[
                    dict(step=0, map_id=65, x=1, y=2, badges=1),
                    dict(step=1, map_id=65, x=1, y=2, badges=2),
                ],
            )
        )
    )
    actor = read(path)[0]
    assert actor.node == 10
    assert actor.badges is not None and actor.badges.tolist() == [1, 2]
    path.write_text('{"frame":[4,4],"map_id":[0,0],"x":[0,0],"y":[1,1]}')
    with pytest.raises(ValueError, match="increase"):
        read(path)


@requires_red
def test_render_and_probe_training_trails(tmp_path: Path):
    view = trails.Trails(read(trace_file(tmp_path)), training=True)
    assert view.point(view.focus, 0) == (192 + 16 * 8 + 8, 716 + 16 * 12 + 8)
    assert list(view.times(1)) == list(range(6))
    a, b = view.draw(2), view.draw(5)
    assert a.size == b.size == trails.SIZE
    assert not np.array_equal(np.asarray(a), np.asarray(b))
    if shutil.which("ffmpeg") and shutil.which("ffprobe"):
        result = encode(tmp_path / "trails.mp4", [a, b], trails.SIZE, hold=0)
        assert result["nb_read_frames"] == "2"
        assert result["codec_name"] == "h264"


def test_offline_report_and_incremental_logs(tmp_path: Path):
    payload = dict(name="</script>", wave="W1", success=False, metrics={"sps": 0})
    log = tmp_path / "experiment.jsonl"
    log.write_text(json.dumps(payload) + '\n{"partial":')
    path = tmp_path / "studio.html"
    with pytest.warns(UserWarning, match="incomplete line"):
        data = report.build(path, tmp_path, traces=[trace_file(tmp_path)])
    source = path.read_text()
    assert "<script src=" not in source
    assert source.count(report.OPEN) == 1
    stored = json.loads(source.split(report.OPEN)[1].split(report.CLOSE)[0])
    assert stored == json.loads(json.dumps(data))
    assert data["rows"][0]["name"] == payload["name"]
    assert data["rows"][0]["status"] == "Failed"
    assert data["rows"][0]["values"]["metrics.sps"] == 0
    assert set(report_group["group"] for report_group in data["rows"]) >= {
        "H1",
        "H2",
        "H3",
        "H4",
        "PTX",
        "Native PPO",
        "Kanto",
    }
    assert data["charts"]["alias"] == [9152, 7240, 248]
    assert [32768, 134375, 140403, 3225003, 3369667] in data["charts"]["speed"]["fresh"]
    assert len(data["imported"][0]["swarm"]) == 2
    assert data["reference"]["marks"]["Hall of Fame"] == 91232
    assert [(run["node"], run["badges"], run["end"]) for run in data["history"]] == [
        (89537, 2, 13264),
        (206785, 3, 29056),
        (273665, 4, 40240),
    ]
    archive = data["archive"]
    assert archive["event"] == [16623, 16718, 16827]
    assert archive["counts"] == [4547, 7241, 4879]
    assert archive["mean"] == 94233
    assert len(archive["swarm"]) == len(SEEDS)
    assert all(lane["milestones"]["delivered"] for lane in archive["swarm"])
    assert len(archive["origins"]) == 36
    assert all(url.startswith("data:video/mp4;") for url in archive["clips"])
    log.write_text("invalid\n")
    with pytest.raises(ValueError, match="Invalid JSON"):
        report.build(path, tmp_path)
