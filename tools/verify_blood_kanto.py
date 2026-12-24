"""Check a completed live recording against the root, lineage and frozen student.

This CPU-only checker runs after evaluation. It never steps an emulator. The
test of live play remains the independent Blood recording and WRAM trace.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
from pathlib import Path

import numpy as np
import torch
from distill_blood_kanto import lineage
from eval_blood_kanto import ACTIONS
from PIL import Image
from render_blood_kanto import PALETTE, SIZE, verify

from gbxcule.core.state_io import load_pyboy_state
from gbxcule.rl.blood_kanto_env import ROM_SHA, START_SHA
from gbxcule.rl.blood_kanto_policy import Student
from gbxcule.rl.blood_parcel_eval import START


def digest(file: Path):
    with file.open("rb") as src:
        return hashlib.file_digest(src, "sha256").hexdigest()


def retained_wram(path: Path, node: int) -> str | None:
    """A continued search may have overwritten the slot but kept the lineage."""
    frontier = path / "frontier.pt"
    if not frontier.exists():
        return None
    bank = torch.load(frontier, weights_only=True, map_location="cpu", mmap=True)
    slots = torch.where(bank["ids"] == node)[0]
    if not len(slots):
        return None
    (slot,) = slots.tolist()
    wram = bank["bank"]["ram"][slot, 8192:16384].numpy().tobytes()
    assert len(wram) == 8192
    return hashlib.sha256(wram).hexdigest()


@torch.no_grad()
def check(path: Path, base: Path):
    policy = base / "kanto_policy.pt"
    trace = base / "kanto_eval.trace.json"
    result = json.loads(trace.read_text())
    verify(result)
    rows = result.pop("trace")
    assert result == json.loads((base / "kanto_eval.json").read_text())
    assert result["checkpoint_sha256"] == digest(policy)
    assert result["start_sha256"] == START_SHA == digest(Path(START))
    assert result["rom_sha256"] == ROM_SHA == digest(Path("red.gb"))
    root = load_pyboy_state(START, expected_cart_ram_size=32768)
    assert hashlib.sha256(root.wram).hexdigest() == rows[0]["wram_sha256"]
    state = torch.load(policy, weights_only=True, map_location="cpu")
    assert state["root"] == START_SHA and state["rom"] == ROM_SHA
    assert result["training_node"] == state["node"]
    assert result["steps"] == state["count"]
    assert result["policy"] == "greedy"
    audit = result["comparison"]
    assert audit["exact_observations"] and audit["exact_actions"]
    obs, actions, nodes = lineage(path, state["node"])
    endpoint = retained_wram(path, state["node"])
    if endpoint is not None:
        assert endpoint == rows[-1]["wram_sha256"]
    sidecar = policy.with_suffix(".lineage.pt")
    saved = torch.load(sidecar, weights_only=True, map_location="cpu")
    assert torch.equal(saved["observations"], obs)
    assert torch.equal(saved["actions"], actions)
    assert audit["ancestors"] == saved["ancestors"] == nodes
    assert len(rows) == len(actions) + 1
    assert rows[0]["action"] is None
    assert [r["action"] for r in rows[1:]] == [ACTIONS[i] for i in actions.tolist()]
    recorded = torch.tensor(
        [
            [
                r[k]
                for k in (
                    "map_id",
                    "x",
                    "y",
                    "stage",
                    "mask",
                    "event_bits",
                    "battle",
                    "wins",
                    "trainers",
                    "heals",
                    "kos",
                    "faints",
                    "hof",
                    "hp",
                    "max_hp",
                    "level",
                    "exp",
                )
            ]
            for r in rows
        ]
    )
    expected = obs[
        :, [0, 1, 2, 48, 49, 51, 56, 81, 82, 83, 86, 87, 141, 144, 145, 157, 158]
    ]
    expected[:, :3] = (expected[:, :3] * 255).round()
    assert torch.equal(recorded, expected.long())
    assert result["final"] == {
        k: v for k, v in rows[-1].items() if k != "wram_xor_zlib"
    }
    changed = [
        r
        for i, r in enumerate(rows)
        if not i
        or any(
            r[k] != rows[i - 1][k]
            for k in ("map_id", "mask", "stage", "level", "event_bits")
        )
    ]
    assert len(changed) == len(result["transitions"])
    for row, summary in zip(changed, result["transitions"], strict=True):
        assert summary == {
            k: row[k]
            for k in (
                "step",
                "map_id",
                "x",
                "y",
                "level",
                "badges",
                "stage",
                "event_bits",
                "new_event_ids",
            )
        }
    # Independent CPU evaluation on the observations reached by the chosen path.
    # Batching the feed-forward pieces does not change the recurrent order.
    model = Student().eval()
    model.load_state_dict(state["model"])
    x = model.encode(obs[:-1])
    hidden = torch.zeros(1, x.shape[1])
    history = torch.empty_like(x)
    for i, row in enumerate(x.split(1)):
        hidden = model.memory(row, hidden)
        history[i] = hidden[0]
    logits = model.readout(torch.cat((x, history), 1))
    assert torch.equal(logits.argmax(1), actions.long())
    best = logits.topk(2, dim=1).values
    margin = float((best[:, 0] - best[:, 1]).min())
    frames = base / "kanto_eval.frames.npy"
    images = np.load(frames, mmap_mode="r")
    assert images.shape == (1 + len(actions) * result["samples_per_decision"], 144, 160)
    assert images.dtype == np.uint8 and images.max() <= 3
    return dict(
        node=state["node"],
        ancestors=len(nodes),
        steps=len(actions),
        cpu_greedy_actions_matched=len(actions),
        cpu_min_margin=margin,
        wram_images=len(rows),
        retained_wram_sha256=endpoint,
        map_ids=sorted({r["map_id"] for r in rows}),
        map_changes=sum(
            r["map_id"] != p["map_id"] for r, p in zip(rows[1:], rows[:-1], strict=True)
        ),
        frame_count=len(images),
        sha256={f.name: digest(f) for f in (trace, policy, sidecar, frames)},
    )


def verify_media(base: Path, proof):
    """Decode the movie once and compare the indexed frames with their PNGs."""
    movie = base / "kanto_rl_run.mp4"
    info = json.loads(
        subprocess.check_output(
            [
                "ffprobe",
                "-v",
                "error",
                "-select_streams",
                "v:0",
                "-show_entries",
                "stream=codec_name,width,height,nb_frames,pix_fmt,r_frame_rate,duration",
                "-show_chapters",
                "-of",
                "json",
                str(movie),
            ]
        )
    )
    (video,) = info["streams"]
    assert (video["width"], video["height"]) == SIZE
    assert video["codec_name"] == "h264" and video["pix_fmt"] == "yuv420p"
    assert video["r_frame_rate"] == "30/1"
    assert int(video["nb_frames"]) == proof["frame_count"] + 88
    index = json.loads(movie.with_suffix(".milestones.json").read_text())
    frames = np.load(base / "kanto_eval.frames.npy", mmap_mode="r")
    stride, rest = divmod(len(frames) - 1, proof["steps"])
    assert stride > 0 and not rest
    pictures = {}
    for row in index:
        picture = base / "kanto_milestones" / row["file"]
        assert digest(picture) == row["sha256"]
        tick = row["frame"]
        step = row["step"]
        assert 0 <= step <= proof["steps"] and abs(step - row["event_step"]) <= 5
        assert tick == (step * stride + 29 if step else 0)
        assert row["seconds"] == round(tick / 30, 3)
        # The upper 640 x 576 portion must be the actual PPU capture,
        # with each source pixel replicated in an exact four-by-four block.
        native = PALETTE[frames[step * stride]]
        with Image.open(picture) as image:
            assert image.size == SIZE
            assert np.array_equal(
                np.asarray(image)[:576], native.repeat(4, 0).repeat(4, 1)
            )
        if tick in pictures:
            assert digest(pictures[tick]) == row["sha256"]
        pictures[tick] = picture
    assert all(
        round(float(ch["start_time"]) * 30) in pictures for ch in info["chapters"]
    )
    ticks = sorted(pictures)
    selection = "+".join(f"eq(n\\,{tick})" for tick in ticks)
    cmd = [
        "ffmpeg",
        "-nostdin",
        "-v",
        "error",
        "-xerror",
        "-i",
        str(movie),
        "-map",
        "0:v:0",
        "-vf",
        "select=" + selection,
        "-fps_mode",
        "passthrough",
        "-pix_fmt",
        "rgb24",
        "-f",
        "rawvideo",
        "pipe:1",
    ]
    scores = []
    with subprocess.Popen(cmd, stdout=subprocess.PIPE) as proc:
        assert proc.stdout is not None
        for tick in ticks:
            buf = proc.stdout.read(SIZE[0] * SIZE[1] * 3)
            decoded = np.frombuffer(buf, np.uint8).reshape(SIZE[1], SIZE[0], 3)
            with Image.open(pictures[tick]) as image:
                error = np.square(np.asarray(image, dtype=float) - decoded).mean()
            scores.append(10 * np.log10(255**2 / max(error, 1e-12)))
        assert not proc.stdout.read(1) and proc.wait() == 0
    # H.264 chroma subsampling is lossy. Report the measured match and
    # reject gross mismatches such as a blank or unrelated capture.
    assert min(scores) > 25, pictures[ticks[int(np.argmin(scores))]]
    return dict(
        sha256=digest(movie),
        stream=video,
        chapters=len(info["chapters"]),
        pngs=len(index),
        verified_video_frames=len(pictures),
        min_psnr_db=float(min(scores)),
        mean_psnr_db=float(np.mean(scores)),
        worst_png=pictures[ticks[int(np.argmin(scores))]].name,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    base = Path("target/kanto")
    default_archive = base / ("plateau" if (base / "plateau").is_dir() else "tunnel")
    parser.add_argument("--path", type=Path, default=default_archive)
    parser.add_argument("--base", type=Path, default=Path("target"))
    parser.add_argument(
        "--video", action="store_true", help="Check H.264 and indexed PNGs"
    )
    args = parser.parse_args()
    proof = check(args.path, args.base)
    (args.base / "kanto_proof.json").write_text(json.dumps(proof, indent=2) + "\n")
    print(json.dumps(proof))
    if args.video:
        media = verify_media(args.base, proof)
        (args.base / "kanto_movie_proof.json").write_text(
            json.dumps(media, indent=2) + "\n"
        )
        print(json.dumps(media))
