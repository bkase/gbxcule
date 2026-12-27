"""Capture a silent nearest-neighbor GIF directly from the PyBoy cold boot."""

import argparse
import os
import sys
from pathlib import Path

from PIL import GifImagePlugin, Image, ImageSequence

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from tools.alphaglitch.search import OUT, load
from tools.alphaglitch.verify_pyboy import replay

GIF = OUT / "best_speedrun.gif"
LIMIT = 4 * 1024 * 1024
PAUSES = {
    "title": 800,
    "erase": 420,
    "oak-intro": 320,
    "player": 350,
    "rival": 350,
    "bedroom": 750,
    "save-menu": 900,
    "reboot-title": 550,
    "continue": 750,
    "expanded-party": 500,
    "party-switch": 750,
    "item-select": 520,
    "warp-set": 620,
    "door": 400,
    "oak-walk": 930,
    "oak-ceremony": 1000,
    "hall-text": 1300,
    "start-menu": 600,
    "trainer-card": 520,
    "last-input": 500,
    "credits-title": 800,
    "director": 480,
    "the-end": 2000,
}


def render(path):
    if os.environ.get("CUDA_VISIBLE_DEVICES") != "":
        raise RuntimeError("Render CPU-only outside the CUDA lock")
    script = load(path)
    marks = {v: int(f) for f, v in script["milestones"].items()}
    pauses = {marks[k]: v for k, v in PAUSES.items()}
    cut = marks["save-cut"]
    # Play the walk and menu changes more slowly than the intros or credits.
    # Insert every hold at its actual source tick, in chronological order.
    sample = {0: 100}
    for start, end, stride in [
        (1, marks["bedroom"], 10),
        (marks["bedroom"], cut, 4),
        (cut, marks["continue"], 10),
        (marks["continue"], marks["oak-walk"], 4),
        (marks["oak-walk"], marks["credits-title"], 7),
        (marks["credits-title"], marks["final"], 13),
    ]:
        for f in range(start, end, stride):
            sample[f] = 60
    for frame, ms in pauses.items():
        sample[frame] = sample.get(frame, 0) + ms
    sample[cut] = 150
    sample[marks["final"]] = 300
    palette = [c for c in (0, 85, 153, 255) for _ in range(3)]
    table = [min(range(4), key=lambda j: abs(i - palette[3 * j])) for i in range(256)]
    frames = []
    durations = []

    def collect(p, boot, f, mask, label):
        total = f + cut * boot
        if total not in sample or (not f and boot):
            return
        frame = p.screen.image.convert("L").point(table, mode="P")
        frame.putpalette(palette)
        frames.append(frame)
        durations.append(sample[total])

    report = replay(script, on_frame=collect, render_frame=sample.__contains__)
    assert len(frames) == len(sample) and report["frames"] == marks["final"]
    for scale in (3, 2, 1):
        enlarged = [
            frame.resize((160 * scale, 144 * scale), Image.Resampling.NEAREST)
            for frame in frames
        ]
        enlarged[0].save(
            GIF,
            save_all=True,
            append_images=enlarged[1:],
            duration=durations,
            loop=0,
            optimize=True,
            disposal=1,
        )
        if GIF.stat().st_size <= LIMIT:
            break
    assert GIF.stat().st_size <= LIMIT
    with Image.open(GIF) as gif:
        assert isinstance(gif, GifImagePlugin.GifImageFile)
        duration = sum(frame.info["duration"] for frame in ImageSequence.Iterator(gif))
        assert duration == sum(durations)
        last = frames[-1].resize(gif.size, Image.Resampling.NEAREST)
        assert gif.convert("RGB").tobytes() == last.convert("RGB").tobytes()
        print(
            GIF,
            gif.size,
            gif.n_frames,
            duration / 1000,
            "s",
            GIF.stat().st_size,
            "bytes",
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "movie", type=Path, nargs="?", default=OUT / "hof_route_best.json"
    )
    render(parser.parse_args().movie)
