"""Render only frames sampled during the checked PyBoy cold boot. No emulation."""

import argparse
import json
import subprocess
from functools import lru_cache
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from . import HERE, ROOT
from .native import CAPTURE_STRIDE, LEAGUE

VIDEO = Path("target/haunted_neural_hof.mp4")
STILLS = Path("target/haunted_neural_milestones")
WIDTH, HEIGHT = 1024, 576
INK, TEXT, MUTED, LINE = "#101925", "#f3f7fc", "#a4b6c7", "#2b3a4d"
AQUA, GOLD, CORAL = "#5be7ca", "#ffcf65", "#ff947b"
KEYS = (
    "Wait",
    "A",
    "B",
    "Start",
    "Up",
    "Down",
    "Left",
    "Right",
    "SELECT",
    "SELECT + Right",
)
GYMS = ("Brock", "Misty", "Surge", "Erika", "Koga", "Sabrina", "Blaine", "Giovanni")
BADGES = (
    "Boulder",
    "Cascade",
    "Thunder",
    "Rainbow",
    "Soul",
    "Marsh",
    "Volcano",
    "Earth",
)


def chapters(events):
    for i, gym in enumerate(GYMS):
        yield (
            events[gym.lower()],
            f"Badge {i + 1}  /  {BADGES[i]}",
            f"{i + 1:02}_{gym.lower()}",
        )
    yield events["victory_road"], "Victory Road", "09_victory_road"
    yield events["strength_2f"], "Strength on 2F", "10_victory_2f"
    yield events["strength_3f"], "Strength on 3F", "11_victory_3f"
    yield events["lobby"], "Indigo Plateau", "12_indigo_plateau"
    for i, label in enumerate(LEAGUE.values(), 13):
        yield events[label + "_victory"], label.title() + " defeated", f"{i:02}_{label}"
    yield events["hall_room"], "Professor Oak", "18_oak"
    yield events["hall_of_fame"], "Hall of Fame", "19_hall_of_fame"


def edit_list(keys, events):
    """Return raw frame numbers in presentation order, including every interruption."""
    stride = CAPTURE_STRIDE
    choose = np.zeros((len(keys) + stride - 1) // stride, dtype=bool)

    def keep(left, right, step):
        choose[max(0, left) // stride : right // stride : step] = True

    keep(0, len(keys), 40)
    keep(0, 720, 2)
    for first in np.flatnonzero((keys != 0) & (keys != np.roll(keys, 1))):
        keep(int(first) - 30, int(first) + 174, 3)
    for frame, _, _ in chapters(events):
        keep(frame - 570, frame + 330, 1)
    for label in LEAGUE.values():
        keep(events[label + "_battle"], events[label + "_victory"], 8)
    keep(events["champion_victory"], len(keys), 1)
    frames = stride * np.flatnonzero(choose)
    # Leave time to read the in-game trainer card at the end.
    return np.r_[frames, np.repeat(frames[-1], 60)]


@lru_cache(None)
def font(size, mono):
    family = "DejaVuSansMono" if mono else "DejaVuSans"
    return ImageFont.truetype(
        f"{family}-Bold.ttf", size, layout_engine=ImageFont.Layout.BASIC
    )


class Film:
    def __init__(self, name):
        with np.load(HERE / "traces" / f"{name}.npz") as trace:
            self.z = dict(trace)
        self.events = json.loads(str(self.z["milestones"]))
        self.keys = self.z["inputs"]
        assert str(self.z["backend"]) == "pyboy" and str(self.z["fill"]) == "ff"
        assert len(self.z["frame"]) == len(self.z["cycles"]) == int(self.z["verified"])
        assert self.z["party"][-1, -1] == 1 and self.z["area"][-1] == 118
        self.raw = np.memmap(ROOT / f"{name}.gray", "u1", "r").reshape(-1, 144, 160)
        assert len(self.raw) == (len(self.keys) + CAPTURE_STRIDE - 1) // CAPTURE_STRIDE
        self.chapters = list(chapters(self.events))
        self.timeline = edit_list(self.keys, self.events)

    def picture(self, f):
        z = self.z
        i = int(np.searchsorted(z["frame"], f, side="right")) - 1
        key = self.keys[f]
        accent = GOLD if key >= 8 else CORAL if key else AQUA
        image = Image.new("RGB", (WIDTH, HEIGHT), INK)
        raw = Image.fromarray(self.raw[f // CAPTURE_STRIDE])
        image.paste(raw.resize((640, HEIGHT), Image.Resampling.NEAREST), (0, 0))
        pen = ImageDraw.Draw(image)

        def text(x, y, value, size, color=TEXT, mono=False, right=False):
            pen.text(
                (x, y),
                value,
                color,
                font=font(size, mono),
                anchor="rm" if right else "lm",
            )

        def row(y, label, value):
            text(666, y, label, 17, MUTED)
            text(996, y, value, 21, TEXT, True, True)

        text(666, 40, "NEURAL RED", 30)
        text(996, 40, "C.1", 20, AQUA, True, True)
        text(666, 75, "PYBOY   /   COLD BOOT   /   FF SRAM", 15, MUTED, True)
        text(
            666,
            124,
            "Takeover" if key >= 8 else "Sabotage" if key else "Neural policy",
            20,
            accent,
        )
        text(
            996,
            124,
            KEYS[key or (z["action"][i] if i >= 0 else 0)],
            18,
            accent,
            True,
            True,
        )
        pen.rectangle((640, 103, 646, 145), accent)
        for y in (160, 335):
            pen.line((666, y, 996, y), fill=LINE, width=2)
        row(189, "Game frame", f"{f:,}")
        row(226, "Last expert", f"#{z['expert'][i]}" if i >= 0 else "—")
        for n, label in enumerate(("Active M-cycles", "Full M-cycles")):
            row(263 + 37 * n, label, f"{z['cycles'][i, n]:,}" if i >= 0 else "—")

        medals = int(z["badges"][i]) if i >= 0 else 0
        row(362, "Badges", f"{medals.bit_count()} / 8")
        for j in range(8):
            x = 666 + 42 * j
            on = bool(medals & (1 << j))
            pen.rounded_rectangle((x, 386, x + 35, 418), 4, GOLD if on else LINE)
            text(x + 12, 402, str(j + 1), 18, INK if on else MUTED, True)
        level = z["level"][i] if i >= 0 else 0
        row(450, "Lead level", str(level) if level else "—")
        current = (
            f"Road to {GYMS[medals.bit_count()]}"
            if medals != 255
            else "All badges earned"
        )
        event = None
        for start, label, _ in self.chapters:
            if f >= start:
                if start >= self.events["victory_road"]:
                    current = label
                if f - start < 540 or start == self.events["hall_of_fame"]:
                    event = label
        if i >= 0 and int(z["area"][i]) in LEAGUE and int(z["battle"][i]) == 2:
            current = LEAGUE[int(z["area"][i])].title() + " battle"
        if (
            self.events["lobby"] < f < self.events["lorelei_victory"]
            and current == "Indigo Plateau"
        ):
            current = "League challenge"
        text(666, 506, event or current, 24, GOLD if event else TEXT)
        caption = (
            "MAP 118  /  $D5A2 = 1"
            if f >= self.events["hall_of_fame"]
            else "HOLD22   /   SCREEN INPUT ONLY"
        )
        text(666, 541, caption, 15, MUTED, True)
        pen.rectangle((640, 569, 1023, 575), LINE)
        pen.rectangle((640, 569, 640 + int(f * 383 / len(self.keys)), 575), AQUA)
        return image

    def stills(self):
        STILLS.mkdir(exist_ok=True, parents=True)
        # Offsets into the verified capture bypass fades and partially drawn text.
        offsets = (
            7,
            14,
            14,
            0,
            14,
            14,
            22,
            44,
            7,
            22,
            14,
            44,
            25,
            20,
            20,
            38,
            28,
            60,
            66,
        )
        for (frame, _, label), offset in zip(self.chapters, offsets, strict=True):
            sample = self.timeline[
                np.searchsorted(self.timeline, frame + offset * CAPTURE_STRIDE)
            ]
            self.picture(int(sample)).save(STILLS / f"{label}.png")

    def encode(self):
        args = [
            "ffmpeg",
            "-loglevel",
            "error",
            "-y",
            "-f",
            "rawvideo",
            "-pix_fmt",
            "rgb24",
            "-s",
            f"{WIDTH}x{HEIGHT}",
            "-r",
            "30",
            "-i",
            "-",
            "-an",
            "-vcodec",
            "libx264",
            "-crf",
            "16",
            "-preset",
            "veryfast",
            "-threads",
            "5",
            "-pix_fmt",
            "yuv420p",
            "-movflags",
            "+faststart",
            str(VIDEO),
        ]
        with subprocess.Popen(args, stdin=subprocess.PIPE) as process:
            assert process.stdin is not None
            for j, sample in enumerate(self.timeline):
                if j % 2000 == 0:
                    print(j, len(self.timeline), int(sample), flush=True)
                process.stdin.write(self.picture(int(sample)).tobytes())
            process.stdin.close()
            if process.wait():
                raise RuntimeError("FFmpeg failed")
        probe = subprocess.check_output(
            ["ffprobe", "-v", "error", "-show_streams", "-of", "json", str(VIDEO)]
        )
        (stream,) = json.loads(probe)["streams"]
        assert stream["codec_name"] == "h264" and stream["pix_fmt"] == "yuv420p"
        assert stream["avg_frame_rate"] == "30/1"
        assert int(stream["nb_frames"]) == len(self.timeline)
        print(VIDEO, stream["duration"], len(self.timeline))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--name", default="hofP_hold22")
    parser.add_argument("--stills", action="store_true")
    args = parser.parse_args()
    film = Film(args.name)
    film.stills()
    if not args.stills:
        film.encode()
