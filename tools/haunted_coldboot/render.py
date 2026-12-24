"""Render the verified, uncut PyBoy run and its milestone screenshots."""

from __future__ import annotations

import contextlib
import hashlib
import json
import subprocess
from functools import lru_cache
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from . import BUTTONS
from .verify import PROOF, ROM

OUT = Path("target/haunted_coldboot_sabotage.mp4")
STILLS = Path("target/haunted_coldboot_milestones")
# The dialogue and intro transitions below are frame annotations on this
# recording only. Badge changes that depend on game flags come from the trace.
SCREENSHOTS = {
    0: "power_on",
    580: "title",
    784: "option_hijack",
    856: "ghost_recovery",
    1100: "oak_intro",
    2870: "naming",
    3880: "bedroom",
    5200: "oak_stops_you",
    8520: "starter_portrait",
    8940: "starter_pick",
    14800: "rival_win",
    15920: "wrong_door",
    16660: "route_1",
    24250: "parcel_pickup",
    24490: "human_sabotage",
    24600: "mart_recovery",
    25810: "return_hijack",
    29800: "parcel_delivered",
    31420: "pokedex",
    32904: "delivery_confirmed",
}
DARK = "#101821"
WHITE = "#f2f6f8"
MUTED = "#9eaebe"
TEAL = "#5ae9bc"
CORAL = "#ff896e"


@lru_cache
def font(size: int, mono: bool = False):
    name = "UbuntuMono-B.ttf" if mono else "Ubuntu-B.ttf"
    try:
        face = ImageFont.truetype(name, size)
        # Ubuntu 24.04 ships variable fonts at the static weight paths.
        with contextlib.suppress(OSError, ValueError):
            face.set_variation_by_name("Bold")
        return face
    except OSError:
        return ImageFont.truetype(
            "DejaVuSansMono-Bold.ttf" if mono else "DejaVuSans-Bold.ttf", size - 2
        )


def badge(draw: ImageDraw.ImageDraw, human: bool):
    icon = (
        (
            "00011000",
            "00011000",
            "00011000",
            "11111111",
            "11111111",
            "00011000",
            "00011000",
            "00011000",
        )
        if human
        else (
            "00111100",
            "01111110",
            "11111111",
            "11011011",
            "11011011",
            "11111111",
            "11111111",
            "10100101",
        )
    )
    for i, line in enumerate(icon):
        for j, p in enumerate(line):
            if p == "1":
                x, y = 23 + 4 * j, 15 + 4 * i
                draw.rectangle((x, y, x + 3, y + 3), DARK)


@lru_cache(maxsize=4)
def hud(
    key: int,
    n: int,
    act: int,
    expert: int,
    hits: int,
    cost: int,
    stage: int,
    event: str,
    total: int,
):
    color = CORAL if key else TEAL
    img = Image.new("RGB", (640, 224), DARK)
    d = ImageDraw.Draw(img)
    d.rectangle((0, 0, 639, 61), color)
    badge(d, bool(key))
    title = "HUMAN SABOTAGE (OVERRIDE)" if key else "GHOST DRIVING (SM83)"
    d.text((70, 30), title, DARK, font(24), anchor="lm")
    d.rounded_rectangle((489, 11, 617, 50), 7, DARK)
    if key:
        action = BUTTONS[key].upper()
    else:
        action = "LAST " + (BUTTONS[act].upper() or "NONE") if n else "BOOT"
    d.text((553, 30), action, color, font(21, True), anchor="mm")
    for x, label, value in (
        (23, "EXPERT", f"#{expert}" if n else "—"),
        (133, "M-CYCLES / DECISION", f"{cost:,}" if n else "—"),
        (356, "DECISION", f"#{n:,}"),
        (505, "SABOTAGE", str(hits)),
    ):
        d.text((x, 84), label, MUTED, font(15), anchor="lm")
        d.text((x, 114), value, WHITE, font(34, True), anchor="lm")
    for i in range(total):
        x = 23 + int(i * 599 / total)
        d.rectangle(
            (x, 143, x + 599 // total - 5, 147), color if i <= stage else "#324251"
        )
    d.text((23, 174), event, WHITE, font(25), anchor="lm")
    d.text(
        (23, 204),
        "COLD BOOT   /   PYBOY DMG   /   SCRIPTED JOYP OVERRIDES",
        MUTED,
        font(16, True),
        anchor="lm",
    )
    return img


def render():
    proof = json.loads((PROOF / "pyboy-ff-sabotage.json").read_text())
    assert hashlib.sha256(ROM.read_bytes()).hexdigest() == proof["rom_sha256"]
    marks = proof["milestones"]
    stages = {
        0: "Power on",
        538: "Title screen",
        720: "New game",
        756: "Options takeover",
        852: "New game recovered",
        950: "Professor Oak",
        2000: "Name selection",
        3780: "Red’s bedroom",
        marks["house"]: "Downstairs",
        marks["pallet"]: "Pallet Town",
        5140: "Oak stops you",
        marks["lab"]: "Oak’s Lab",
        8410: "Choose a starter",
        marks["starter"]: "Starter picked",
        marks["rival"]: "Rival battle",
        14740: "Rival win",
        marks["route"]: "Route 1",
        marks["city"]: "Viridian City",
        marks["mart"]: "Viridian Mart",
        24180: "Parcel acquired",
        marks["return"]: "Return to Pallet Town",
        marks["back_in_lab"]: "Back in Oak’s Lab",
        29720: "Parcel delivered!",
        31360: "Pokédex received",
        marks["delivered"]: "Parcel delivered!    D74E = 03",
    }
    with (PROOF / "screen.gray").open("rb") as stream:
        assert (
            hashlib.file_digest(stream, "sha256").hexdigest() == proof["screen_sha256"]
        )
    assert (
        hashlib.sha256((PROOF / "frames.npy").read_bytes()).hexdigest()
        == proof["frames_sha256"]
    )
    rows = np.load(PROOF / "frames.npy")
    assert len(rows) == proof["screen_frames"] and rows[-1, 0] == marks[
        "delivered"
    ] == max(SCREENSHOTS)
    assert rows[-1, 2] == proof["exact_decisions"] and rows[-1, 5] == proof["bursts"]
    assert np.array_equal(rows[:, 0], np.arange(0, proof["frames"], 2))
    screen = np.memmap(
        PROOF / "screen.gray", np.uint8, mode="r", shape=(len(rows), 144, 160)
    )
    STILLS.mkdir(exist_ok=True)
    cmd = [
        "ffmpeg",
        "-v",
        "error",
        "-y",
        "-f",
        "rawvideo",
        "-pixel_format",
        "rgb24",
        "-video_size",
        "640x800",
        "-framerate",
        "30",
        "-i",
        "pipe:0",
        "-an",
        "-c:v",
        "libx264",
        "-preset",
        "veryfast",
        "-threads",
        "4",
        "-crf",
        "15",
        "-pix_fmt",
        "yuv420p",
        "-movflags",
        "+faststart",
        str(OUT),
    ]
    frame = Image.new("RGB", (640, 800))
    hold = 60
    with subprocess.Popen(cmd, stdin=subprocess.PIPE) as ff:
        assert ff.stdin
        for i, row in enumerate(rows):
            f, key, n, act, expert, hits, cost, *_ = map(int, row)
            stage = sum(f >= t for t in stages) - 1
            event = list(stages.values())[stage]
            frame.paste(
                Image.fromarray(screen[i]).resize((640, 576), Image.Resampling.NEAREST),
                (0, 0),
            )
            frame.paste(
                hud(key, n, act, expert, hits, cost, stage, event, len(stages)),
                (0, 576),
            )
            ImageDraw.Draw(frame).text(
                (617, 750), f"F {f:05d}", MUTED, font(21, True), anchor="rm"
            )
            if f in SCREENSHOTS:
                frame.save(STILLS / (SCREENSHOTS[f] + ".png"))
            ff.stdin.write(frame.tobytes())
        # Two-second hold of the last, flag-confirmed frame.
        for _ in range(hold):
            ff.stdin.write(frame.tobytes())
        ff.stdin.close()
        if ff.wait():
            raise subprocess.CalledProcessError(ff.returncode, cmd)
    info = json.loads(
        subprocess.check_output(
            [
                "ffprobe",
                "-v",
                "error",
                "-count_frames",
                "-select_streams",
                "v:0",
                "-show_entries",
                "stream=codec_name,width,height,pix_fmt,avg_frame_rate,nb_read_frames,duration",
                "-of",
                "json",
                str(OUT),
            ]
        )
    )
    s = info["streams"][0]
    assert (
        s["codec_name"],
        s["width"],
        s["height"],
        s["pix_fmt"],
        s["avg_frame_rate"],
    ) == ("h264", 640, 800, "yuv420p", "30/1")
    assert int(s["nb_read_frames"]) == len(rows) + hold
    OUT.with_suffix(".ffprobe.json").write_text(json.dumps(info, indent=2) + "\n")
    print(info)


if __name__ == "__main__":
    render()
