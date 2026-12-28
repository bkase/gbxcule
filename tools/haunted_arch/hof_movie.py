"""Render the instrumented periodic cold boot without running a host policy."""

from __future__ import annotations

import hashlib
import json
import subprocess
from functools import cache
from pathlib import Path
from typing import NamedTuple

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from .hof_campaign import LEAGUE, OUT, ROM, ROOMS, SHOT, digest

BASE = OUT / "pyboy-periodic-00"
MOVIE = OUT / "haunted_hof_coldboot.mp4"
STILLS = OUT / "milestones"
INDIGO = "#111727"
PANEL = "#1D283D"
MUTED = "#9FADC7"
WHITE = "#F4F8FF"
MINT = "#75F6CB"
GOLD = "#FFD572"
ROSE = "#FF907E"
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
BUTTONS = ("A", "B", "SELECT", "START", "RIGHT", "LEFT", "UP", "DOWN")
MODES = ("GHOST DRIVING (SM83)", "HUMAN SABOTAGE", "SELECT PAUSE")
COLORS = (MINT, ROSE, GOLD)


class Sample(NamedTuple):
    frame: int
    decision: int
    cost: int
    buttons: int
    expert: int
    phase: int
    badges: int
    area: int
    level: int
    teams: int

    @property
    def mode(self) -> int:
        return 2 if self.buttons & 4 else int(bool(self.buttons))


def location(s: Sample) -> str:
    if s.teams == 1 and s.badges == 255:
        return "Hall of Fame     $D5A2 = 1"
    if s.buttons:
        return " + ".join(k for i, k in enumerate(BUTTONS) if s.buttons & (1 << i))
    if s.frame < 60:
        return "Cold boot     /     blank SRAM"
    if s.area == 118:
        return "Hall of Fame"
    if s.area in ROOMS:
        return "Indigo Plateau     /     " + LEAGUE[ROOMS.index(s.area)]
    if s.phase in (8, 9):
        return "Pallet Town"
    if s.phase in (54, 55):
        return "Celadon City"
    if s.phase in (53, 58, 59, 60, 61, 63):
        return "Lavender Town     /     Tower"
    if s.phase >= 170 and s.phase != 172:
        return "Indigo Plateau"
    if s.phase in (100, 101) or s.phase < 38:
        return (
            "Pallet to Pewter",
            "Mt. Moon to Cerulean",
            "Road to Vermilion",
            "Road to Celadon",
            "Celadon City",
        )[min(4, s.badges.bit_count())]
    if s.phase <= 57:
        return "Rocket Hideout"
    for limit, label in (
        (70, "Road to Fuchsia"),
        (78, "Safari Zone"),
        (88, "Road to Saffron"),
        (96, "Saffron City     /     Silph Co."),
        (98, "Saffron City     /     Gym"),
        (110, "Journey to Cinnabar"),
        (118, "Pokémon Mansion"),
        (126, "Cinnabar Island     /     Gym"),
        (129, "Return to Viridian"),
        (131, "Viridian City     /     Gym"),
        (135, "Pokémon League approach"),
    ):
        if s.phase <= limit:
            return label
    return "Victory Road"


@cache
def font(size: int, mono: bool = False):
    name = "DejaVuSansMono-Bold.ttf" if mono else "DejaVuSans-Bold.ttf"
    return ImageFont.truetype(name, size, layout_engine=ImageFont.Layout.BASIC)


@cache
def panel(mode: int, badges: int):
    image = Image.new("RGB", (640, 800), INDIGO)
    draw = ImageDraw.Draw(image)
    tint = COLORS[mode]
    draw.rectangle((0, 0, 639, 4), fill=tint)
    icon = (
        "0011111100",
        "0111111110",
        "1111111111",
        "1100110011",
        "1100110011",
        "1111111111",
        "1111111111",
        "1110110111",
        "0100000010",
    )
    for y, row in enumerate(icon):
        for x, v in enumerate(row):
            if v == "1":
                draw.rectangle(
                    (21 + x * 5, 30 + y * 5, 25 + x * 5, 34 + y * 5), fill=tint
                )
    draw.text(
        (88, 21), "HAUNTED CARTRIDGE  /  TIME-LAPSE", font=font(14, True), fill=MUTED
    )
    draw.text((86, 43), MODES[mode], font=font(24), fill=tint)
    draw.text(
        (615, 20),
        f"BADGES   {badges.bit_count()} / 8",
        font=font(15, True),
        fill=WHITE,
        anchor="rt",
    )
    for i in range(8):
        x = 431 + 25 * i
        color = GOLD if badges & (1 << i) else "#3F4D67"
        draw.polygon(
            [(x, 47), (x + 9, 51), (x + 9, 62), (x, 69), (x - 9, 62), (x - 9, 51)],
            fill=color,
        )
        if badges & (1 << i):
            draw.polygon([(x - 6, 53), (x, 50), (x + 6, 53), (x, 56)], fill="#FFF7CC")
            draw.polygon([(x + 6, 54), (x + 6, 61), (x, 66), (x, 58)], fill="#DB903E")
    draw.rectangle((0, 672, 639, 720), fill=PANEL)
    for x, title in (
        (20, "LAST EXPERT"),
        (186, "ACTIVE M-CYCLES"),
        (426, "SOURCE FRAME"),
    ):
        draw.text((x, 733), title, font=font(14, True), fill=MUTED)
    return image


def annotated(sample: Sample, pixels: bytes, title: str, hall: int):
    s = sample
    image = panel(s.mode, s.badges).copy()
    screen = Image.frombytes("L", (160, 144), pixels)
    image.paste(screen.resize((640, 576), Image.Resampling.NEAREST), (0, 96))
    d = ImageDraw.Draw(image)
    d.text(
        (20, 696),
        title or location(s),
        fill=GOLD if title else WHITE,
        font=font(21),
        anchor="lm",
    )
    if s.level and s.level <= 100:
        d.text(
            (618, 696),
            f"LEAD LV {s.level:02}",
            fill=MUTED,
            font=font(19, True),
            anchor="rm",
        )
    for x, metric in (
        (20, f"#{s.expert:03}" if s.decision else "—"),
        (186, f"{s.cost:,}" if s.decision else "—"),
        (426, f"{s.frame:,}"),
    ):
        d.text((x, 750), metric, font=font(24, True), fill=WHITE)
    d.rectangle((0, 794, 639, 799), fill=PANEL)
    d.rectangle((0, 794, min(639, 639 * s.frame // hall), 799), fill=COLORS[s.mode])
    return image


def chapters(info: dict, samples: list[Sample]):
    """Chapter labels only refer to outcomes already observed in the run."""
    marks = {0: ("cold-boot", "Cold boot     /     blank SRAM")}
    frames = np.array([s.frame for s in samples])

    def mark(t: int, name: str, label: str):
        i = int(np.searchsorted(frames, t))
        assert i < len(samples) and i not in marks
        marks[i] = (name, label)

    for badge, (name, t) in zip(BADGES, info["badge_frames"].items(), strict=True):
        mark(
            t + (66 if name == "Misty" else 32),
            name.lower(),
            f"{name}   /   {badge} Badge",
        )
    for key, title in (
        ("silph_scope", "Silph Scope"),
        ("poke_flute", "Poké Flute"),
        ("strength_and_surf", "Kangaskhan   /   Strength + Surf"),
        ("card_key", "Silph Co.   /   Card Key"),
        ("secret_key", "Cinnabar   /   Secret Key"),
        ("victory_road", "Victory Road"),
        ("full_restore", "Indigo Plateau   /   Full Restore"),
    ):
        lag = 180 if key in ("strength_and_surf", "victory_road") else 0
        mark(info["milestones"][key] + lag, key, title)
    for name, t in info["league"].items():
        lag = {"Lance": 155, "Agatha": 120}.get(name, 66)
        mark(t + lag, name.lower(), name + " defeated")
    for target, name in ((2, "select-pause"), (1, "human-sabotage")):
        i = next(
            i for i, s in enumerate(samples) if s.frame > 90000 and s.mode == target
        )
        marks[i] = (name, location(samples[i]))
    mark(info["hall_frame"], "first-save", "Hall of Fame     $D5A2 = 1")
    mark(info["hall_frame"] + 390, "hall-of-fame", "Hall of Fame     $D5A2 = 1")
    mark(info["hall_frame"] + 910, "kangaskhan", "Hall of Fame     $D5A2 = 1")
    mark(info["hall_frame"] + 1340, "trainer", "Hall of Fame     $D5A2 = 1")
    return marks


def probe(path: Path) -> dict:
    args = ["ffprobe", "-v", "error", "-show_streams", "-of", "json", str(path)]
    streams = json.loads(subprocess.check_output(args))["streams"]
    assert len(streams) == 1
    fields = (
        "codec_name",
        "width",
        "height",
        "pix_fmt",
        "avg_frame_rate",
        "nb_frames",
        "duration",
    )
    stream = {k: streams[0][k] for k in fields}
    assert tuple(stream[k] for k in fields[:5]) == ("h264", 640, 800, "yuv420p", "30/1")
    return stream


def main():
    info = json.loads(BASE.with_suffix(".json").read_text())
    assert info["success"] and info["rom_sha256"] == digest(ROM.read_bytes())
    hall = info["hall_frame"]
    raw = np.memmap(str(BASE.with_suffix(".frames")), np.uint8, mode="r").reshape(
        -1, SHOT.size + 160 * 144
    )
    samples = [Sample(*SHOT.unpack(row[: SHOT.size])) for row in raw]
    assert samples[0].frame == 0 and samples[0].decision == 0
    assert all(a.frame < b.frame for a, b in zip(samples, samples[1:], strict=False))
    assert next(s.frame for s in samples if s.teams and s.badges == 255) == hall
    marks = chapters(info, samples)
    STILLS.mkdir(exist_ok=True)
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
        "640x800",
        "-r",
        "30",
        "-i",
        "-",
        "-an",
        "-c:v",
        "libx264",
        "-preset",
        "veryfast",
        "-threads",
        "4",
        "-crf",
        "18",
        "-pix_fmt",
        "yuv420p",
        "-movflags",
        "+faststart",
        str(MOVIE),
    ]
    count = 0
    stills = []
    modes = [0, 0, 0]
    with subprocess.Popen(args, stdin=subprocess.PIPE) as proc:
        assert proc.stdin
        for i, s in enumerate(samples):
            if s.frame > hall and (
                s.area != 118 or not s.teams or s.frame > hall + 1360
            ):
                break
            if s.frame < hall and s.area == 118 and s.frame % 3:
                continue
            name, label = marks.get(i, ("", ""))
            frame = annotated(s, raw[i, SHOT.size :].tobytes(), label, hall)
            copies = 1
            if name:
                png = STILLS / f"{len(stills):02}-{name}.png"
                frame.save(png)
                stills.append(dict(path=png.name, source=s.frame, movie_frame=count))
                copies = 1 if s.frame == hall else (45 if s.teams else 27)
            pixels = frame.tobytes()
            for _ in range(copies):
                proc.stdin.write(pixels)
            count += copies
            modes[s.mode] += copies
        proc.stdin.close()
        if proc.wait():
            raise RuntimeError("ffmpeg failed")
    assert len(stills) == len(marks)
    stream = probe(MOVIE)
    assert int(stream["nb_frames"]) == count and min(modes) > 0
    with MOVIE.open("rb") as src:
        sha = hashlib.file_digest(src, "sha256").hexdigest()
    summary = dict(
        kind="video",
        rom_sha256=info["rom_sha256"],
        sha256=sha,
        hall_frame=hall,
        stream=stream,
        modes=dict(zip(MODES, modes, strict=True)),
        milestones=stills,
    )
    MOVIE.with_suffix(".json").write_text(json.dumps(summary, indent=2) + "\n")
    print(stream, sha)


if __name__ == "__main__":
    main()
