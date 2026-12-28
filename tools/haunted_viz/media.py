"""Shared art direction and software-only H.264 encoding."""

from __future__ import annotations

import json
import subprocess
from collections.abc import Iterable
from functools import lru_cache
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

INK = "#080f18"
PANEL = "#101e2d"
LINE = "#26384a"
WHITE = "#eef5f8"
MUTED = "#9bafc3"
MINT = "#55edbe"
CORAL = "#ff746f"
AMBER = "#ffa638"
GOLD = "#ffe27a"
SKY = "#75bbff"
FPS = 30


@lru_cache
def font(size: int, mono: bool = True):
    return ImageFont.truetype(
        "DejaVuSansMono-Bold.ttf" if mono else "DejaVuSans-Bold.ttf", size
    )


def label(
    draw: ImageDraw.ImageDraw,
    x: int,
    y: int,
    s: str,
    color: str = MUTED,
    size: int = 16,
    mono: bool = True,
    anchor: str = "lm",
):
    draw.text((x, y), s, anchor=anchor, fill=color, font=font(size, mono))


@lru_cache
def ghost(color: str = MINT, scale: int = 4):
    icon = Image.new("RGBA", (12, 12))
    for y, line in enumerate(
        (
            "....####....",
            "..########..",
            ".##########.",
            ".##########.",
            "###..###..##",
            "###..###..##",
            "############",
            "############",
            "############",
            "############",
            "###.####.###",
            "#....##....#",
        )
    ):
        for x, ch in enumerate(line):
            icon.putpixel(
                (x, y), (0, 0, 0, 0) if ch == "." else (*bytes.fromhex(color[1:]), 255)
            )
    return icon.resize((12 * scale, 12 * scale), Image.Resampling.NEAREST)


def encode(
    path: Path,
    frames: Iterable[Image.Image],
    size: tuple[int, int],
    hold: int = 2 * FPS,
) -> dict:
    """Reject incomplete movies, including a cleanly truncated pipe."""
    path.parent.mkdir(parents=True, exist_ok=True)
    w, h = size
    command = [
        "ffmpeg",
        "-v",
        "error",
        "-nostdin",
        "-y",
        "-f",
        "rawvideo",
        "-pix_fmt",
        "rgb24",
        "-s",
        f"{w}x{h}",
        "-r",
        str(FPS),
        "-i",
        "pipe:0",
        "-an",
        "-c:v",
        "libx264",
        "-crf",
        "15",
        "-threads",
        "4",
        "-preset",
        "veryfast",
        "-pix_fmt",
        "yuv420p",
        "-movflags",
        "+faststart",
        str(path),
    ]
    n = 0
    with subprocess.Popen(command, stdin=subprocess.PIPE) as proc:
        assert proc.stdin
        packet = b""
        for frame in frames:
            if frame.size != size or frame.mode != "RGB":
                raise ValueError("Inconsistent video frame")
            packet = frame.tobytes()
            proc.stdin.write(packet)
            n += 1
        if not n:
            raise ValueError("Empty recording")
        for _ in range(hold):
            proc.stdin.write(packet)
        proc.stdin.close()
        if proc.wait():
            raise subprocess.CalledProcessError(proc.returncode, command)
    info = json.loads(
        subprocess.check_output(
            [
                "ffprobe",
                "-v",
                "error",
                "-threads",
                "2",
                "-count_frames",
                "-select_streams",
                "v:0",
                "-show_entries",
                "stream=codec_name,width,height,pix_fmt,avg_frame_rate,"
                "nb_read_frames,duration",
                "-of",
                "json",
                str(path),
            ]
        )
    )["streams"][0]
    expected = dict(
        width=w,
        height=h,
        codec_name="h264",
        avg_frame_rate=f"{FPS}/1",
        pix_fmt="yuv420p",
        nb_read_frames=str(n + hold),
    )
    if not expected.items() <= info.items():
        raise RuntimeError(f"Incomplete movie: {info}")
    path.with_suffix(".ffprobe.json").write_text(json.dumps(info, indent=2) + "\n")
    print(path, info, flush=True)
    return info
