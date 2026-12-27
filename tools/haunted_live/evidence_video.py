"""Render and audit a continuous Blood replay. See KANTO.md for the raw format."""

import argparse
import json
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from PIL import Image

from tools.haunted_live import evidence_capture as cap
from tools.haunted_live.evidence_panel import LCD, LEFT, OLIVE, TOP, VIDEO, Panel
from tools.haunted_live.evidence_timeline import FPS, GYM_TEXT, WIN_TEXT, timeline

MOVIE = "haunted-live-hof-evidence.mp4"
SHEET = "hof-contact-sheet.png"
EDIT = "hof-evidence.frames.csv"
QC = "hof-evidence-qc.json"
FONTS = cap.HOF.parents[1] / "film/fonts"
FFMPEG = ["ffmpeg", "-hide_banner", "-loglevel", "error", "-xerror", "-nostdin"]


class Footage:
    """Resolve every displayed frame exactly, with no interpolation or seeking."""

    def __init__(self, directory: Path) -> None:
        self.manifest = cap.inputs(directory)
        report = json.loads((directory / cap.REPORT).read_text())
        if report["manifest_sha256"] != cap.MANIFEST_SHA:
            raise ValueError("wrong capture manifest")
        for name in (cap.INDEX, cap.TELEMETRY, cap.GRAY):
            if cap.digest(directory / name) != report["sha256"][name]:
                raise ValueError(f"changed capture file {name}")
        self.ticks = timeline(
            {k: v["frame"] for k, v in self.manifest["milestones"].items()}
        )
        index = np.load(directory / cap.INDEX)
        gray = np.memmap(directory / cap.GRAY, dtype="u1", mode="r").reshape(
            len(index), cap.HEIGHT, cap.WIDTH
        )
        self.data = np.load(directory / cap.TELEMETRY)
        self.frames = np.array([tick.frame for tick in self.ticks])
        samples = index.searchsorted(self.frames)
        if not np.array_equal(index[samples], self.frames):
            raise ValueError("missing exact LCD sample")
        self.gray = gray[samples]
        self.samples = samples

    def write_edit(self, path: Path) -> None:
        with path.open("w") as out:
            out.write("video_index,source_frame,speed,lcd_index\n")
            for i, tick in enumerate(self.ticks):
                out.write(f"{i},{tick.frame},{tick.speed},{self.samples[i]}\n")


def encode(path: Path, footage: Footage, fonts: Path) -> None:
    panel = Panel(fonts, footage.manifest)
    args = [
        *FFMPEG,
        "-f",
        "rawvideo",
        "-pixel_format",
        "rgb24",
        "-video_size",
        f"{VIDEO[0]}x{VIDEO[1]}",
        "-framerate",
        str(FPS),
        "-i",
        "-",
        "-filter_threads",
        "4",
        "-vf",
        "scale=out_color_matrix=bt709",
        "-c:v",
        "libx264",
        "-threads",
        "12",
        "-crf",
        "14",
        "-preset",
        "fast",
        "-tune",
        "animation",
        "-pix_fmt",
        "yuv420p",
        "-g",
        "120",
        "-colorspace",
        "bt709",
        "-color_trc",
        "bt709",
        "-color_primaries",
        "bt709",
        "-movflags",
        "+faststart",
        "-metadata",
        "title=Haunted Red | Blood SM83 replay",
        str(path),
    ]
    with subprocess.Popen(args, stdin=subprocess.PIPE) as proc:
        assert proc.stdin
        with proc.stdin:
            for i, tick in enumerate(footage.ticks):
                image = panel.paint(tick, footage.gray[i], footage.data[tick.frame])
                proc.stdin.write(image.tobytes())
                if i % 1200 == 0:
                    print(f"Encoded {i:,} / {len(footage.ticks):,}", flush=True)
        if proc.wait():
            raise RuntimeError("ffmpeg encode failed")


def probe(path: Path, count: int) -> dict:
    args = ["ffprobe", "-v", "error", "-show_streams", "-show_format", "-of", "json"]
    result = json.loads(subprocess.check_output([*args, path]))
    (stream,) = result["streams"]
    with path.open("rb") as file:
        header = file.read(4096)
    if (
        stream["codec_name"] != "h264"
        or stream["pix_fmt"] != "yuv420p"
        or stream["avg_frame_rate"] != f"{FPS}/1"
        or stream["r_frame_rate"] != f"{FPS}/1"
        or (stream["width"], stream["height"]) != VIDEO
        or int(stream["nb_frames"]) != count
        or abs(float(stream["duration"]) - count / FPS) > 0.00001
        or not 150 <= count / FPS <= 240
        or b"moov" not in header
        or b"mdat" in header
    ):
        raise ValueError("unexpected video stream or faststart metadata")
    return result


# Opening, setup and the first two accepted sections. All gyms, the Tower
# transfer, the League, each inductee and the final screen. Taken from H.264.
CONTACT = (
    1,
    125,
    2512,
    7790,
    9852,
    10340,
    10900,
    11348,
    11852,
    12352,
    13320,
    13940,
    14670,
    14812,
    17560,
    19000,
    21980,
    *GYM_TEXT[:2],
    499326,
    *GYM_TEXT[2:4],
    1021440,
    *GYM_TEXT[4:],
    1636790,
    *WIN_TEXT[:4],
    1833080,
    WIN_TEXT[4],
    1837716,
    1839148,
    1839660,
    1840140,
    1840440,
    cap.FRAMES,
)


def audit(path: Path, footage: Footage, sheet: Path) -> dict:
    """Decode the whole file. Sample the centre of each of the 23,040 LCD cells."""
    result = probe(path, len(footage.ticks))
    contact = [int(np.abs(footage.frames - f).argmin()) for f in CONTACT]
    if len(contact) % 4 or contact != sorted(set(contact)):
        raise ValueError("expected four distinct, chronological frames per sheet row")
    select = "+".join(f"eq(n,{i})" for i in contact)
    graph = (
        "[0:v]split=2[all][stills];"
        f"[all]crop={LCD[0]}:{LCD[1]}:{LEFT}:{TOP},"
        "scale=160:144:flags=neighbor,format=yuv420p,extractplanes=y[lcd];"
        f"[stills]select='{select}',scale=768:432:flags=lanczos,"
        f"tile=4x{len(contact) // 4}:padding=6:margin=6:color=0x100f20[sheet]"
    )
    args = [
        *FFMPEG,
        "-threads",
        "8",
        "-i",
        str(path),
        "-filter_complex_threads",
        "4",
        "-filter_complex",
        graph,
        "-map",
        "[lcd]",
        "-fps_mode",
        "passthrough",
        "-pix_fmt",
        "gray",
        "-f",
        "rawvideo",
        "pipe:1",
        "-map",
        "[sheet]",
        "-frames:v",
        "1",
        "-update",
        "1",
        str(sheet),
    ]
    # BT.709 limited-range luma from the four RGB palette entries.
    y = np.rint(16 + (np.array(OLIVE) @ [0.2126, 0.7152, 0.0722]) * 219 / 255).astype(
        "i2"
    )
    peak = flat = 0
    with subprocess.Popen(args, stdout=subprocess.PIPE) as proc:
        assert proc.stdout
        with proc.stdout:
            for i in range(0, len(footage.ticks), 64):
                raw = footage.gray[i : i + 64]
                buf = proc.stdout.read(raw.size)
                if len(buf) != raw.size:
                    raise ValueError(f"short video at output frame {i}")
                decoded = np.frombuffer(buf, "u1").reshape(raw.shape)
                error = np.abs(decoded - y[raw // 85])
                peak = max(peak, int(error.max()))
                if error.max() * 2 >= np.diff(y).min():
                    raise ValueError(f"ambiguous LCD shade near output frame {i}")
                flat += int((raw.max((1, 2)) == raw.min((1, 2))).sum())
            if proc.stdout.read(1):
                raise ValueError("unexpected extra frame")
        if proc.wait():
            raise RuntimeError("ffmpeg decode failed")
    with Image.open(sheet) as grid:
        if grid.size != (4 * 774 + 6, (len(contact) // 4) * 438 + 6):
            raise ValueError("incomplete contact sheet")
        # Require a visible game screen and telemetry in every sheet cell.
        for i in range(len(contact)):
            x, y0 = 6 + (i % 4) * 774, 6 + (i // 4) * 438
            cell = grid.crop((x, y0, x + 768, y0 + 432)).convert("L")
            for box in ((23, 44, 405, 387), (430, 10, 756, 415)):
                if np.ptp(np.asarray(cell.crop(box))) < 120:
                    raise ValueError(f"empty LCD or telemetry in contact cell {i}")
    result.update(
        sha256=cap.digest(path),
        decoded_frames=len(footage.ticks),
        checked_lcd_pixels=int(footage.gray.size),
        max_luma_error=peak,
        source_monochrome_frames=flat,
        contact_source_frames=footage.frames[contact].tolist(),
    )
    return result


def render(directory: Path, fonts: Path, qc_only: bool = False) -> None:
    footage = Footage(directory)
    with TemporaryDirectory(dir=directory) as tmp:
        stage = Path(tmp)
        movie = (directory if qc_only else stage) / MOVIE
        if not qc_only:
            encode(movie, footage, fonts)
        result = audit(movie, footage, stage / SHEET)
        footage.write_edit(stage / EDIT)
        (stage / QC).write_text(json.dumps(result, indent=2) + "\n")
        if not qc_only:
            movie.replace(directory / MOVIE)
        for name in (SHEET, EDIT, QC):
            (stage / name).replace(directory / name)
    print(f"Verified {len(footage.ticks):,} frames in {directory / MOVIE}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("step", choices=["capture", "render", "qc", "all"])
    parser.add_argument("--directory", type=Path, default=cap.HOF)
    parser.add_argument("--fonts", type=Path, default=FONTS)
    args = parser.parse_args()
    if args.step in ("all", "capture"):
        cap.capture(args.directory)
    if args.step != "capture":
        render(args.directory, args.fonts, args.step == "qc")


if __name__ == "__main__":
    main()
