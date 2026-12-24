"""Refresh the self-contained report's data island without a server or bundler."""

from __future__ import annotations

import argparse
import base64
import hashlib
import io
import json
import re
import subprocess
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

from gbxcule.rl.haunted_spec import GRID, HUD_V1, HUD_V2C, MT4_DECAY_RAWS
from tools.haunted_viz import OUT
from tools.haunted_viz.experiments import chart_data, load
from tools.haunted_viz.media import FPS
from tools.haunted_viz.render_kanto_trails import Trails
from tools.haunted_viz.traces import NAMES, Track, generations, read, recorded

INDEX = Path("docs/haunted-report/index.html")
LOGS = Path("target/haunted_experiments")
OPEN = '<script id="measurements" type="application/json">'
CLOSE = "</script>"


def inline(data: dict) -> str:
    # JSONL and Markdown are data, never markup or executable code.
    return json.dumps(
        data, ensure_ascii=False, separators=(",", ":"), allow_nan=False
    ).replace("<", "\\u003c")


def cut(movie: Path, start: float, duration: float, width: int) -> str:
    result = subprocess.check_output(
        [
            "ffmpeg",
            "-loglevel",
            "error",
            "-nostdin",
            "-threads",
            "2",
            "-ss",
            f"{start:.3f}",
            "-i",
            str(movie),
            "-t",
            f"{duration:.3f}",
            "-an",
            "-vf",
            f"fps=15,scale={width}:-2:flags=lanczos",
            "-c:v",
            "libx264",
            "-threads",
            "2",
            "-pix_fmt",
            "yuv420p",
            "-crf",
            "21",
            "-movflags",
            "frag_keyframe+empty_moov",
            "-f",
            "mp4",
            "pipe:1",
        ]
    )
    return "data:video/mp4;base64," + base64.b64encode(result).decode()


def slices(a: dict[str, np.ndarray]) -> list[dict]:
    """Three real intervals from the previous commit through the next one."""
    commits = np.flatnonzero(np.diff(a["decisions"])) + 1
    cases: dict[str, Any] = {}
    for start, end in zip(commits, commits[1:], strict=False):
        keys = a["mask"][start:end]
        if np.any(keys & 4):
            case = "select"
            if not np.any(keys == 4):
                continue
        elif np.any(keys):
            case = "human"
        else:
            case = "normal"
            if (
                end - start > 30
                or end - start < 24
                or not a["capture"][start + 20]
                or a["cost"][end] != np.sum((a["joy"] + a["idle"])[start + 1 : end + 1])
            ):
                continue
        if case in cases:
            continue
        names = (
            "joy",
            "idle",
            "mask",
            "status",
            "capture",
            "decisions",
            "action",
            "expert",
        )
        cases[case] = dict(
            case=case,
            start=int(start),
            cost=int(a["cost"][end]),
            **{k: a[k][start : end + 1].tolist() for k in names},
        )
        if len(cases) == 3:
            break
    return [cases[k] for k in ("normal", "select", "human") if k in cases]


def backdrop(frame: Image.Image) -> str:
    buffer = io.BytesIO()
    frame.save(buffer, format="WEBP", lossless=True)
    return "data:image/webp;base64," + base64.b64encode(buffer.getvalue()).decode()


def positions(t: Track) -> list:
    changed = (
        np.flatnonzero(np.diff(t.x) | np.diff(t.y) | np.diff(t.maps) | np.diff(t.mode))
        + 1
    )
    return np.column_stack((t.time, t.maps, t.x, t.y, t.mode))[[0, *changed]].tolist()


def session(tracks: list[Track], label: str, images: dict) -> dict:
    """A replay uses observed changes only, preserving every exact time stamp."""
    missing = {
        int(n)
        for t in tracks
        for n in np.unique(t.maps)
        if n > 36 and str(n) not in images
    }
    if missing:
        from tools.haunted_viz.kanto import Kanto

        atlas = Kanto()
        for n in sorted(missing):
            images[str(n)] = backdrop(atlas.image(n))
    result: dict[str, Any] = dict(
        title=label,
        start=min(int(t.time[0]) for t in tracks),
        end=max(int(t.time[-1]) for t in tracks),
        swarm=[
            dict(lane=t.lane, points=positions(t), end=int(t.time[-1]), milestones={})
            for t in tracks
        ],
    )

    t = tracks[0]
    if len(tracks) == 1 and t.node is not None and t.badges is not None:
        marks = {
            f"Badge {int(t.badges[i])}": int(t.time[i])
            for i in np.flatnonzero(np.diff(t.badges) > 0) + 1
        }
        if t.goal == 9 and t.completion is not None:
            marks["Hall of Fame"] = t.completion
        result.update(
            node=t.node,
            marks=marks,
            badges=int(t.badges[-1]),
            title=f"Blood · node {t.node}",
        )
    return result


def kanto_replay(path: Path, images: dict, *, final: bool = True) -> dict:
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    if (
        final
        and digest != "2b465155110fe3f3ff91e1e058780afa082f0b978f59eade172b0dad0e97df84"
    ):
        raise ValueError(
            "Expected the verified Blood Kanto trace. Use --trace for new runs."
        )
    with path.open() as stream:
        checkpoint = json.load(stream)["checkpoint_sha256"]
    if not checkpoint or checkpoint not in Path("blood/KANTO.md").read_text():
        raise ValueError("Unrecognized reference checkpoint. Use --trace for new runs.")
    result = session(read(path), "Blood", images)
    result["sha"] = digest
    result["checkpoint"] = checkpoint
    if final:
        result["title"] = "Blood · Hall of Fame"
    return result


def recording(path: Path, clips: bool) -> dict:
    from tools.haunted_viz.capture import compile_cart

    info = json.loads((path / "capture.json").read_text())
    if (
        info["goal"]
        or len(info["lanes"]) != 16
        or not all(lane["finished"] and lane["level"] >= 6 for lane in info["lanes"])
    ):
        raise ValueError(
            "The H4 exhibit requires 16 verified rival wins and deliveries"
        )
    cart = compile_cart(
        Path(info["checkpoint"]),
        seed=info.get("policy_seed", 2),
        sampling_scale=info.get("sampling_scale", 0.17),
        capture_frame=info.get("capture_frame", 20),
    )
    rom = cart.build.rom
    if hashlib.sha256(rom).hexdigest() != info["rom_sha256"]:
        raise ValueError("ROM mismatch. Re-record before regenerating the evidence.")
    block = np.frombuffer(rom, np.uint8).reshape(-1, 0x4000)
    base = np.frombuffer(Path("red.gb").read_bytes(), np.uint8).reshape(-1, 0x4000)
    layout = dict(
        used=cart.build.banks_used,
        nonzero=np.count_nonzero(block, axis=1).tolist(),
        changed=np.count_nonzero(block[: len(base)] != base, axis=1).tolist(),
        scalars=sum(t.size for t in cart.tensors.values()),
        bytes=sum(t.nbytes for t in cart.tensors.values()),
        width=cart.cfg.d_model,
        hidden=cart.cfg.d_ff,
        experts=cart.cfg.n_experts,
    )
    tracks = recorded(path)
    swarm = []
    counts = Counter()
    total = decisions = 0
    windows = []
    for i, (t, run) in enumerate(zip(tracks, info["lanes"], strict=True)):
        with np.load(path / f"lane{i:02}.npz", allow_pickle=False) as f:
            arrays = dict(f)
        if not i:
            windows = slices(arrays)
        route = positions(t)
        swarm.append(
            dict(
                points=route,
                seed=run["seed"],
                milestones=run["milestones"],
                releases=run["releases"],
                decisions=run["decisions"],
                bursts=run["bursts"],
                select=run["select_polls"],
            )
        )
        commits = np.flatnonzero(np.diff(arrays["decisions"])) + 1
        counts.update(int(v) for v in arrays["expert"][commits])
        total += int(arrays["total_cost"][-1])
        decisions += len(commits)
    samples = json.loads((path / "lane00.json").read_text())
    if not samples or len(windows) != 3:
        raise ValueError("Need an illustrated run covering all three controller modes")
    selected = []
    for title, frame in (
        ("Pallet", 4800),
        ("Starter", 8800),
        ("Rival", 12500),
        ("Route 1", 16400),
        ("Mart", 20000),
        ("Lab", 27600),
    ):
        nearest = min(samples, key=lambda r: abs(r["frame"] - frame))
        selected.append(dict(nearest, title=title))
    view = Trails(tracks)
    if not view.event:
        raise ValueError(
            "The H4 recording has no measured controller detour and return"
        )
    data = dict(
        sha=info["rom_sha256"],
        world=backdrop(view.world),
        origins={
            m: [x * 16, y * 16, *view.atlas.image(m).size]
            for m, (x, y) in view.atlas.origins.items()
        },
        indoors={
            str(m): backdrop(view.atlas.image(m))
            for m in (37, 38, 40, 42, 51, 54, 59, 65)
        },
        layout=layout,
        swarm=swarm,
        end=view.end,
        event=view.event,
        focus=tracks.index(view.focus),
        counts=[counts[i] for i in range(cart.cfg.n_experts)],
        mean=round(total / decisions),
        windows=windows,
        samples=selected,
    )
    if clips and view.event:
        begin, _, end = view.event
        timeline = list(view.times(12))
        offset = int(np.searchsorted(timeline, begin))
        length = int(np.searchsorted(timeline, end)) - offset
        data["clips"] = [
            cut(
                path / "ghost_swarm_16_mosaic.mp4",
                begin / (info["stride"] * FPS) - 1,
                4,
                720,
            ),
            cut(
                path / "kanto_ghost_trails.mp4", offset / FPS - 1, length / FPS + 2, 960
            ),
        ]
    return data


def build(
    output: Path = INDEX,
    logs: Path = LOGS,
    capture: Path | None = None,
    clips: bool = True,
    source: Path = INDEX,
    kanto: Path | None = None,
    traces: list[Path] | None = None,
    history: list[Path] | None = None,
) -> dict:
    text = source.read_text()
    prefix, body = text.split(OPEN, 1)
    old, suffix = body.split(CLOSE, 1)
    # Keep the verified footage in a fresh checkout. No ROM or binary logs needed
    # to regenerate the dashboard while a trainer is appending to JSONL.
    previous = json.loads(old)
    archive = recording(capture, clips) if capture else previous["archive"]
    if not clips:
        archive.pop("clips", None)
    # Keep the separately verified Blood archive available on machines without
    # the original 128 MiB evaluation. Local training traces never replace it.
    reference = previous.get("reference")
    if kanto:
        images = {}
        reference = kanto_replay(kanto, images)
        reference["indoors"] = images
    runs = previous.get("history", [])
    if history and reference:
        runs = [kanto_replay(p, reference["indoors"], final=False) for p in history]
        runs.sort(key=lambda r: r["node"])
    cached = {**archive["indoors"], **(reference or {}).get("indoors", {})}
    assets = cached.copy()
    imported = [
        session(group, f"Training · generation {gen}", assets)
        for gen, group in generations(traces or []).items()
    ]
    rows = load(Path("blood"), logs)
    profile = Path("blood/HAUNTED_CARTRIDGE.md").read_text()
    match = re.search(r"([\d.]+)% idle `HALT`", profile)
    if not match:
        raise ValueError("Missing Red HALT measurement")
    data = dict(
        archive=archive,
        reference=reference,
        history=runs,
        imported=imported,
        extra={k: v for k, v in assets.items() if k not in cached},
        rows=rows,
        charts=chart_data(rows, Path("README.md")),
        grid=GRID,
        hud=[HUD_V1, HUD_V2C],
        rates=[v / 256 for v in MT4_DECAY_RAWS],
        names=NAMES,
        halt=float(match.group(1)),
    )
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(prefix + OPEN + inline(data) + CLOSE + suffix)
    return data


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output", type=Path, default=INDEX)
    p.add_argument("--experiments", type=Path, default=LOGS)
    p.add_argument(
        "--capture",
        type=Path,
        nargs="?",
        const=OUT,
        help="Refresh recorded H4 evidence from a full studio run",
    )
    p.add_argument("--no-clips", action="store_true")
    p.add_argument(
        "--history", type=Path, nargs="+", help="Earlier Blood checkpoint evaluations"
    )
    p.add_argument("--kanto", type=Path, help="Verified kanto_eval.trace.json")
    p.add_argument(
        "--trace",
        type=Path,
        nargs="+",
        help="Training NPZ / JSON or a capture directory",
    )
    args = p.parse_args()
    data = build(
        args.output,
        args.experiments,
        args.capture,
        not args.no_clips,
        kanto=args.kanto,
        traces=args.trace,
        history=args.history,
    )
    print(f"{args.output} · {len(data['rows'])} entries · {data['archive']['sha']}")


if __name__ == "__main__":
    main()
