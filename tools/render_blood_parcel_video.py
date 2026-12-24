#!/usr/bin/env python3
"""Play a frozen policy once, verify quest RAM, then encode the live PPU frames."""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
from dataclasses import asdict, dataclass, replace
from functools import cache
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont

from gbxcule.core.action_codec import POKERED_PUFFER_V1_ID, get_action_codec
from gbxcule.rl.blood_parcel_eval import CHECKPOINT, START, ParcelPlayer, verify_route

MAPS = {
    0: "Pallet Town",
    1: "Viridian City",
    12: "Route 1",
    33: "Route 22",
    37: "Home",
    38: "Home upstairs",
    39: "Rival's House",
    40: "Oak's Lab",
    41: "Pokémon Center",
    42: "Viridian Mart",
    43: "Pokémon School",
    44: "Viridian House",
}
ACTIONS = get_action_codec(POKERED_PUFFER_V1_ID).action_names
PALETTE = np.array(
    [[236, 246, 199], [166, 201, 128], [67, 119, 89], [19, 47, 43]], np.uint8
)
SIZE = (640, 720)
FPS = 30


@dataclass(frozen=True)
class Step:
    step: int
    map_id: int
    x: int
    y: int
    parcel: bool
    d74e: int
    action: str
    episode_return: float
    battle: bool

    @property
    def delivered(self):
        return bool(self.d74e & 1)

    @property
    def picked(self):
        return self.parcel and bool(self.d74e & 2)

    @property
    def name(self):
        return MAPS.get(self.map_id, f"Map {self.map_id}")


def inspect_ram(wram: bytes, step: int, action: str, score: float) -> Step:
    # Independent of the CUDA reward and done code. Ignore stale bag slots.
    count = min(20, wram[0x131D])
    items = wram[0x131E : 0x131E + count * 2 : 2]
    return Step(
        step,
        wram[0x135E],
        wram[0x1362],
        wram[0x1361],
        0x46 in items,
        wram[0x174E],
        action,
        round(score, 4),
        bool(wram[0x1057]),
    )


def verify(steps: list[Step]) -> list[Step]:
    """Check the ordered round trip *after* play. This never selects an input."""
    if steps[0].parcel or steps[0].d74e or not steps[-1].delivered or steps[-1].parcel:
        raise ValueError("Missing initial or final quest conditions")
    pickup = next((s for s in steps if s.picked), None)
    if not pickup or pickup.map_id != 42 or steps[-1].map_id != 40:
        raise ValueError("No verified Mart pickup and lab handoff")
    verify_route(
        (s.map_id for s in steps[: pickup.step + 1]),
        (s.map_id for s in steps[pickup.step :]),
    )
    transitions = [steps[0]]
    for prev, s in zip(steps, steps[1:], strict=False):
        if (s.map_id, s.parcel, s.d74e) != (prev.map_id, prev.parcel, prev.d74e):
            transitions.append(s)
    return transitions


@torch.no_grad()
def play(args):
    player = ParcelPlayer(
        args.checkpoint,
        1,
        rom=args.rom,
        state=args.state,
        greedy=args.argmax,
        seed=args.seed,
    )
    env = player.env
    if env.frames % args.stride:
        raise ValueError("Frame stride must divide the 24-frame decision")
    frames = torch.empty(
        (env.frames // args.stride, 144, 160), device="cuda", dtype=torch.uint8
    )
    footage = [env.start_recording().cpu().numpy()[None]]
    steps = [inspect_ram(env.wram[0].cpu().numpy().tobytes(), 0, "—", 0)]
    print(asdict(steps[0]), flush=True)
    for i in range(1, player.limit + 1):
        player.step(record=frames)
        footage.append(frames.cpu().numpy())
        step = inspect_ram(
            env.wram[0].cpu().numpy().tobytes(),
            i,
            ACTIONS[int(player.action.item())],
            env.last[0, 4].view(torch.float32).item(),
        )
        prev = steps[-1]
        if (step.map_id, step.parcel, step.d74e, step.battle) != (
            prev.map_id,
            prev.parcel,
            prev.d74e,
            prev.battle,
        ) or i % 100 == 0:
            print(asdict(step), flush=True)
        steps.append(step)
        if player.done.item():
            break
    if env.live.trapped.item():
        raise RuntimeError("Emulator trap")
    return player.steps, steps, footage


@cache
def font(size, bold=False, mono=False):
    family = "DejaVuSans" + ("Mono" if mono else "")
    return ImageFont.truetype(family + ("-Bold" if bold else "") + ".ttf", size)


def compose(frame: np.ndarray, s: Step) -> Image.Image:
    canvas = Image.new("RGB", SIZE, "#102925")
    game = Image.fromarray(PALETTE[frame])
    canvas.paste(game.resize((640, 576), Image.Resampling.NEAREST))
    draw = ImageDraw.Draw(canvas)
    bright = "#f1f7df"
    accent = "#c8f88d"
    active = s.parcel or bool(s.d74e & 2)
    draw.rectangle((0, 576, 639, 579), fill=accent if active else "#90b9a6")
    draw.text((20, 594), s.name, font=font(25, True), fill=bright)
    draw.text(
        (20 + int(draw.textlength(s.name, font=font(25, True))) + 14, 599),
        f"({s.x}, {s.y})",
        font=font(18, False, True),
        fill="#a9c9b6",
    )
    status = "STAGE 1   /   RETURN TO OAK" if active else "STAGE 0   /   FIND PARCEL"
    if s.delivered:
        status = "STAGE 1   /   DELIVERED"
    draw.rounded_rectangle(
        (368, 593, 620, 630), radius=7, fill=accent if active else "#274a40"
    )
    draw.text(
        (494, 611),
        status,
        anchor="mm",
        font=font(15, True),
        fill="#102925" if active else bright,
    )
    draw.line((20, 642, 620, 642), fill="#36554c", width=1)
    fields = (
        (20, "STEP", str(s.step)),
        (102, "ACTION", s.action),
        (202, "RETURN", f"{s.episode_return:+.2f}"),
        (324, "PARCEL", "YES" if s.parcel else "NO"),
        (420, "DELIVERED", "YES" if s.delivered else "NO"),
        (544, "D74E", f"0x{s.d74e:02X}"),
    )
    for x, label, value in fields:
        draw.text((x, 652), label, font=font(14, True), fill="#97baad")
        draw.text(
            (x, 675),
            value,
            font=font(21, True, True),
            fill=accent if value == "YES" or (label == "D74E" and s.d74e) else bright,
        )
    return canvas


def milestones(steps, footage):
    # Give the fade a few frames to finish before choosing a map screenshot.
    def arrival(m, returning):
        matches = [
            s.step
            for s in steps
            if s.map_id == m and s.picked == returning and not s.delivered
        ]
        first = matches[0]
        for t in matches:
            if t > first + 5:
                break
            if t >= first + 2 and np.std(footage[t][-1]) > 0.45:
                return t
        return first

    return {
        "01_start_oaks_lab": 0,
        "02_pallet_town": arrival(0, False),
        "03_route1_north": arrival(12, False),
        "04_viridian_city": arrival(1, False),
        "05_viridian_mart_parcel": next(s.step for s in steps if s.picked),
        "06_route1_return": arrival(12, True),
        "07_oaks_lab_return": arrival(40, True),
        "08_parcel_delivered": steps[-1].step,
    }


def encode(path: Path, steps: list[Step], footage: list[np.ndarray]):
    # Uniform resampling for long episodes, with a one-second opening and
    # two-second final hold. No cuts to the gameplay.
    frames = np.concatenate(footage)
    stride = len(footage[1])
    count = min(len(frames), 57 * FPS)
    cmd = [
        "ffmpeg",
        "-nostdin",
        "-loglevel",
        "error",
        "-y",
        "-f",
        "rawvideo",
        "-pix_fmt",
        "rgb24",
        "-s",
        "640x720",
        "-r",
        str(FPS),
        "-i",
        "pipe:0",
        "-an",
        "-c:v",
        "libx264",
        "-preset",
        "medium",
        "-crf",
        "18",
        "-pix_fmt",
        "yuv420p",
        "-movflags",
        "+faststart",
        str(path),
    ]
    with subprocess.Popen(cmd, stdin=subprocess.PIPE) as proc:
        assert proc.stdin is not None
        for index in np.linspace(0, len(frames) - 1, count).round().astype(int):
            i = (index + stride - 1) // stride
            # During a decision the HUD reports the last observed RAM and
            # the current network action. Show the result at the boundary.
            hud = replace(steps[index // stride], step=i, action=steps[i].action)
            image = compose(frames[index], hud).tobytes()
            copies = 1 + (
                FPS if index == 0 else 2 * FPS if index == len(frames) - 1 else 0
            )
            proc.stdin.write(image * copies)
    if proc.returncode:
        raise RuntimeError("ffmpeg failed")
    probe = json.loads(
        subprocess.check_output(
            [
                "ffprobe",
                "-v",
                "error",
                "-select_streams",
                "v:0",
                "-show_entries",
                "stream=codec_name,pix_fmt,nb_frames,width,height,avg_frame_rate,duration",
                "-of",
                "json",
                str(path),
            ]
        )
    )["streams"][0]
    if (
        probe["codec_name"] != "h264"
        or probe["pix_fmt"] != "yuv420p"
        or int(probe["nb_frames"]) != count + 3 * FPS
        or (probe["width"], probe["height"]) != SIZE
        or probe["avg_frame_rate"] != "30/1"
    ):
        raise RuntimeError(f"Unexpected output: {probe}")
    return probe


def digest(path: Path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--checkpoint", type=Path, default=Path(CHECKPOINT))
    p.add_argument("--rom", type=Path, default=Path("red.gb"))
    p.add_argument("--state", type=Path, default=Path(START))
    p.add_argument("--seed", type=int, default=18971)
    p.add_argument("--argmax", action="store_true")
    p.add_argument("--stride", type=int, choices=[1, 2, 3, 4, 6, 8, 12, 24], default=4)
    p.add_argument(
        "--output", type=Path, default=Path("target/oaks_parcel_rl_delivery.mp4")
    )
    args = p.parse_args()
    with torch.cuda.stream(torch.cuda.Stream()):
        trained, steps, footage = play(args)
    transitions = verify(steps)
    shots = milestones(steps, footage)
    dest = args.output
    folder = dest.parent / "oaks_parcel_milestones"
    folder.mkdir(exist_ok=True, parents=True)
    probe = encode(dest, steps, footage)
    for name, i in shots.items():
        compose(footage[i][-1], steps[i]).save(folder / f"{name}.png")
    report = dict(
        policy="argmax" if args.argmax else "stochastic",
        seed=args.seed,
        training_steps=trained,
        checkpoint_sha256=digest(args.checkpoint),
        rom_sha256=digest(args.rom),
        state_sha256=digest(args.state),
        video_sha256=digest(dest),
        frame_stride=args.stride,
        video=probe,
        screenshots=shots,
        transitions=[asdict(s) for s in transitions],
    )
    print(json.dumps(report, indent=2))
    report["steps"] = [asdict(s) for s in steps]
    dest.with_suffix(".json").write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
