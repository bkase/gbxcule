"""Record and render sixteen cartridges from cold boot. Run as a module."""

from __future__ import annotations

import argparse
import json
from collections.abc import Iterator
from functools import lru_cache
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from tools.haunted_viz import CHECKPOINT, OUT
from tools.haunted_viz.capture import KEYS, SELECT, capture
from tools.haunted_viz.media import (
    AMBER,
    CORAL,
    FPS,
    GOLD,
    INK,
    LINE,
    MINT,
    MUTED,
    PANEL,
    SKY,
    WHITE,
    encode,
    ghost,
    label,
)

SIZE = 1440, 1560
# Cool paper and blue-black ink, keyed to PyBoy's four DMG luminances.
PALETTE = [
    c
    for i in range(256)
    for c in bytes.fromhex(
        {0: "172134", 85: "48647a", 153: "99b5ba", 255: "e6efdf"}.get(i, f"{i:02x}" * 3)
    )
]


@lru_cache(maxsize=384)
def card(i: int, color: str, title: str, detail: str):
    frame = Image.new("RGB", (332, 330), INK)
    d = ImageDraw.Draw(frame)
    bg = PANEL if color == MINT else color
    ink = color if color == MINT else INK
    d.rounded_rectangle((0, 0, 331, 329), radius=9, fill=bg, outline=color, width=2)
    label(d, 13, 18, f"{i + 1:02}", MUTED if color == MINT else INK, 16)
    d.line((45, 10, 45, 26), LINE if color == MINT else INK, 2)
    label(d, 57, 18, title, ink, 16)
    label(d, 318, 18, detail, WHITE if color == MINT else INK, 16, anchor="rm")
    return frame


class Mosaic:
    def __init__(self, out: Path):
        self.out = out
        info = json.loads((out / "capture.json").read_text())
        self.goal = info["goal"]
        self.lanes = info["lanes"]
        if len(self.lanes) != 16:
            raise ValueError("The mosaic requires 16 lanes")
        self.stride = info["stride"]
        self.end = max(lane["frames"] for lane in self.lanes) - 1
        self.start = min(lane["start"] for lane in self.lanes)
        self.rows = []
        self.screens = []
        for i, lane in enumerate(self.lanes):
            with np.load(out / f"lane{i:02}.npz", allow_pickle=False) as data:
                self.rows.append(dict(data))
            n = (lane["frames"] - 1 + self.stride - 1) // self.stride + 1
            self.screens.append(
                np.memmap(
                    out / f"lane{i:02}.gray", np.uint8, mode="r", shape=(n, 144, 160)
                )
            )

    def draw(self, f: int) -> Image.Image:
        frame = Image.new("RGB", SIZE, INK)
        d = ImageDraw.Draw(frame)
        frame.paste(ghost(), (33, 32), ghost())
        label(d, 100, 42, "Haunted Cartridge", WHITE, 33, False)
        label(d, 102, 79, "NO SAVE  /  SCRIPTED JOYP  /  16 GHOSTS", MUTED, 16)
        counts = {c: 0 for c in (MINT, CORAL, AMBER, SKY, GOLD)}
        total = decisions = cycles = bursts = 0
        last = self.start
        for i, (lane, t, pixels) in enumerate(
            zip(self.lanes, self.rows, self.screens, strict=True)
        ):
            end = lane["frames"] - 1
            k = min(end, f)
            total += k + 1
            last = max(last, lane["start"] + t["elapsed"][k])
            n = t["decisions"][k]
            decisions += n
            cycles += t["total_cost"][k]
            bursts += t["bursts"][k]
            mask = t["mask"][k]
            marks = lane["milestones"]
            counts[SKY] += int("pickup" in marks and k >= marks["pickup"])
            counts[GOLD] += int("delivered" in marks and k >= marks["delivered"])
            if k == end and lane["finished"]:
                goal = "HALL!" if self.goal == 9 else f"BADGE {self.goal}!"
                color, title, detail = (
                    GOLD,
                    goal if self.goal else "DELIVERED!",
                    f"F {k:,}",
                )
            elif k == end:
                color, title, detail = MUTED, "TIME LIMIT", f"F {k:,}"
            elif mask:
                color, title = (
                    (AMBER, "SELECT PAUSE") if mask & SELECT else (CORAL, "SABOTAGE")
                )
                detail = (
                    "+".join(
                        name.upper()
                        for j, name in enumerate(KEYS)
                        if (mask & ~SELECT) & (1 << j)
                    )
                    or "HOLD"
                )
            else:
                color = MINT
                title = f"SM83 GHOST · E#{t['expert'][k]}" if n else "SM83 GHOST"
                detail = f"D{n:04}" if n else "BOOT"
            if color in (MINT, CORAL, AMBER):
                counts[color] += 1
            x, y = 32 + 348 * (i % 4), 112 + 344 * (i // 4)
            frame.paste(card(i, color, title, detail), (x, y))
            screen = Image.fromarray(pixels[-1 if k == end else k // self.stride])
            screen.putpalette(PALETTE)
            frame.paste(
                screen.resize((320, 288), Image.Resampling.NEAREST), (x + 6, y + 36)
            )

        for j, (name, c) in enumerate(
            (
                ("ACTIVE GHOSTS", MINT),
                ("SABOTAGED", CORAL),
                ("PAUSED", AMBER),
                ("PICKUPS", SKY),
                ("DELIVERIES", GOLD),
            )
        ):
            x = 599 + j * 171
            label(d, x, 52, f"{counts[c]:02}", c, 38, anchor="mm")
            label(d, x, 84, name, MUTED, 16, anchor="mm")
        d.rectangle((32, 1494, 1407, 1497), LINE)
        d.rectangle((32, 1494, 32 + 1375 * f // max(self.end, 1), 1497), MINT)
        for x, a, b in (
            (32, "FRAME", f"{f:05}"),
            (290, "BURSTS", f"{bursts}"),
            (
                507,
                "MEAN M-CYCLES / DECISION",
                f"{cycles / decisions:,.0f}" if decisions else "—",
            ),
            (1010, "AGG. EMULATED FPS", f"{total / (last - self.start):,.0f}"),
        ):
            label(d, x, 1528, a, MUTED, 17)
            label(d, x + len(a) * 11 + 13, 1528, b, WHITE, 24)
        return frame

    def frames(self) -> Iterator[Image.Image]:
        # Pick a filmed moment with all three modes and varied late-game screens.
        best = 0
        red = amber = 0
        for f in range(0, self.end, self.stride):
            if f > 0:
                masks = [t["mask"][f] for t in self.rows if f < len(t["mask"])]
                green = masks.count(0)
                amber = sum(bool(m & SELECT) for m in masks)
                red = len(masks) - green - amber
                score = min(green, red, amber) * 100 + f / max(1, self.end)
            else:
                score = 0
            frame = self.draw(f)
            if score > best and (red or amber) or not f:
                frame.save(self.out / "mosaic_sabotage.png")
                best = score
            yield frame
        last = self.draw(self.end)
        last.save(self.out / "mosaic_delivery.png")
        yield last


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, default=OUT)
    p.add_argument("--checkpoint", type=Path, default=CHECKPOINT)
    p.add_argument("--rom", type=Path, help="Check this binary against the build")
    p.add_argument("--policy-seed", type=int, default=2)
    p.add_argument("--capture-frame", type=int, default=20)
    p.add_argument("--sampling-scale", type=float, default=0.17, help="0 for greedy")
    p.add_argument("--reuse", action="store_true", help="Encode an existing capture")
    p.add_argument("--frames", type=int, default=44000)
    p.add_argument("--jobs", type=int, default=16)
    p.add_argument(
        "--goal", type=int, default=0, help="0 parcel, 1–8 badge count, 9 Hall"
    )
    p.add_argument(
        "--stride", type=int, default=8, help=f"Emulated frames per {FPS} fps sample"
    )
    args = p.parse_args()
    if not args.reuse:
        capture(
            args.out,
            args.checkpoint,
            args.frames,
            args.stride,
            args.goal,
            args.jobs,
            rom=args.rom,
            policy_seed=args.policy_seed,
            capture_frame=args.capture_frame,
            sampling_scale=args.sampling_scale or None,
        )
    mosaic = Mosaic(args.out)
    encode(args.out / "ghost_swarm_16_mosaic.mp4", mosaic.frames(), SIZE)


if __name__ == "__main__":
    main()
