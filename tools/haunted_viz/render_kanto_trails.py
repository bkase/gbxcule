"""Draw measured DMG or training-swarm positions. Run with --trace for archives."""

from __future__ import annotations

import argparse
from collections import Counter
from collections.abc import Iterator
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFilter

from tools.haunted_viz import OUT
from tools.haunted_viz.kanto import Kanto
from tools.haunted_viz.media import (
    AMBER,
    CORAL,
    GOLD,
    INK,
    LINE,
    MINT,
    MUTED,
    SKY,
    WHITE,
    encode,
    ghost,
    label,
)
from tools.haunted_viz.traces import DISTRICT, NAMES, Track, generations, recorded

SIZE = 1984, 1664
COLORS = MINT, CORAL, AMBER, GOLD
# x, y, integer display scale. The outdoor seam is continuous at native resolution.
ROOMS = {
    1: (32, 140, 1),
    12: (192, 716, 1),
    0: (192, 1292, 1),
    42: (754, 162, 2),
    40: (722, 497, 2),
    38: (754, 973, 2),
    37: (754, 1305, 2),
}
OVERVIEW = (1180, 140)
ZOOM = (1088, 982)


def marker(
    frame: Image.Image, p: tuple[int, int], color: str, count: int, large: bool = False
):
    x, y = p
    d = ImageDraw.Draw(frame)
    r = 15 if large else 10
    d.ellipse((x - r - 1, y - r - 1, x + r + 1, y + r + 1), INK)
    if count > 1:
        d.ellipse((x - r + 1, y - r + 1, x + r - 1, y + r - 1), color)
        label(d, x, y, str(count), INK, 14 if large else 12, anchor="mm")
    else:
        scale = 2 if large else 1
        icon = ghost(color, scale)
        frame.paste(icon, (x - 6 * scale, y - 6 * scale), icon)


def snapback(track: Track) -> tuple[int, int, int] | None:
    """Find a measured return to the pre-override tile, on the same map."""
    best = 0
    result = None
    starts = np.flatnonzero((track.mode[1:] > 0) & (track.mode[:-1] == 0)) + 1
    for i in starts:
        x, y = track.x[i], track.y[i]
        far = 0
        release = None
        for k in range(i + 1, min(i + 600, len(track.time))):
            if track.maps[k] != track.maps[i]:
                break
            delta = int(abs(track.x[k] - x) + abs(track.y[k] - y))
            if track.mode[k]:
                if release is not None:
                    break
                far = max(far, delta)
            elif release is None:
                release = k
            elif delta == 0:
                if far > best:
                    best = far
                    result = (
                        int(track.time[i]),
                        int(track.time[release]),
                        int(track.time[k]),
                    )
                break
    return result


def segments(t: Track, i: int, start: int) -> Iterator[tuple[int, int]]:
    """Yield actual movements, excluding warps and unobserved intervening cells."""
    changes = np.flatnonzero(np.diff(t.x[start : i + 1]) | np.diff(t.y[start : i + 1]))
    for j in changes + start + 1:
        if (
            t.maps[j] == t.maps[j - 1]
            and abs(t.x[j] - t.x[j - 1]) + abs(t.y[j] - t.y[j - 1]) <= 2
        ):
            yield j - 1, j


class Trails:
    def __init__(
        self,
        tracks: list[Track],
        training: bool = False,
        focus: int | None = None,
        atlas: Kanto | None = None,
    ):
        if not tracks:
            raise ValueError("No tracks")
        self.tracks = tracks
        self.training = training
        self.start = min(int(t.time[0]) for t in tracks)
        self.end = max(int(t.time[-1]) for t in tracks)
        self.local = all(
            set(np.unique(t.maps)) <= (ROOMS.keys() | {-1}) for t in tracks
        )
        if focus is not None and not 0 <= focus < len(tracks):
            raise ValueError(f"Choose a lane between 1 and {len(tracks)}")
        self.focus = tracks[focus if focus is not None else min(6, len(tracks) - 1)]
        self.event = snapback(self.focus)
        self.window = max(2, (self.end - self.start) // 45) if training else 750
        self.atlas = atlas or Kanto()
        self.world = self.atlas.world()
        self.base = Image.new("RGB", SIZE, INK)
        d = ImageDraw.Draw(self.base)
        self.base.paste(ghost(), (32, 25), ghost())
        title = (
            "Kanto ghost trails"
            if not training
            else f"Generation {tracks[0].generation}"
        )
        self.evaluation = self.focus.node is not None and len(tracks) == 1
        if self.evaluation:
            title = f"Blood   /   Training node {self.focus.node}"
        label(d, 101, 49, title, WHITE, 38, False)
        finish = "GOAL" if training or self.focus.goal else "DELIVERED"
        for i, (name, c) in enumerate(
            zip(("GHOST", "SABOTAGE", "SELECT", finish), COLORS, strict=True)
        ):
            if self.evaluation:
                break
            x = 855 + 275 * i
            d.ellipse((x, 42, x + 14, 56), c)
            label(d, x + 26, 49, name, c, 19)
        d.line((32, 89, 1952, 89), LINE, 2)
        label(
            d,
            32,
            116,
            "WEST KANTO   /   1×" if self.local else "KANTO   /   WORLD",
            SKY,
            17,
        )
        if self.local:
            label(d, 1088, 116, "REGION   /   36 CONNECTED MAPS", SKY, 17)
            self.base.paste(
                self.world.resize((680, 720), Image.Resampling.BOX), OVERVIEW
            )
            for m, (x, y, scale) in ROOMS.items():
                area = self.atlas.image(m)
                size = area.width * scale, area.height * scale
                self.base.paste(area.resize(size, Image.Resampling.NEAREST), (x, y))
                if m in (12, 0):
                    label(d, x - 18, y + 21, NAMES[m].upper(), WHITE, 17, anchor="rm")
                elif scale > 1:
                    label(d, x, y - 26, NAMES[m].upper() + "  /  2×", SKY, 17)
            label(d, 672, 116, "VIRIDIAN CITY", WHITE, 17, anchor="rm")
        else:
            if self.evaluation:
                label(
                    d,
                    32,
                    173,
                    "One continuous evaluation from Oak’s Lab",
                    WHITE,
                    31,
                    False,
                )
                label(
                    d,
                    32,
                    222,
                    "Frozen policy   /   Greedy actions   /   24 frames per decision",
                    MUTED,
                    21,
                )
            self.base.paste(
                self.world.resize((1020, 1080), Image.Resampling.BOX), (32, 280)
            )
            label(
                d,
                32,
                1419,
                "Indoor positions are grouped at their district.",
                MUTED,
                18,
            )
        label(d, 1088, 913, f"FOLLOW  /  {self.focus.lane[:24]}  /  3×", SKY, 18)
        d.rectangle((32, 1623, 1435, 1627), LINE)

    def point(self, t: Track, i: int, overview: bool = False) -> tuple[int, int] | None:
        m, x, y = int(t.maps[i]), int(t.x[i]), int(t.y[i])
        if m < 0:
            return None
        if self.local and not overview:
            left, top, scale = ROOMS[m]
            area = self.atlas.image(m)
            if not (0 <= 16 * x < area.width and 0 <= 16 * y < area.height):
                return None
            return left + (16 * x + 8) * scale, top + (16 * y + 8) * scale
        district = DISTRICT.get(m, m)
        if district not in self.atlas.origins:
            return None
        ox, oy = self.atlas.origins[district]
        if district != m:
            area = self.atlas.image(district)
            x, y = area.width // 32, area.height // 32
        base_x, base_y, pitch = (*OVERVIEW, 2) if overview else (32, 280, 3)
        return base_x + (ox + x) * pitch + 1, base_y + (oy + y) * pitch + 1

    def region(self, frame: Image.Image, f: int):
        """Show the complete current room and the exact positions inside it."""
        t = self.focus
        k = t.index(f)
        if k < 0 or t.maps[k] < 0:
            return
        m = int(t.maps[k])
        src = self.atlas.image(m)
        scale = min(4, 864 / src.width, 720 / src.height)
        if scale >= 1:
            scale = int(scale)
        w, h = round(src.width * scale), round(src.height * scale)
        x, y = 1088 + (864 - w) // 2, 140 + (720 - h) // 2
        frame.paste(src.resize((w, h), Image.Resampling.NEAREST), (x, y))
        d = ImageDraw.Draw(frame)
        name = NAMES.get(m, f"Map {m}")
        label(d, 1088, 116, f"LOCAL   /   {name.upper()}", SKY, 17)
        for tr in self.tracks:
            i = tr.index(f)
            if i < 0 or tr.maps[i] != m or (self.training and f > tr.time[-1]):
                continue

            def position(j: int, actor: Track = tr):
                return (
                    x + round((16 * actor.x[j] + 8) * scale),
                    y + round((16 * actor.y[j] + 8) * scale),
                )

            for a, b in segments(tr, i, max(0, tr.index(f - self.window))):
                if tr.maps[b] == m:
                    line = [position(a), position(b)]
                    d.line(line, INK, 8)
                    d.line(line, COLORS[tr.mode[b]], 4)
            marker(frame, position(i), COLORS[tr.mode[i]], 1, tr is t)

    def badges(self, d: ImageDraw.ImageDraw, f: int):
        t = self.focus
        assert t.badges is not None
        count = int(t.badges[t.index(f)])
        for j in range(8):
            x = 1040 + 65 * j
            color = GOLD if j < count else MUTED
            d.ellipse(
                (x - 21, 27, x + 21, 69),
                fill=GOLD if j < count else INK,
                outline=color,
                width=2,
            )
            label(d, x, 49, str(j + 1), INK if j < count else color, 21, anchor="mm")
        label(d, 1952, 49, f"{count} / 8 BADGES", GOLD, 30, anchor="rm")
        if f == self.end:
            outcome = "Hall of Fame" if t.goal == 9 else "End of recorded evaluation"
            label(d, 32, 1517, outcome, GOLD, 34, False)

    def microscope(self, frame: Image.Image, f: int):
        t = self.focus
        i = t.index(f)
        if i < 0 or t.maps[i] < 0 or (self.training and f > t.time[-1]):
            return
        d = ImageDraw.Draw(frame)
        x, y, m = int(t.x[i]), int(t.y[i]), int(t.maps[i])
        label(
            d,
            1952,
            913,
            f"{NAMES.get(m, f'Map {m}')}  ·  {x:02} / {y:02}",
            WHITE,
            20,
            anchor="rm",
        )
        col = COLORS[t.mode[i]]
        title = ("Ghost driving", "Human override", "SELECT held")[t.mode[i]]
        if self.evaluation:
            title = "Frozen policy"
        if t.completion is not None and f >= t.completion:
            title, col = "Parcel delivered", GOLD
            if t.goal:
                title = "Hall of Fame" if t.goal == 9 else f"Badge {t.goal}"
        detail = "Background tiles decoded from the local Red cartridge"
        cx, cy = x, y
        if self.event:
            start, release, back = self.event
            if start - 60 <= f <= back + 70 and m == t.maps[t.index(start)]:
                cx, cy = int(t.x[t.index(start)]), int(t.y[t.index(start)])
                if start <= f < release:
                    title = "Sabotage scatter"
                elif release <= f < back:
                    title = "Ghost snap-back"
                elif f >= back:
                    title = "Back on the original tile"
                detail = (
                    f"Release {release:,}  /  Return {back:,}  /  Δ {back - release}"
                )
        label(d, 1088, 951, title, col, 26, False)
        label(d, 1088, 1565, detail, MUTED, 18)
        # Keep the camera still through an actual detour and return.
        if m in self.atlas.origins:
            base = self.world
            ox, oy = self.atlas.origins[m]
        else:
            base = self.atlas.image(m)
            ox, oy = 0, 0
        left = (
            max(0, min((ox + cx) * 16 + 8 - 144, base.width - 288))
            if base.width >= 288
            else (base.width - 288) // 2
        )
        top = (
            max(0, min((oy + cy) * 16 + 8 - 92, base.height - 184))
            if base.height >= 184
            else (base.height - 184) // 2
        )
        view = base.crop((left, top, left + 288, top + 184)).resize(
            (864, 552), Image.Resampling.NEAREST
        )
        pen = ImageDraw.Draw(view)

        def coord(j: int):
            return (int(t.x[j] + ox) * 16 + 8 - left) * 3, (
                int(t.y[j] + oy) * 16 + 8 - top
            ) * 3

        for a, b in segments(t, i, max(0, t.index(f - self.window))):
            if t.maps[b] == m:
                line = [coord(a), coord(b)]
                pen.line(line, INK, 13)
                pen.line(line, COLORS[t.mode[b]], 7)
        if self.event and self.event[0] <= f <= self.event[2]:
            u, v = coord(t.index(self.event[0]))
            pen.ellipse((u - 19, v - 19, u + 19, v + 19), outline=INK, width=5)
            pen.ellipse((u - 19, v - 19, u + 19, v + 19), outline=WHITE, width=2)
        marker(view, coord(i), col, 1, True)
        frame.paste(view, ZOOM)

    def draw(self, f: int) -> Image.Image:
        frame = self.base.copy()
        d = ImageDraw.Draw(frame)
        trails = Image.new("RGBA", (1060, 1580))
        pen = ImageDraw.Draw(trails)
        heads: Counter = Counter()
        counts = [0, 0, 0, 0]
        for t in self.tracks:
            i = t.index(f)
            if i < 0 or (self.training and f > t.time[-1]):
                continue
            state = (
                3 if t.completion is not None and f >= t.completion else int(t.mode[i])
            )
            counts[state] += 1
            color = COLORS[state]
            pos = self.point(t, i)
            if pos:
                heads[(pos, color)] += 1
            if self.local and (p := self.point(t, i, True)):
                x, y = p
                d.ellipse((x - 6, y - 6, x + 6, y + 6), color, INK, 2)
            left = max(0, t.index(f - self.window))
            for j, k in segments(t, i, left):
                a, b = self.point(t, j), self.point(t, k)
                if a and b and a != b:
                    alpha = max(30, 255 - int(175 * (f - t.time[k]) / self.window))
                    pen.line([a, b], INK + f"{alpha:02x}", 9)
                    pen.line([a, b], COLORS[t.mode[k]] + f"{alpha:02x}", 5)
        glow = (
            trails.resize((265, 395))
            .filter(ImageFilter.GaussianBlur(2))
            .resize(trails.size)
        )
        frame.paste(glow, (0, 0), glow.getchannel("A").point(lambda x: x * 2))
        frame.paste(trails, (0, 0), trails)
        for (pos, c), count in heads.items():
            marker(frame, pos, c, count)
        if self.evaluation:
            self.badges(d, f)
        else:
            for j, count in enumerate(counts):
                label(d, 1040 + j * 275, 49, f"{count:02}", WHITE, 28)
        if not self.local:
            self.region(frame, f)
        self.microscope(frame, f)
        d.rectangle(
            (
                32,
                1623,
                32 + 1403 * (f - self.start) // max(self.end - self.start, 1),
                1627,
            ),
            MINT,
        )
        label(
            d,
            1952,
            1625,
            ("STEP" if self.evaluation else "TICK" if self.training else "FRAME")
            + f"   {f:,} / {self.end:,}",
            WHITE,
            21,
            anchor="rm",
        )
        return frame

    def times(self, stride: int) -> Iterator[int]:
        if stride < 1:
            raise ValueError("Stride must be positive")
        f = self.start
        while f < self.end:
            if self.training or any(
                t.maps[max(0, t.index(f))] >= 0 for t in self.tracks
            ):
                yield f
            # Linger over real interventions. Compress stationary dialogue.
            step = stride
            if self.event and self.event[0] - 60 <= f <= self.event[-1] + 70:
                step = max(1, stride // 8)
            elif not self.training:
                if any(t.mode[t.index(f)] for t in self.tracks):
                    step = max(1, stride // 4)
                elif not any(t.maps[t.index(f)] in (12, 1, 0) for t in self.tracks):
                    step = stride * 3
            f += step
        yield self.end

    def frames(self, stride: int) -> Iterator[Image.Image]:
        if self.evaluation:
            t = self.focus
            assert t.badges is not None
            # Keep the actual decision at each award even when downsampling.
            awards = {int(n) for n in t.time[1:][np.diff(t.badges) > 0]}
            for f in sorted(set(self.times(stride)) | awards):
                frame = self.draw(f)
                for _ in range(45 if f == self.end else 12 if f in awards else 1):
                    yield frame
            return
        for f in self.times(stride):
            yield self.draw(f)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, default=OUT)
    p.add_argument("--trace", type=Path, nargs="+", help="Training .json / .npz files")
    p.add_argument("--stride", type=int, help="Base tick interval")
    p.add_argument("--focus", type=int, help="Lane to follow, one-based")
    args = p.parse_args()
    groups = generations(args.trace) if args.trace else {0: recorded(args.out)}
    args.out.mkdir(parents=True, exist_ok=True)

    def movie():
        atlas = Kanto()
        for tracks in groups.values():
            view = Trails(
                tracks,
                bool(args.trace),
                None if args.focus is None else args.focus - 1,
                atlas,
            )
            if not args.trace and view.event:
                view.world.save(args.out / "kanto_atlas.png")
                view.draw(view.event[1] - 1).save(args.out / "trails_sabotage.png")
                view.draw(view.event[2]).save(args.out / "trails_return.png")
            yield from view.frames(args.stride or (1 if args.trace else 12))

    name = "training_generations" if args.trace else "kanto_ghost_trails"
    encode(args.out / (name + ".mp4"), movie(), SIZE)


if __name__ == "__main__":
    main()
