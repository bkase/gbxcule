"""Render Wave 1 training and the Blood periodic cold boot on a ROM tile atlas."""

from __future__ import annotations

import argparse
import json
from collections import Counter
from collections.abc import Iterator
from functools import lru_cache
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageOps

from tools.haunted_viz import OUT
from tools.haunted_viz.hof import BADGES, GYMS, HOF, WAVE, Campaign, campaign, digest
from tools.haunted_viz.kanto import Kanto
from tools.haunted_viz.media import (
    CORAL,
    FPS,
    GOLD,
    INK,
    LINE,
    MINT,
    MUTED,
    PANEL,
    WHITE,
    encode,
    ghost,
    label,
)
from tools.haunted_viz.traces import DISTRICT, NAMES, Track, read

SIZE = 1920, 1080
SIDE = 924
VIEW = 844, 448
TEAL = "#2fcebd"
VIOLET = "#c5adff"
COLORS = MINT, CORAL, GOLD
# Editorial order. Each cut restarts the clock on a distinct recorded cohort.
LESSONS = {
    "s4": "The stalled policy",
    "s4hud": "Reading the battle HUD",
    "arms": "Testing battle tactics",
    "walk": "Exploring local paths",
    "live1": "First student",
    "live2": "Learning the cursor",
    "holdout": "Unseen seeds",
    "recovery64": "Escaping menu loops",
    "cascade64": "Fighting for Cascade",
    "north64": "Beyond Cerulean",
    "latewalk": "Exploring the cape",
    "northLive": "Learning the way north",
    "northHoldValid": "Testing the northern route",
}
# Positions for city captions on the atlas, relative to the city center.
CAPTIONS = {
    0: (41, 0),
    1: (69, -31),
    2: (0, -68),
    3: (-67, -51),
    4: (-48, 91),
    5: (-30, 69),
    6: (-72, 57),
    7: (-48, -71),
    8: (-48, 0),
    9: (44, 0),
    10: (65, 55),
}
Point = tuple[int, int]


def tint(image: Image.Image, light: str) -> Image.Image:
    return ImageOps.colorize(
        image.convert("L"), "#0a1529", light, blackpoint=24, whitepoint=236
    )


def trails(t: Track) -> np.ndarray:
    """Break at map boundaries, including delayed warp coordinates."""
    dx, dy = np.abs(np.diff(t.x)), np.abs(np.diff(t.y))
    return np.flatnonzero((dx + dy == 1) & (np.diff(t.maps) == 0)) + 1


def halo(frame: Image.Image, xy: Point, color: str, r: int, icon: int = 2):
    x, y = xy
    d = ImageDraw.Draw(frame, "RGBA")
    for a, alpha in ((r + 15, 32), (r + 7, 65), (r, 225)):
        d.ellipse(
            (x - a, y - a, x + a, y + a),
            fill=color + f"{alpha:02x}" if a != r else INK,
            outline=color if a == r else None,
            width=3 if a == r else 1,
        )
    if icon:
        sprite = ghost(color, icon)
        frame.paste(sprite, (x - icon * 6, y - icon * 6), sprite)


class Atlas:
    """Shared full-map art for the film and the report's release cover."""

    def __init__(self, atlas: Kanto):
        self.atlas = atlas
        self.base = Image.new("RGB", (SIDE, SIDE), "#0b1526")
        d = ImageDraw.Draw(self.base)
        for x in range(6, SIDE, 24):
            for y in range(6, SIDE, 24):
                d.point((x, y), "#435973")
        d.rounded_rectangle(
            (0, 0, SIDE - 1, SIDE - 1), radius=18, outline=LINE, width=2
        )
        world = atlas.world().resize((816, 864), Image.Resampling.LANCZOS)
        self.centers = {}
        for area, (x, y) in atlas.origins.items():
            w, h = atlas.image(area).size
            self.centers[area] = self.project(x + w / 32, y + h / 32)
            a, b = self.project(x, y)
            u, v = self.project(x + w / 16, y + h / 16)
            region = world.crop((a - 54, b - 30, u - 54, v - 30))
            self.base.paste(tint(region, "#97b7bc" if area < 11 else "#597d92"), (a, b))
        self.labels = self.base.copy()
        d = ImageDraw.Draw(self.labels)
        for m, (dx, dy) in CAPTIONS.items():
            x, y = self.centers[m]
            color = GOLD if m == 9 else WHITE
            title = "Indigo Plateau" if m == 9 else NAMES[m]
            anchor = "lm" if dx > 0 else "rm" if dx < 0 else "mm"
            d.line((x, y, x + dx, y + dy), fill="#72869a", width=1)
            tx, ty = x + dx, y + dy
            w = len(title) * 11
            left = tx if dx > 0 else tx - w if dx < 0 else tx - w // 2
            d.rounded_rectangle((left - 5, ty - 14, left + w + 5, ty + 14), 5, INK)
            label(d, tx, ty, title, color, 18, anchor=anchor)
        self.path = Image.new("L", (SIDE, SIDE))
        self.last = -1
        self.layer = self.labels.copy()

    @staticmethod
    def project(x: float, y: float) -> Point:
        return round(54 + 2.4 * x), round(30 + 2.4 * y)

    def inside(self, t: Track, i: int) -> bool:
        """The map ID can update a decision before the warp coordinates."""
        m = int(t.maps[i])
        if m < 0:
            return False
        w, h = self.atlas.image(m).size
        return 0 <= t.x[i] < w // 16 and 0 <= t.y[i] < h // 16

    def locate(self, t: Track, i: int) -> Point | None:
        area = int(t.maps[i])
        if area not in self.atlas.origins:
            return self.centers.get(DISTRICT.get(area, -1))
        if not self.inside(t, i):
            return None
        ox, oy = self.atlas.origins[area]
        return self.project(ox + t.x[i] + 0.5, oy + t.y[i] + 0.5)

    def route(
        self,
        t: Track,
        steps: np.ndarray,
        i: int,
        earned: int,
        beat: int,
        finish: bool = False,
    ):
        """Add measured adjacent outdoor moves to a persistent route layer."""
        if i < self.last:
            self.last = -1
            self.path.paste(0, (0, 0, SIDE, SIDE))
            self.layer = self.labels.copy()
        d = ImageDraw.Draw(self.path)
        changed = False
        for j in steps[steps.searchsorted(self.last + 1) : steps.searchsorted(i + 1)]:
            if t.maps[j] not in self.atlas.origins:
                continue
            a, b = self.locate(t, j - 1), self.locate(t, j)
            if a and b:
                d.line([a, b], fill=255, width=3)
                changed = True
        if changed:
            self.layer = self.labels.copy()
            glow = self.path.filter(ImageFilter.GaussianBlur(4))
            self.layer.paste("#18ffc0", (0, 0, SIDE, SIDE), glow)
            self.layer.paste("#8fffd6", (0, 0, SIDE, SIDE), self.path)
        self.last = i
        result = self.layer.copy()
        d = ImageDraw.Draw(result)
        for n, m in enumerate(GYMS, 1):
            x, y = self.centers[m]
            done = earned >= n
            d.ellipse(
                (x - 16, y - 16, x + 16, y + 16),
                GOLD if done else INK,
                outline=INK if done else MUTED,
                width=2,
            )
            label(d, x, y, str(n), INK if done else MUTED, 18, anchor="mm")
        p = self.locate(t, i)
        if p:
            halo(result, p, GOLD if finish else COLORS[t.mode[i]], 21 + beat)
        return result


def timeline(c: Campaign, atlas: Atlas) -> np.ndarray:
    """Accelerate stationary play. Slow down inside selected real interventions."""
    t = c.track
    first_league = c.marks["Full Restore"]
    victory = c.marks["Lorelei"]
    moved = (np.diff(t.x) != 0) | (np.diff(t.y) != 0) | (np.diff(t.maps) != 0)
    # Playback weights only. Displayed numbers always use source time.
    weight = np.diff(t.time) / 4000 + moved * 0.105
    weight[(t.time[1:] > first_league) & (t.time[1:] < victory)] *= 0.24
    stops = {f: 24 for f in c.marks.values()}
    for key in (*c.run["badge_frames"], *c.run["league"], "Parcel delivered"):
        stops[c.marks[key]] = 45
    for key in ("Indigo Center", "PP restored", "HM03", "HM04"):
        stops[c.marks[key]] = 1
    for w, hold in zip(c.windows, c.run["holds"], strict=True):
        if w[1][1] == 4 and hold["map"] in (13, 212, 108, 120):
            for row in w[1:-1]:
                stops[row[0]] = 2 if row[1] == 20 else 1
            stops[w[-1][0]] = 27
        elif w[1][1] == 32 and hold["map"] in (13, 212):
            for row in w[1:-1]:
                stops[row[0]] = 2
            stops[w[-1][0]] = 18
    clock = np.r_[0, np.cumsum(weight)]
    times = t.time[np.searchsorted(clock, np.arange(clock[-1]))]
    # Keep the exact entry, then linger at the first in-bounds observation.
    for f in list(stops):
        i = t.index(f)
        if t.maps[i] < 0 or atlas.inside(t, i):
            continue
        j = i
        while (
            j + 1 < len(t.time)
            and t.maps[j + 1] == t.maps[i]
            and not atlas.inside(t, j)
        ):
            j += 1
        if atlas.inside(t, j):
            stops[int(t.time[j])] = stops[f] - 1
            stops[f] = 1
    stops[int(t.time[0])] = 45
    stops[c.run["hall_frame"]] = 70
    return np.sort(np.r_[times, np.repeat(list(stops), list(stops.values()))])


def shell(training: bool) -> Image.Image:
    frame = Image.new("RGB", SIZE, INK)
    d = ImageDraw.Draw(frame)
    icon = ghost(VIOLET if training else MINT, 4)
    frame.paste(icon, (46, 35), icon)
    label(d, 116, 58, "Haunted Cartridge", WHITE, 42, False)
    label(d, 600, 60, "/   KANTO   +   TILE ATLAS", MUTED, 22)
    label(
        d,
        1870,
        58,
        "01   /   GPU ARCHIVES     •     WAVE 1"
        if training
        else "02   /   BLOOD SM83   •   PERIODIC   /   SRAM 00",
        VIOLET if training else MINT,
        21,
        anchor="rm",
    )
    d.rounded_rectangle((992, 111, 1876, 1034), 20, PANEL, LINE, 2)
    return frame


def hud(
    frame: Image.Image,
    eyebrow: str,
    title: str,
    sub: str,
    color: str,
    stats: list[tuple[str, str]],
    progress: float,
):
    d = ImageDraw.Draw(frame)
    label(d, 1025, 158, eyebrow, color, 21)
    label(d, 1023, 215, title, WHITE, 44 if len(title) < 29 else 36, False)
    label(d, 1025, 268, sub, MUTED, 21)
    for j, (name, value) in enumerate(stats):
        x = 1025 + j * 208
        label(d, x, 914, name, MUTED, 17)
        label(d, x, 956, value, color if j == 0 else WHITE, 27)
    d.rounded_rectangle((1025, 997, 1842, 1003), 3, LINE)
    d.rounded_rectangle((1025, 997, 1025 + round(817 * progress), 1003), 3, color)


class Journey:
    def __init__(self, c: Campaign):
        self.c = c
        self.t = c.track
        self.atlas = Atlas(Kanto())
        self.moves = trails(c.track)
        self.hall = c.run["hall_frame"]
        self.base = shell(False)
        self.swarm = shell(True)
        self.badges = list(c.run["badge_frames"].values())
        self.resumes = np.array([h["resumed"] for h in c.run["holds"]])
        self.attempts = self.t.time[
            np.flatnonzero((np.diff(self.t.maps) != 0) & (self.t.maps[1:] == 245)) + 1
        ]
        self.commits = np.flatnonzero(self.t.mode == 0)
        self.mark_times = list(c.marks.values())
        self.room = lru_cache(maxsize=32)(self._room)

    def _room(self, m: int, training: bool = False):
        atlas = self.atlas.atlas
        image = atlas.image(m)
        width, height = VIEW if not training else (410, 206)
        scale = min((width - 18) / image.width, (height - 18) / image.height, 3.0)
        size = round(image.width * scale), round(image.height * scale)
        tile = tint(image, "#a3b8c8" if training else "#c5d8d2").resize(
            size, Image.Resampling.NEAREST if scale >= 1 else Image.Resampling.LANCZOS
        )
        bg = Image.new("RGB", (width, height), "#0a1524")
        d = ImageDraw.Draw(bg)
        for x in range(4, width, 16):
            for y in range(4, height, 16):
                d.point((x, y), LINE)
        left, top = (width - tile.width) // 2, (height - tile.height) // 2
        bg.paste(tile, (left, top))
        return bg, left, top, 16 * scale

    def detail(
        self, m: int, lanes: list[tuple[Track, np.ndarray, int]], training: bool = False
    ):
        bg, left, top, s = self.room(m, training)
        frame = bg.copy()
        d = ImageDraw.Draw(frame)
        heads: Counter = Counter()
        for t, steps, i in lanes:

            def xy(j: int, t: Track = t) -> Point:
                return round(left + (t.x[j] + 0.5) * s), round(top + (t.y[j] + 0.5) * s)

            first = steps.searchsorted(max(i - (32 if training else 450), 1))
            last = steps.searchsorted(i + 1)
            for j in steps[first:last]:
                if (
                    t.maps[j] != m
                    or not self.atlas.inside(t, j - 1)
                    or not self.atlas.inside(t, j)
                ):
                    continue
                a, b = xy(j - 1), xy(j)
                color = VIOLET if training and not t.mode[j] else COLORS[t.mode[j]]
                d.line([a, b], INK, width=4 if training else 10)
                d.line([a, b], color, width=2 if training else 6)
            if t.maps[i] == m and self.atlas.inside(t, i):
                heads[xy(i), t.mode[i]] += 1
        for ((x, y), mode), count in heads.items():
            if training:
                r = 5 if count == 1 else 10
                col = VIOLET if not mode else COLORS[mode]
                d.ellipse((x - r, y - r, x + r, y + r), col, INK, 2)
                if count > 1:
                    label(d, x, y, str(count), INK, 12, anchor="mm")
            else:
                halo(frame, (x, y), COLORS[mode], 18)
        return frame

    def league(self, f: int):
        """A stable attempt chart during the rapid-cut blackout sequence."""
        view = Image.new("RGB", VIEW, INK)
        d = ImageDraw.Draw(view)
        label(d, 28, 45, "Indigo Plateau   /   League attempts", WHITE, 27, False)
        label(d, 28, 98, "Lead level at each entry to Lorelei’s room", MUTED, 21)
        for n, start in enumerate(self.attempts):
            x = 43 + n * 29
            d.line((x, 154, x, 374), LINE, width=18)
            if f >= start:
                level = int(self.c.level[self.t.index(start)])
                y = 374 - 2 * level
                d.line((x, y, x, 374), TEAL, width=18)
                label(d, x, y - 16, str(level), WHITE, 15, anchor="mm")
            label(d, x, 403, str(n + 1), MUTED, 14, anchor="mm")
        return view

    def draw(self, f: int, beat: int = 0):
        t, c = self.t, self.c
        i = t.index(f)
        j = self.commits[self.commits.searchsorted(i, side="right") - 1]
        m = int(t.maps[i])
        done = sum(b <= f for b in self.badges)
        won = f >= self.hall
        frame = self.base.copy()
        overview = self.atlas.route(t, self.moves, i, done, beat, won)
        frame.paste(overview, (42, 111))
        d = ImageDraw.Draw(frame)
        for n, badge in enumerate(BADGES):
            x = 1061 + n * 106
            col = GOLD if n < done else MUTED
            d.ellipse((x - 18, 789, x + 18, 825), col if n < done else INK, col, 2)
            label(d, x, 807, str(n + 1), INK if n < done else col, 20, anchor="mm")
            label(d, x, 851, badge, col, 17, anchor="mm")

        # Select from the most recent measured event and intervention.
        recent = int(self.resumes.searchsorted(f, side="right"))
        mark = list(c.marks)[
            max(0, np.searchsorted(self.mark_times, f, side="right") - 1)
        ]
        event = c.marks[mark]
        name = NAMES.get(m, "Cold boot")
        yet = f < self.mark_times[0]
        color = MINT
        key = "SM83   /   SCREEN CONTROL"
        title = name if yet else mark
        desc = f"{name}   /   Lead Lv. {c.level[i]}   /   {recent} holds resumed"
        attempt = int(self.attempts.searchsorted(f, side="right"))
        if yet:
            title = "From power-on to Pallet" if m in (-1, 38, 37, 0) else name
        elif mark in c.run["badge_frames"]:
            key = f"BADGE   /   {done:02}     +     {BADGES[done - 1].upper()}"
            title = "Lt. Surge" if mark == "Surge" else mark
            color = GOLD
        elif mark in c.run["league"]:
            key = (
                "CHAMPION   /   VICTORY"
                if mark == "Champion"
                else "ELITE FOUR   /   VICTORY"
            )
            color = GOLD
            desc = (
                f"Attempt {attempt}   /   Lead Lv. {c.level[i]}"
                f"   /   {recent} holds resumed"
            )
        elif won:
            color = GOLD
            key = f"FIRST TEAM   /   $D5A2 = {c.run['teams']}    +    MAP {m}"
            desc = (
                f"{done} badges   /   {attempt} League attempts"
                f"   /   {recent} holds resumed"
            )
        else:
            key = "KANTO   /   FIELD LOG"
        if not won and (f - event > 1200 or yet) and attempt:
            key = "INDIGO PLATEAU   /   LEAGUE"
            title = f"Attempt {attempt:02}"
            color = MINT
        elif f - event > 2500 and not yet and not won:
            key = "SM83   /   SCREEN CONTROL"
            title = name
            color = MINT
            desc = (
                f"Lead Lv. {c.level[i]}   /   {recent} holds resumed"
                f"   /   {done} badges"
            )
        if t.mode[i]:
            w = c.windows[recent]
            row = w[int(np.searchsorted([v[0] for v in w], int(t.time[i])))]
            color = COLORS[t.mode[i]]
            key = "PHYSICAL INPUT   /   GHOST PAUSED"
            title = {
                4: "SELECT   /   Neutral",
                20: "SELECT + Right",
                32: "Left   /   Takeover",
            }.get(row[1], "Human override")
            desc = f"{name}   /   Pad ${row[1]:02X}   →   hJoyInput ${row[2]:02X}"
        elif recent and f - self.resumes[recent - 1] < 30:
            key = "CONTROL RETURNED   /   RELEASE BIT SET"
            color = MINT
            title = "Ghost resumes"
            desc = (
                f"{name}   /   {c.run['holds'][recent - 1]['polls']} intercepted polls"
            )
        if m < 0:
            key = "COLD BOOT   /   ZERO-FILLED SRAM"
            title = "The cartridge takes over"
            desc = "Screen-only policy   /   Scripted interference"
            room = Image.new("RGB", VIEW, INK)
            sprite = ghost(MINT, 16)
            room.paste(sprite, (326, 128), sprite)
        elif 0 < attempt < len(self.attempts) and m != 120:
            room = self.league(f)
        else:
            room = self.detail(m, [(t, self.moves, i)])
        frame.paste(room, (1012, 303))
        hud(
            frame,
            key,
            title,
            desc,
            color,
            [
                ("SOURCE FRAME", f"{f:,}"),
                ("DECISION", f"{c.decisions[j]:,}"),
                ("EXPERT ID", f"{c.expert[j]:03}"),
                ("ACTIVE M", f"{c.active[j]:,}"),
            ],
            f / self.hall,
        )
        return frame

    def training(
        self, key: str, tracks: list[Track], count: int
    ) -> Iterator[Image.Image]:
        """Draw all stored lanes, with close-ups of four frequently sampled rooms."""
        areas = Counter(int(m) for t in tracks for m in t.maps)
        rooms = [m for m, _ in areas.most_common(4)]
        steps = [trails(t) for t in tracks]
        end = int(tracks[0].time[-1])
        for index in np.linspace(0, len(tracks[0].time) - 1, count, dtype=int):
            f = int(tracks[0].time[index])
            lanes = [(t, js, t.index(f)) for t, js in zip(tracks, steps, strict=True)]
            frame = self.swarm.copy()
            d = ImageDraw.Draw(frame)
            overview = self.atlas.labels.copy()
            heads: Counter = Counter()
            pen = ImageDraw.Draw(overview)
            for t, js, i in lanes:
                area = int(t.maps[i])
                location = self.atlas.centers.get(DISTRICT.get(area, area))
                if location:
                    heads[location] += 1
                for j in js[js.searchsorted(max(1, i - 36)) : js.searchsorted(i + 1)]:
                    if t.maps[j] not in self.atlas.atlas.origins:
                        continue
                    a, b = self.atlas.locate(t, j - 1), self.atlas.locate(t, j)
                    if a and b:
                        pen.line([a, b], fill=VIOLET, width=3)
            for (x, y), n in sorted(heads.items(), key=lambda item: item[1]):
                col = VIOLET
                halo(overview, (x, y), col, 14 if n > 1 else 9, 1)
                if n > 1:
                    pen.ellipse((x - 12, y - 12, x + 12, y + 12), col)
                    label(pen, x, y, str(n), INK, 15, anchor="mm")
            frame.paste(overview, (42, 111))
            for n, m in enumerate(rooms):
                x, y = 1012 + 432 * (n % 2), 300 + 275 * (n // 2)
                label(d, x + 10, y + 14, NAMES.get(m, f"Map {m}"), WHITE, 20, False)
                label(
                    d,
                    x + 400,
                    y + 14,
                    str(sum(t.maps[i] == m for t, _, i in lanes)),
                    VIOLET,
                    20,
                    anchor="rm",
                )
                frame.paste(self.detail(m, lanes, True), (x, y + 40))
            for x, s, col in (
                (1025, "Autonomous", VIOLET),
                (1280, "Override", CORAL),
                (1510, "SELECT", GOLD),
            ):
                d.ellipse((x, 845, x + 15, 860), col)
                label(d, x + 27, 853, s, col, 19)
            hud(
                frame,
                f"WAVE 1    /    {key.upper()}",
                LESSONS[key],
                "District totals at left   /   Sampled positions at right",
                VIOLET,
                [
                    ("STEP", f"{f:,}"),
                    ("LANES", str(len(lanes))),
                    ("MAPS NOW", str(len({t.maps[i] for t, _, i in lanes}))),
                    ("OVERRIDES", str(sum(bool(t.mode[i]) for t, _, i in lanes))),
                ],
                f / end,
            )
            yield frame


def frames(journey: Journey, out: Path, stills: bool = False) -> Iterator[Image.Image]:
    delivered = False
    for name in LESSONS:
        if stills and name != "north64":
            continue
        tracks = read(WAVE / "traces" / f"swarm_trace_{name}.npz")
        for n, frame in enumerate(journey.training(name, tracks, 2 * FPS)):
            if name == "north64" and n == FPS:
                frame.save(out / "hof_swarm_learning.png")
            if not stills:
                yield frame
    for n, f in enumerate(
        timeline(journey.c, journey.atlas) if not stills else [journey.hall]
    ):
        frame = journey.draw(int(f), 0 if f == journey.hall else abs(n % 30 - 15) // 4)
        if not delivered and f == journey.hall:
            frame.save(out / "hof_atlas_full.png")
            delivered = True
        yield frame


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--hof", type=Path, default=HOF)
    parser.add_argument("--output", type=Path, default=OUT)
    parser.add_argument("--stills", action="store_true")
    args = parser.parse_args()
    out = args.output
    out.mkdir(exist_ok=True, parents=True)
    journey = Journey(campaign(args.hof))
    stream = frames(journey, out, args.stills)
    if args.stills:
        next(stream)
        return
    path = out / "kanto_hof_journey.mp4"
    probe = encode(path, stream, SIZE, hold=0)
    frames_at = timeline(journey.c, journey.atlas)
    offset = len(LESSONS) * 2 * FPS
    manifest = {
        "rom_sha256": journey.c.run["rom_sha256"],
        "source": "blood_sm83-periodic-00",
        "sha256": digest(path),
        "stream": probe,
        "training": {key: i * 2 * FPS for i, key in enumerate(LESSONS)},
        "milestones": [
            dict(name=k, source=f, movie_frame=offset + int(frames_at.searchsorted(f)))
            for k, f in journey.c.marks.items()
        ],
    }
    path.with_suffix(".json").write_text(json.dumps(manifest, indent=2) + "\n")


if __name__ == "__main__":
    main()
