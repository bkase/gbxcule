"""Haunted Neural Red. Animation samples follow the Blood timeline."""

import argparse
import subprocess
import time
from math import cos, pi, sin
from pathlib import Path

import numpy as np
from PIL import Image
from props import cartridge, handheld, route_pad, seed_die, setup, silicon
from studio import (
    BLUE,
    GOLD,
    INK,
    MINT,
    NIGHT,
    PAPER,
    PINK,
    RED,
    ROOT,
    WHITE,
    Studio,
    at,
    scale,
)

SAMPLES = [
    5540,
    5620,
    11513,
    11660,
    14120,
    27740,
    24942,
    16240,
    96855,
    129871,
    16742,
    25120,
    1493080,
    1493400,
    1497880,
    1546900,
    1588000,
    1703392,
    1783900,
    1798400,
    1834120,
    1868700,
    2095888,
    2195610,
    2254110,
    2301112,
    2342700,
    2361030,
    2418820,
    2464400,
    2477550,
    2495556,
    2521300,
    2522700,
    3352570,
    3356097,
    3376780,
    3381880,
    3388000,
    3394110,
    3396600,
    3402750,
    3403600,
    3408200,
]
BACKS = [
    0,
    6,
    3,
    0,
    4,
    5,
    0,
    2,
    1,
    4,
    3,
    0,
    1,
    4,
    5,
    6,
    6,
    5,
    4,
    0,
    0,
    3,
    0,
    1,
    2,
    4,
    6,
    3,
    0,
    2,
]
SWIPES = {3, 5, 7, 10, 11, 12, 14, 17, 20, 22, 24, 26, 29}


class Film(Studio):
    def __init__(self, width=1920, height=1080):
        super().__init__(width, height)
        setup(self)
        self.get_decision()
        self.cuts = [
            i for i in range(1, 3600) if self.frames[i][0] != self.frames[i - 1][0]
        ]
        self.wipes = [self.cuts[i - 1] for i in SWIPES]
        self.labels = [
            "WAIT",
            "A",
            "B",
            "START",
            "UP",
            "DOWN",
            "LEFT",
            "RIGHT",
            "SELECT",
            "SELECT + RIGHT",
        ]
        self.mask = self.trace["inputs"]

    def ease(self, v, k=0):
        return self.curves[min(1000, max(0, round(v * 1000)))][k]

    def reveal(self, start, length=0.57, k=0):
        return self.ease((self.sec - start) / length, k)

    def bar(
        self,
        x,
        y,
        w,
        h,
        text,
        base=INK,
        c=PAPER,
        face=2,
        ang: float = 0,
        appear: float = 1,
    ):
        if appear <= 0:
            return
        self.rect(x, y, w * appear, h, base, ang)
        if appear > 0.6:
            self.type(
                text,
                x,
                y - 1,
                w - h * 0.74,
                c,
                face,
                ang,
                (appear - 0.6) * 2.5,
                size=114,
            )

    def burst(self, x, y, size, c=WHITE, ang: float = 0):
        if size < 1:
            return
        for j in range(2):
            self.rect(x, y, size, size * 0.164, c, j * 90 + ang)
            self.rect(x, y, size * 0.52, size * 0.33, c, j * 90 + ang)

    def title(
        self,
        txt,
        x,
        y,
        w,
        h,
        c=PAPER,
        n=0,
        face=0,
        ang: float = 0,
        shade=None,
        e=None,
        vert=False,
    ):
        a = self.rise[n] if e is None else e
        if a < 0.01:
            return
        drift = 1 - a
        # Add a small squash on arrival and pull the type into the outgoing wipe.
        h *= 1 - 0.22 * drift + 0.04 * (self.kick - 1)
        w *= 1 + 0.08 * self.exit
        x -= 140 * self.exit
        x -= 0 if vert else 164 * drift
        y += drift * (110 if vert else 30)
        alpha = min(1, a * 1.6)
        ang -= drift * 6
        if shade:
            self.type(txt, x + 7, y + 11, w, shade, face, ang, alpha, height=h)
        self.type(txt, x, y, w, c, face, ang, alpha, height=h)

    def ghost(self, x, y, w, c, ang: float = 0, opacity: float = 1):
        self.panel(
            at(x - 960, y - 540, rz=ang), w, w * 13 / 19, c, opacity, "ghost", hud=True
        )

    def tape(self, x, y, w, text, angle=0, c=GOLD, fg=INK, start: float = 0):
        a = self.reveal(start, 0.56)
        self.bar(x, y, w, 72, text, c, fg, 2, angle, a)

    def lcdcase(self, m, w, src, pal=0, c=INK):
        h = w * 0.9
        self.box(m, w + 52, h + 52, 48, 22, c)
        self.box(m @ at(0, 0, 23), w + 22, h + 22, 12, 5, NIGHT)
        self.screen(m @ at(0, 0, 30), w, src, pal)

    def wall(self, m, t, dim: float = 1, cols=15, rows=9):
        for j in range(rows):
            for i in range(cols):
                a = i - (cols - 1) * 0.5
                b = j - (rows - 1) * 0.5
                k = (i + cols * j) * 17
                n = k % len(SAMPLES)
                start = SAMPLES[n]
                src = start + int((t * 90 + k) % 215)
                tile = m @ at(
                    a * 317, b * 288, -9 * a * a + 13 * sin(2 * t + n), 0, a * 2.1
                )
                self.box(tile, 310, 280, 20, 9, "302943", 0.35)
                self.screen(tile @ at(0, 0, 11), 286, src, (k // 2) % 4, dim)

    def render(self, f):
        idx, t, _duration, u, v, out, bounce, *self.rise = self.frames[f]
        k = int(idx)
        self.sec = t
        self.kick = bounce
        self.exit = out if k + 1 in SWIPES else 0.0
        self.flash = 0
        self.start(
            f,
            BACKS[k],
            *{
                0: (1400, 400),
                1: (480, 360),
                2: (1410, 488),
                5: (1360, 480),
                7: (890, 550),
                12: (525, 500),
                13: (940, 440),
                15: (560, 560),
                17: (1390, 668),
                19: (975, 485),
                21: (1300, 525),
                23: (1280, 396),
                25: (1290, 530),
                26: (1420, 474),
                27: (1400, 500),
                29: (1380, 459),
            }.get(k, (960, 540)),
        )
        if k < 3:
            self.opening(k, t, u, v)
        elif k < 7:
            self.parallel(k, t, u, v)
        elif k < 11:
            self.rates(k, t, u, v)
        elif k < 18:
            self.cabin(k, t, u, v)
        elif k < 22:
            self.recall(k, t, u, v)
        elif k < 24:
            self.deploy(k, t, u, v)
        else:
            self.league(k, t, u, v)
        swipe = 0
        for cut in self.wipes:
            if -6 <= f - cut <= 6:
                swipe = (f - cut + 6) / 12
        fade = min(1, 0.55 + 0.45 * f / 5, max(0, (3598 - f) / 10))
        return self.draw(swipe, self.flash, fade)

    def opening(self, k, t, u, v):
        if k == 0:
            # Macro move across the molded buttons followed by a rack out to the LCD.
            step = self.ease((t - 1.22) / 2.46, 1)
            size = 3.34 - 0.53 * v - 1.94 * step
            m = at(
                383 + 7 * step,
                38 - 38 * step,
                0,
                -27 + 21 * step,
                -24 + 9 * step,
                -9 + 17 * step,
                size,
            )
            handheld(
                self,
                m @ at(-182 * (1 - step), -180 * (1 - step)),
                528 + min(156, t * 43),
            )
            self.bar(
                333, 167, 448, 60, "GBxCuLE  /  01", GOLD, INK, 2, -3, self.rise[1]
            )
            self.title("HANDS", 451, 441, 716, 245, PAPER, 2, 4, -4, INK)
            self.title("OFF.", 371, 696, 558, 255, GOLD, 5, 4, -4, INK)
            self.type(
                "COLD BOOT   /   BLANK SRAM",
                415,
                921,
                610,
                PAPER,
                2,
                -2,
                self.reveal(2.1),
                size=110,
            )
            self.ghost(727, 682 + 9 * sin(t * 5), 140 * self.reveal(1.7), PAPER, 8)
        elif k == 1:
            m = at(-436, 165, 0, -2, 12 - 16 * v, -9 + 7 * v, 1.5 + 0.23 * v)
            handheld(self, m, 5505 + min(512, 226 * t), pal=0)
            self.title("WHO'S", 1394, 330, 770, 245, PAPER, 1, 4, -4, INK)
            self.title("PLAYING?", 1390, 596, 907, 245, GOLD, 4, 4, -4, INK)
            self.tape(1428, 823, 627, "POKÉMON RED   /   PYBOY", -3, INK, PAPER, 0.55)
            self.burst(1766, 119, 73 * self.rise[6], PAPER, t * 16)
        else:
            m = at(
                449,
                -5 + 19 * sin(t * 1.6),
                0,
                -12 + 16 * v,
                -112 + 93 * self.reveal(0, 1.1) + 10 * u,
                15 - 6 * v,
                1.05 + 0.04 * u,
            )
            cartridge(self, m)
            self.title("HAUNTED", 521, 322, 891, 240, INK, 1, 4, -4)
            self.title("NEURAL", 508, 568, 870, 249, PAPER, 3, 4, -4, INK)
            self.title("RED", 340, 819, 505, 230, RED, 5, 4, -4, INK)
            self.tape(369, 116, 530, "THE CARTRIDGE", -4, INK, PAPER, 0.06)
            self.ghost(790, 782 + 10 * sin(t * 4), 195 * self.rise[7], INK, -4)
            for i, (x, y) in enumerate(
                [(1609, 85), (1002, 283), (1736, 926), (1104, 950)]
            ):
                self.burst(
                    x,
                    y,
                    (64 + 22 * sin(t * 5 + i)) * self.rise[6],
                    WHITE,
                    12 * t + 10 * i,
                )
            self.flash = 0.35 * max(0, 1 - 6 * t)

    def parallel(self, k, t, u, v):
        if k == 3:
            # An array of different excerpts from one checked run illustrates the batch.
            m = at(-120 * u, 65 * u, 0, 13 * u, 18 * u, -4 - 9 * u, 2.83 - 2.26 * v)
            self.wall(m, t, 0.99)
            self.rect(960, 536, 2280, 206, INK, -5, self.rise[6] * 0.96)
            self.title("ONE GAME BOY?", 960, 522, 1310, 156, PAPER, 8, 4, -5)
        elif k == 4:
            self.wall(
                at(-210 * u, 95 * u, 0, 0, 13 - 18 * u, -12 + 11 * u, 0.56 - 0.14 * u),
                t + 3.8,
                0.41,
                17,
                11,
            )
            self.rect(960, 540, 2050, 1210, NIGHT, 0, 0.51)
            self.tape(949, 218, 636, "PARALLEL EMULATORS", -3, GOLD, INK)
            num = round(32768 * self.reveal(0.15, 2.2, 3))
            self.title(f"{num:,}", 952, 555, 1450, 494, PAPER, 2, 0, -3, INK)
            self.title("GAME BOYS", 965, 888, 815, 119, GOLD, 6, 1, -3, INK)
        elif k == 5:
            for j in range(18):
                for side in [-1, 1]:
                    a = at(437, 0, 0, -28, 15, -13)
                    d = (t * 550 + j * 50) % 1510
                    self.box(
                        a @ at(side * (470 + d), j * 49 - 428, 0),
                        379,
                        5,
                        3,
                        0,
                        MINT if j % 3 else GOLD,
                    )
            silicon(
                self,
                at(
                    444,
                    16,
                    0,
                    -40 + 24 * v,
                    34 - 42 * u,
                    -28 + 20 * v,
                    0.84 + 0.065 * u,
                ),
            )
            self.tape(342, 200, 493, "DGX SPARK  /  GB10", -3, MINT, INK, 0.05)
            self.title("ONE GPU", 513, 411, 855, 268, PAPER, 1, 4, -3, INK)
            self.title(
                "1 THREAD", 468, 666, 745, 165, MINT, 4, 4, -3, INK, e=self.reveal(1.96)
            )
            self.title(
                "1 GAME BOY",
                496,
                843,
                802,
                160,
                GOLD,
                7,
                4,
                -3,
                INK,
                e=self.reveal(2.55),
            )
        else:
            # Dots trace data in GPU memory around the loop.
            orbit = at(0, 5, 0, -26 + 5 * sin(t), 6 * cos(t), -5)
            for j in range(120):
                a = j * 2 * pi / 120
                dot = orbit @ at(718 * cos(a), 377 * sin(a), 0)
                lit = (j - t * 31) % 30 < 6
                self.box(
                    dot,
                    19 if lit else 9,
                    19 if lit else 9,
                    13,
                    0,
                    MINT if lit else "536580",
                )
            silicon(self, orbit @ at(0, 0, 0, 0, 0, 7 * t, 0.515))
            for i, (word, x, y, c) in enumerate(
                [
                    ("EMULATE", -661, -155, GOLD),
                    ("REWARD", 456, -287, PAPER),
                    ("UPDATE", 680, 134, MINT),
                    ("ACT", -486, 247, RED),
                ]
            ):
                r = self.reveal(i * 0.63, 0.68)
                n = orbit @ at(
                    x, y, 35 + 46 * r + 9 * sin(t * 3.0 + i), 0, 0, 4, 0.72 + 0.28 * r
                )
                self.box(n, 424, 128, 55, 24, INK)
                self.panel(n @ at(0, 0, 29), 395, 103, c if r > 0.5 else "534e67")
                self.type(
                    word,
                    0,
                    -2,
                    min(328, 58 * len(word)),
                    INK if r > 0.5 else PAPER,
                    1,
                    world=n @ at(0, 0, 31),
                )
            self.title("THE ENTIRE RL LOOP", 960, 110, 1280, 141, PAPER, 0, 4)
            self.tape(
                961, 991, 908, "BLOOD + CUDA   /   GPU RESIDENT", 0, MINT, INK, 2.14
            )

    def rates(self, k, t, u, v):
        if k == 7:
            self.tape(963, 153, 816, "FULL PPO TRAINING   /   GB10", -2, INK, PAPER)
            num = round(140403 * self.reveal(0.11, 1.74, 3))
            self.title(f"{num:,}", 953, 461, 1454, 415, PAPER, 1, 0, -2, INK)
            self.title("STEPS PER SECOND", 963, 777, 1334, 143, GOLD, 4, 1, -2, INK)
            self.bar(
                959,
                944,
                1520,
                63,
                "FRESH START  /  EMULATOR ONLY   147,850 STEPS/S  •  3.55M FPS",
                INK,
                PAPER,
                2,
                0,
                self.reveal(1.64),
            )
        elif k == 8:
            self.title("1 STEP", 427, 324, 633, 210, INK, 0, 4, -4)
            self.title("24 FRAMES", 520, 546, 837, 193, RED, 3, 4, -4)
            self.tape(483, 763, 732, "8 HELD   +   16 RELEASED", -4, INK, PAPER, 0.5)
            for i in range(24):
                a = self.reveal(0.035 * i, 0.6)
                m = at(
                    216 + (i % 6) * 114,
                    (i // 6 - 1.5) * 178,
                    -635 * (1 - a),
                    -13,
                    -18,
                    -6,
                    a,
                )
                if a < 0.01:
                    continue
                self.box(m, 102, 142, 26, 10, RED if i < 8 else INK)
                self.type(f"{i + 1:02d}", 0, 0, 70, PAPER, 2, world=m @ at(0, 0, 15))
        elif k == 9:
            self.wall(
                at(0, 0, 0, -24 + 10 * u, 0, -8 + 5 * u, 0.55 + 0.05 * u), t, 0.38
            )
            self.rect(960, 540, 2000, 1100, NIGHT, 0, 0.65)
            self.tape(960, 175, 662, "140,403 STEPS/S  ×  24", -3, GOLD, INK)
            # Land each digit on its syllable, then let the suffix ring.
            for letter, x, width, delay in (
                ("3", 324, 302, 0.00),
                (".", 550, 74, 0.27),
                ("3", 784, 294, 0.60),
                ("7", 1081, 252, 0.98),
                ("M", 1451, 443, 1.64),
            ):
                spring = self.reveal(delay, 0.91, 2)
                h = 117 if letter == "." else 485
                y = 515 - (x - 690) * 0.054 + (180 if letter == "." else 0)
                self.title(
                    letter,
                    x,
                    y,
                    width * spring,
                    h * spring,
                    GOLD if letter == "M" else PAPER,
                    face=0,
                    ang=-3,
                    shade=INK,
                    e=spring,
                    vert=True,
                )
            self.title(
                "EMULATED FRAMES / SEC",
                962,
                855,
                1414,
                133,
                PAPER,
                6,
                4,
                -3,
                INK,
                e=self.reveal(1.74),
                vert=True,
            )
            self.burst(1712, 179, 101 * self.reveal(1.65), MINT, t * 24)
        elif k == 10:
            m = at(-445, 0, 0, -12, 20 - 13 * v, -9, 0.94)
            self.coin(m, 424, 70, 26, INK)
            self.coin(m @ at(0, 0, 39), 390, 14, 6, PAPER)
            for j in range(60):
                tick = m @ at(0, 0, 47, rz=j * 6)
                self.panel(
                    tick @ at(0, -342), 10 if j % 5 else 19, 30 if j % 5 else 67, INK
                )
            hours = 15.6 * (0.5 - 0.5 * cos(pi * min(1, t / 3.32)))
            for j, (r, c) in enumerate([(hours * 30, INK), (hours * 360, RED)]):
                self.box(
                    m @ at(0, 0, 58 + 16 * j, rz=r) @ at(0, -91 - 38 * j),
                    28,
                    248 + 73 * j,
                    14,
                    6,
                    c,
                )
            self.coin(m @ at(0, 0, 87), 34, 15, 5, RED)
            self.title("15.6 HRS", 1363, 377, 889, 281, INK, 1, 4, -4)
            self.title("IN 1 SEC", 1375, 640, 840, 218, PAPER, 4, 4, -4, INK)
            self.tape(1364, 853, 742, "COMBINED   /   AT 60 FPS", -4, INK, PAPER, 0.71)

    def training_card(self, n, t, x, y, ang, a, src, tag, c):
        # Stagger the deal and turn the foil cards in the light.
        if a < 0.002:
            return
        m = at(
            x - 960,
            y - 540 + 610 * (1 - a),
            -85 - 500 * (1 - a),
            -7 + 3 * sin(t + n),
            72 * (1 - a) + sin(t + n) * 7,
            ang - 28 * (1 - a),
            0.98,
        )
        self.box(m, 546, 699, 26, 12, c)
        self.box(m @ at(0, 0, 12), 519, 670, 7, 3, INK)
        self.type(
            ["EXPLORE", "TEACH", "CORRECT"][n],
            0,
            -268,
            383,
            c,
            4,
            world=m @ at(0, 0, 17),
            height=81,
        )
        self.screen(m @ at(0, 5, 18), 478, src, n + 1)
        self.type(tag, 0, 277, 434, PAPER, 2, world=m @ at(0, 0, 18), size=114)

    def cabin(self, k, t, u, v):
        if k == 11:
            self.title("TRAINING THE GHOST", 956, 129, 1340, 145, PAPER, 0, 4, -2)
            self.training_card(
                0,
                t,
                370,
                571,
                -7,
                self.reveal(0.08, 0.85),
                3351560 + int(t * 465),
                "MILLIONS OF STEPS",
                GOLD,
            )
            self.training_card(
                1,
                t,
                950,
                565,
                -1,
                self.reveal(1.78, 0.86),
                2521470 + min(803, max(0, int((t - 1.85) * 190))),
                "SELECT DEMOS",
                MINT,
            )
            self.training_card(
                2,
                t,
                1530,
                574,
                7,
                self.reveal(3.93, 0.86),
                2476820 + int(t * 180),
                "REPLAY FAILURES",
                RED,
            )
            self.type(
                "REINFORCEMENT LEARNING   +   SUPERVISED CORRECTIONS",
                960,
                1008,
                1232,
                PAPER,
                2,
                alpha=self.reveal(4.03),
                size=92,
            )
        elif k == 12:
            self.lcdcase(
                at(-449, 6, 0, 6 - 8 * v, 16 - 10 * v, -8 + 5 * v, 0.95 + 0.05 * u),
                800,
                1493020 + u * 121,
                0,
            )
            self.tape(1327, 217, 670, "S.S. ANNE   /   KANTO", -4, INK, PAPER)
            self.title("CAPTAIN'S", 1404, 444, 839, 229, INK, 1, 4, -4)
            self.title("CABIN", 1322, 710, 713, 284, RED, 4, 4, -4)
            self.ghost(1769, 776 + 12 * sin(t * 4), 117 * self.rise[7], INK, 9)
        elif k == 13:
            # The same cabin screen feeds both choices in the memory intervention.
            src = 1493139 if t > 1.79 else int(1492660 + min(1, t / 1.16) * 283)
            if t > 1.79 and t < 2.08:
                self.flash = 0.14 * (1 - (t - 1.79) / 0.29)
            self.lcdcase(
                at(0, 29, 0, 2 * cos(t), 5 * sin(t * 2), -3 + 3 * v), 732, src, 0
            )
            self.title("SAME ROOM.", 960, 114, 754, 125, PAPER, 0, 4, -1)
            self.tape(960, 984, 602, "AFTER LEARNING CUT", 0, INK, GOLD, 0.41)
            for i, (x, txt, st, c) in enumerate(
                [(298, "UP?", 3.43, GOLD), (1617, "DOWN?", 4.53, MINT)]
            ):
                a = self.reveal(st, 0.45)
                self.title(txt, x, 557, 382 + 94 * i, 182, c, 0, 4, -5, INK, e=a)
                if a > 0.02:
                    y = 343 - 17 * sin(6 * t) if i == 0 else 767 + 17 * sin(6 * t)
                    self.rect(x, y, 45, 139 * a, c)
                    for j in (-1, 1):
                        self.rect(
                            x + j * 36,
                            y + (2 * i - 1) * 39,
                            130 * a,
                            43,
                            c,
                            -(2 * i - 1) * j * 45,
                        )
        elif k == 14:
            self.title("16 BITS", 960, 237, 900, 286, PAPER, 0, 4, -3, INK)
            self.tape(
                960, 905, 934, "PERSISTENT MEMORY   /   SRAM 04", 0, MINT, INK, 0.46
            )
            code = self.bits
            for i in range(16):
                a = self.reveal(0.14 + i * 0.067, 0.66)
                if a < 0.01:
                    continue
                x = (i - 7.5) * 107
                v1 = int(code[i]) if a > 0.6 else 0
                high = int(code[i]) * a
                m = at(
                    x,
                    72 + 38 * (1 - high),
                    -55 + 66 * high,
                    -16 + 9 * high + 138 * (1 - a),
                    0.019 * x,
                    0,
                    a,
                )
                self.box(m, 98, 172, 87, 13, "1c243e")
                self.box(m @ at(0, 0, 44), 86, 157, 14, 6, MINT if v1 else "445070")
                self.type(
                    str(v1),
                    0,
                    -5,
                    48,
                    INK if v1 else PAPER,
                    2,
                    world=m @ at(0, 0, 53),
                    size=104,
                )
                self.box(m @ at(0, 100, 8), 14, 26, 18, 3, "fbd157")
            self.type(
                "SET   /   HOLD   /   RESET",
                960,
                448,
                643,
                MINT,
                2,
                alpha=self.rise[8],
                size=90,
            )
        else:
            # Each tile represents one trial, ordered by result.
            keep = k == 17
            if k == 16:
                self.sec = t + 2.9
                self.rise = [1.0] * 16
            self.title("NEXT DECK", 510, 192, 808, 165, PAPER, 0, 4, -3)
            self.title("REACHED", 454, 363, 705, 158, PAPER, 1, 4, -3)
            self.tape(
                465,
                540,
                716,
                "MEMORY INTACT" if keep else "MEMORY ERASED",
                -3,
                MINT if keep else RED,
                INK if keep else WHITE,
            )
            n = round(144 * self.reveal(0.14, 1.01, 3)) if keep else 1
            self.title(
                str(n) + "/144",
                501,
                788,
                793,
                272,
                MINT if keep else GOLD,
                3,
                0,
                -3,
                INK,
            )
            m = at(
                455,
                -35,
                0,
                -16,
                (-15 + 10 * u) if k == 15 else (-5 + 6 * u),
                7 - 8 * u,
                0.99,
            )
            for i in range(144):
                a = 1 if keep or k == 16 else self.reveal((i // 12) * 0.047, 0.59)
                if a < 0.01:
                    continue
                hit = i < n
                z = 38 if hit else 0
                p = m @ at(
                    (i % 12 - 5.5) * 63,
                    (i // 12 - 5.5) * 63,
                    z - 104 * (1 - a),
                    0,
                    0,
                    0,
                    a,
                )
                self.box(p, 53, 53, 48 + z, 9, "136960" if hit else "29253f")
                self.panel(p @ at(0, 0, 26 + z / 2), 40, 40, MINT if hit else "76314b")
                if hit:
                    self.panel(p @ at(0, 0, 28 + z / 2), 29, 20, INK, key="ghost")
            self.type("GPU TEST   /   300 DECISIONS", 1397, 970, 725, PAPER, 2, size=97)

    def get_decision(self):
        # Recover the policy's actual top-1 scores and winning action in the cabin.
        with np.load("tools/haunted_neural_rl/checkpoint/memory.npz") as z:
            w = dict(z)
        i = int(np.searchsorted(self.trace["frame"], 1493139))
        obs = self.trace["obs"][i]
        self.bits = np.unpackbits(self.trace["latches"][i - 1], bitorder="little")
        coarse = (obs[w["coarse_cols"]] == w["coarse"]).sum(axis=1)
        coarse += 6 * (self.bits == w["context"]).sum(axis=1)
        coarse[w["context"][:, 0] != self.bits[0]] = -1
        expert = coarse.argmax()
        assert expert + 14 == self.trace["expert"][i] == 20
        scores = (obs[w["cols"][expert]] == w["keys"][expert]).sum(axis=1)
        row = scores.argmax()
        hidden = (w["value"][expert, row] @ w["up"][expert] >= 0).astype("i2")
        output = hidden @ w["head"][expert]
        assert (
            len(scores) == 64 and int(output.argmax()) == self.trace["action"][i] == 5
        )
        self.hits = scores
        self.weights = w["up"][expert]

    def recall(self, k, t, u, v):
        if k == 18:
            # 37 × 60 = 2,220 experts. Lift the winner out of the directory.
            winner = 20
            a = self.reveal(1.8, 1.0, 1)
            m = at(430, -17, 0, -24 + 14 * v, 22 - 29 * u, 9 - 12 * u, 0.57 + 0.067 * v)
            for i in range(2220):
                j = i % 60
                row = i // 60
                x = (j - 29.5) * 21.5
                # Rotate the first directory row into the foreground of the grid.
                y = ((row + 18) % 37 - 18) * 33.0
                x = (((j + 9) % 60) - 29.5) * 21.5
                wave = sin(j * 0.29 + row * 0.35 - t * 3.4)
                z = 55 * wave + 10
                hit = i == winner
                p = m @ at(
                    x,
                    y,
                    z if not hit else 26 + 268 * a,
                    0,
                    0,
                    0,
                    1 if not hit else 1 + 5 * a,
                )
                c = (
                    GOLD
                    if hit
                    else (
                        "1ea497"
                        if wave > 0.73
                        else "20596c"
                        if wave > 0.19
                        else "233955"
                    )
                )
                self.box(p, 17, 27, 29, 0, c)
                if hit:
                    self.panel(p @ at(0, 0, 16), 15, 10, INK, key="ghost")
            self.tape(478, 185, 785, "138 BYTES IN   /   16 STATE BITS", -3, MINT, INK)
            count = round(2220 * self.reveal(0.18, 1.45, 3))
            self.title(f"{count:,}", 500, 451, 822, 355, PAPER, 1, 0, -3, INK)
            self.title("EXPERTS", 496, 732, 786, 203, GOLD, 3, 4, -3, INK)
            self.type(
                "SCREEN INPUT   /   ZERO GAME WRAM READS",
                512,
                929,
                824,
                PAPER,
                2,
                alpha=self.rise[8],
                size=98,
            )
            self.bar(
                1406, 980, 540, 69, "EXPERT 20", INK, GOLD, 3, 0, self.reveal(2.54)
            )
        elif k == 19:
            a = self.reveal(1.12, 0.97, 1)
            m = at(418, -12, 0, -31 + 11 * v, 24 - 11 * u, 6, 0.85)
            who = self.hits.argmax()
            for i, count in enumerate(self.hits):
                high = float(count) * 4.8 * self.reveal((i % 8 + i // 8) * 0.05, 0.62)
                sel = i == who and a > 0.5
                height = 25 + high + (125 * a if i == who else 0)
                p = m @ at((i % 8 - 3.5) * 102, (i // 8 - 3.5) * 103, height / 2)
                self.box(
                    p @ scale(1, 1, height), 86, 88, 1, 0, GOLD if sel else "4272ca"
                )
                self.panel(
                    p @ at(0, 0, height / 2 + 1), 83, 85, GOLD if sel else "84a8ee"
                )
                self.type(
                    str(count),
                    0,
                    0,
                    50 if count > 9 else 27,
                    INK,
                    2,
                    world=p @ at(0, 0, height / 2 + 2),
                    size=92,
                )
            self.tape(430, 179, 648, "MODERN HOPFIELD", -4, GOLD, INK)
            self.title("64 KEYS", 480, 415, 775, 255, PAPER, 2, 4, -4, INK)
            self.title(
                "1 MATCH", 496, 658, 809, 213, GOLD, 4, 4, -4, INK, e=self.reveal(0.86)
            )
            self.bar(
                493,
                882,
                790,
                79,
                "41 / 70 MATCHED   >   DOWN",
                INK,
                MINT,
                2,
                -3,
                self.reveal(1.95),
            )
        elif k == 20:
            self.title("TERNARY WEIGHTS", 960, 160, 1250, 163, PAPER, 1, 4, -3)
            # The exact 24 × 32 input projection appears on the back wall.
            for i in range(24):
                for j in range(32):
                    val = int(self.weights[i, j])
                    self.box(
                        at(
                            (j - 15.5) * 79,
                            (i - 11.5) * 70,
                            -585 + 22 * sin(i + 0.3 * j + t),
                        ),
                        61,
                        45,
                        12,
                        0,
                        ["331f37", "192032", "11323d"][val + 1],
                    )
            for i, (number, c, st) in enumerate(
                [("-1", RED, 0.99), ("0", PAPER, 2.19), ("+1", MINT, 3.17)]
            ):
                a = self.reveal(st, 0.71)
                r = at(
                    (i - 1) * 537,
                    25 + 28 * sin(3 * t + i),
                    -135 + 160 * a,
                    16 - 16 * a + 4 * sin(t + i),
                    (1 - a) * 155 + 12 * cos(t + i),
                    -8 + 4 * i,
                    0.45 + 0.55 * a,
                )
                self.coin(r, 224, 88, 18, c if a > 0.08 else "26243b", 1.1)
                self.coin(r @ at(0, 0, 44), 201, 11, 5, INK, 0.72)
                self.coin(
                    r @ at(0, 0, 49), 191, 8, 4, c if a > 0.08 else "37354f", 0.72
                )
                if a > 0.45:
                    self.type(
                        number,
                        0,
                        -10,
                        235 if i != 1 else 142,
                        INK,
                        0,
                        world=r @ at(0, 0, 55),
                        height=234,
                    )
                else:
                    self.panel(r @ at(0, 0, 55), 187, 128, INK, key="ghost")
            self.type(
                "24 INPUTS    /    32 HIDDEN UNITS    /    8 ACTIONS",
                960,
                953,
                1315,
                PAPER,
                2,
                alpha=self.rise[7],
                size=91,
            )
        else:
            # Let the parts align, then snap the cartridge shut.
            a = self.reveal(1.53, 1.08, 1)
            m = at(
                336 + 135 * a,
                -5,
                0,
                -13 + 16 * v,
                57 - 69 * a + 2 * sin(t),
                -8 + 17 * a,
                0.87 + 0.2 * a,
            )
            cartridge(self, m, (1 - a) * (450 + 30 * u))
            self.tape(409, 221, 604, "MBC5 CARTRIDGE", -4, INK, PAPER)
            self.title("8 MiB", 397, 505, 646, 344, RED, 3, 4, -4, INK)
            self.title("ROM", 326, 783, 509, 184, INK, 5, 4, -4)

    def deploy(self, k, t, u, v):
        if k == 22:
            # Schematic slices of work between frame deadlines.
            m = at(
                -475, -110, 0, -19 - 6 * sin(1.3 * t), 18 - 19 * u, -15 + 9 * v, 0.74
            )
            silicon(self, m, True)
            self.tape(1340, 137, 739, "ON THE GAME BOY CPU", -4, GOLD, INK)
            self.title("IDLE TIME", 1356, 347, 845, 234, PAPER, 1, 4, -4, INK)
            self.title(
                "TO THINK", 1348, 565, 821, 194, MINT, 3, 4, -4, INK, e=self.reveal(1.4)
            )
            a = self.reveal(1.63, 2.3, 3)
            for j in range(6):
                x = 166 + j * 268
                y = 857
                game = 118 + 36 * sin(j * 7)
                self.rect(x + 128, y, 256, 69, "38354c")
                self.rect(x + game / 2, y, game, 69, RED)
                work = (254 - game) * max(0, min(1, a * 6 - j))
                if work > 0:
                    self.rect(x + game + work * 0.5, y, work, 69, MINT)
                self.rect(x - 6, y, 4, 110, "696886")
            for j, (word, c) in enumerate([("GAME LOGIC", RED), ("INFERENCE", MINT)]):
                self.rect(191 + 407 * j, 966, 27, 27, c)
                self.type(word, 387 + 407 * j, 965, 289, PAPER, 2, size=86)
            self.type("SLICED ACROSS FRAMES", 1458, 966, 571, "a3a1ba", 2, size=86)
            if t > 4.2:
                a = self.reveal(4.23, 0.8)
                self.bar(
                    1356, 743, 708, 63, "JOYPAD   /   BUTTON OUT", GOLD, INK, 2, -3, a
                )
        else:
            # Exact SELECT and SELECT + Right interval in the final post-warden trace.
            f = 2152900 + int((t - 0.14) * 84)
            i = np.searchsorted(self.trace["frame"], f, side="right") - 1
            key = int(self.mask[f])
            a = self.reveal(2.88, 0.62, 1)
            self.lcdcase(
                at(464, -16, 0, -5 + 6 * v, -10 + 10 * v, 5 - 4 * v, 0.95),
                836,
                f,
                0 if key else 2,
            )
            self.tape(437, 168, 670, "INPUT   /   FRAME " + f"{f:,}", -3, INK, PAPER)
            self.title(
                "HOLD" if not a > 0.48 else "GHOST", 465, 382, 716, 221, INK, 0, 4, -3
            )
            self.title(
                "SELECT" if not a > 0.48 else "RESUMES",
                485,
                593,
                854,
                199,
                RED,
                1,
                4,
                -3,
            )
            if a > 0.48:
                self.ghost(886, 290 + sin(t * 6) * 20, 103 * a, RED, 9)
            # Track the SELECT line with switch travel and color.
            button = at(-476, 329, -25, -19, 5, -5, 0.95)
            self.box(button, 729, 180, 48, 23, "aba8a2")
            self.box(button @ at(0, 0, 26), 701, 149, 21, 10, INK)
            cap = button @ at(0, 0, 51 if key else 85)
            self.box(cap, 652, 123, 59, 27, "bd1641" if key else "145a64")
            txt = (
                self.labels[key]
                if key
                else f"EXPERT {self.trace['expert'][i]}  /  "
                + self.labels[self.trace["action"][i]]
            )
            self.type(
                txt,
                0,
                0,
                514 if len(txt) > 9 else 307,
                PAPER,
                2,
                world=cap @ at(0, 0, 31),
                size=86,
            )
            if key:
                self.bar(1414, 967, 532, 64, "MANUAL CONTROL", INK, WHITE, 2)
            else:
                self.bar(1414, 967, 532, 64, "NEURAL CONTROL", INK, MINT, 2)

    def badge(self, m, i):
        # Eight original enamel medallions, each with a different faceted center.
        self.coin(m, 122, 42, 9, "c26820", 1.5, 12)
        self.coin(m @ at(0, 0, 20), 119, 21, 9, GOLD, 1.7, 12)
        self.coin(m @ at(0, 0, 31), 101, 11, 5, INK, 1, 12)
        c = [
            "b5ad9c",
            "58c4fa",
            GOLD,
            "f07690",
            "c98afb",
            "66ebb9",
            "ff572e",
            "88da56",
        ][i]
        self.coin(
            m @ at(0, 0, 40, rz=i * 31),
            88,
            17,
            6,
            c,
            1.35,
            [7, 5, 8, 12, 4, 6, 5, 8][i],
        )
        self.type(str(i + 1), 0, -2, 53, INK, 0, world=m @ at(0, 0, 50), height=91)

    def confetti(self, t):
        for j in range(112):
            x = (j * 373.79 % 2210) - 1105 + 46 * sin(3 * t + j)
            y = (j * 278.1 + t * (148 + j % 6 * 41)) % 1390 - 710
            z = (j * 332.3) % 390 - 395
            self.box(
                at(x, y, z, t * 145 + j * 53, t * 193 + 41 * j, t * 97 + 91 * j),
                14,
                32,
                4,
                0,
                [RED, MINT, GOLD, WHITE, PINK, BLUE][j % 6],
            )

    def league(self, k, t, u, v):
        if k == 24:
            self.title("8 BADGES", 950, 202, 1165, 234, PAPER, 0, 4, -4, INK)
            for i in range(8):
                a = self.reveal(0.05 + i * 0.097, 0.56)
                if a <= 0:
                    continue
                x = (i % 4 - 1.5) * 340 + (0 if i < 4 else 102)
                y = -10 + 277 * (i // 4) - 0.065 * x
                self.badge(
                    at(
                        x,
                        y,
                        -203 + 205 * a,
                        9 * sin(t * 4 + i),
                        155 * (1 - a) + 13 * sin(t * 4 + i),
                        -7,
                        a,
                    ),
                    i,
                )
            self.flash = max(0, 0.27 - t * 0.9)
        elif k == 25:
            # Each seed jitters the start times of the physical inputs.
            self.title("DIFFERENT", 503, 341, 867, 240, PAPER, 0, 4, -4, INK)
            self.title("SEEDS", 441, 626, 749, 318, GOLD, 3, 4, -4, INK)
            self.tape(469, 879, 735, "SABOTAGE TIMING", -4, INK, MINT, 0.78)
            for j, (seed, col) in enumerate([(18, GOLD), (22, MINT)]):
                a = self.reveal(0.05 + j * 0.42, 0.96, 0)
                if a < 0.01:
                    continue
                spin = (1 - a) * (1 - 2 * j)
                angle = t * 2.3 + j * 2
                m = at(
                    268 + 342 * j + 255 * spin + 14 * sin(angle),
                    -191 + 377 * j - 448 * (1 - a) + 19 * cos(angle),
                    -291 + 269 * a + 72 * j,
                    -14 + 34 * j + 165 * spin + 5 * cos(angle),
                    1 - 45 * j + 322 * spin + 7 * sin(angle),
                    -14 + 25 * j + 111 * spin + 3 * sin(angle),
                    0.7 + 0.41 * a,
                )
                seed_die(self, m, seed, col)
            for x, y, start in [
                (1570, 156, 0.55),
                (1088, 799, 0.99),
                (1740, 356, 1.28),
            ]:
                self.burst(x, y, 70 * self.reveal(start), PAPER, 17 * t)
        elif k == 26:
            # Follow Route 1 from the policy's UP action to the physical RIGHT.
            src = int(np.interp(t, [0, 1.51, 3.6], [16511, 16623, 16671]))
            right = int(self.mask[src] == 7)
            self.lcdcase(
                at(462, -3, 0, -5 + v * 3, -13 + 8 * v, 8 - v * 5, 0.95),
                799,
                src,
                2 if not right else 1,
            )
            self.tape(407, 134, 639, "ROUTE 1   /   SEED 22", -4, INK, PAPER)
            lift = 1 - self.reveal(1.13, 0.57)
            route_pad(
                self,
                at(
                    -515,
                    -119 + 194 * lift,
                    0,
                    -19 + 8 * v,
                    -15 + 12 * v,
                    -8 + 5 * u,
                    0.84 + 0.1 * v + 0.57 * lift,
                ),
                right,
            )
            self.title(
                "WRONG",
                425,
                737,
                692,
                173,
                PAPER,
                0,
                4,
                -4,
                INK,
                e=self.reveal(1.38, 0.49),
            )
            self.title(
                "WAY!",
                498,
                919,
                513,
                178,
                GOLD,
                0,
                4,
                -4,
                INK,
                e=self.reveal(1.67, 0.49),
            )
            if right:
                for j in range(3):
                    x = 718 + 52 * j + 14 * sin(8 * t)
                    a = self.reveal(1.5 + j * 0.10, 0.28)
                    for sign in (-1, 1):
                        self.rect(x, 406 + sign * 21, 67 * a, 23 * a, GOLD, -sign * 45)
            self.flash = 0.23 * max(0, 1 - 6 * abs(t - 1.51))
        elif k == 27:
            self.confetti(t)
            src = 3409350 + min(292, int(t * 154))
            self.lcdcase(
                at(441, 2, 0, -7 + 9 * u, -13 + 6 * u, 12 - 8 * v, 0.94 + 0.032 * u),
                792,
                src,
                3,
            )
            self.title("HALL", 386, 312, 612, 260, INK, 1, 4, -5, vert=True)
            self.title("OF FAME", 506, 599, 874, 261, RED, 3, 4, -5, INK)
            self.tape(491, 851, 737, "PYBOY  +  BLOOD", -5, INK, PAPER, 0.32)
            self.flash = max(0, 0.62 - t * 1.9)
        elif k == 28:
            # Hand the controls back to the audience. Synchronize the SELECT travel.
            src = 2152900 + int((t - 1.23) * 86)
            held = bool(self.mask[src])
            pickup = self.reveal(0, 0.95)
            m = at(
                -452 - 265 * (1 - pickup),
                8 + 10 * sin(t * 2),
                0,
                -13 + 9 * v,
                27 - 21 * v,
                -20 + 14 * pickup,
                0.88 + 0.055 * v,
            )
            handheld(self, m, src, held, 0 if held else 2)
            self.title("YOUR", 1332, 340, 789, 280, PAPER, 0, 4, -4, INK)
            self.title("TURN.", 1375, 622, 847, 292, GOLD, 3, 4, -4, INK)
            self.tape(1362, 879, 803, "HOLD SELECT TO PLAY", -4, MINT, INK, 0.94)
            self.ghost(1746, 111 + 10 * sin(t * 5), 144 * self.rise[6], MINT, -5)
        else:
            # Closing lockup. Leave a clean title frame through the tail of the chime.
            self.confetti(t)
            cartridge(
                self,
                at(
                    477,
                    13 + 13 * sin(t * 2),
                    0,
                    -15 + 14 * v,
                    71 - 94 * self.reveal(0, 1.3) + 15 * u,
                    21 - 12 * v,
                    1.06 + 0.025 * sin(t),
                ),
            )
            self.title("HAUNTED", 515, 281, 866, 218, PAPER, 0, 4, -4, INK)
            self.title("NEURAL RED", 536, 532, 910, 242, GOLD, 3, 4, -4, INK)
            self.ghost(185, 106 + 5 * sin(t * 8), 102 * self.rise[1], PAPER, -5)
            self.type("GBxCuLE", 427, 99, 326, INK, 1, -4, self.rise[2])
            # Hold the QR still at an integral number of pixels per module.
            a = self.reveal(0.21, 0.36)
            self.rect(550, 846, 906, 260, INK, alpha=a)
            self.panel(at(-722.5, 305.5), 225, 225, WHITE, a, "play", hud=True)
            self.type("TRY IT YOURSELF", 678, 803, 565, MINT, 4, alpha=a, height=98)
            self.type(
                "github.com/bkase/gbxcule", 678, 903, 562, PAPER, 2, alpha=a, size=100
            )
            self.burst(1719, 157, 82 * self.reveal(1.42), PAPER, 16 * t)


def movie(path):
    film = Film()
    args = [
        "ffmpeg",
        "-nostdin",
        "-y",
        "-v",
        "warning",
        "-thread_queue_size",
        "32",
        "-f",
        "rawvideo",
        "-pixel_format",
        "rgb24",
        "-video_size",
        "1920x1080",
        "-framerate",
        "30",
        "-i",
        "-",
        "-i",
        str(ROOT / "sound/master.wav"),
        "-i",
        str(Path(__file__).with_name("Haunted-Neural-Red.srt")),
        "-map",
        "0:v",
        "-map",
        "1:a",
        "-map",
        "2:s",
        "-vf",
        "vflip,scale=out_color_matrix=bt709,format=yuv420p",
        "-color_primaries",
        "bt709",
        "-color_trc",
        "bt709",
        "-colorspace",
        "bt709",
        "-c:v",
        "libx264",
        "-preset",
        "fast",
        "-crf",
        "17",
        "-threads",
        "12",
        "-g",
        "60",
        "-c:a",
        "aac",
        "-b:a",
        "256k",
        "-c:s",
        "mov_text",
        "-metadata:s:s:0",
        "language=eng",
        "-disposition:s:0",
        "0",
        "-metadata",
        "title=Haunted Neural Red",
        "-movflags",
        "+faststart",
        str(path),
    ]
    start = time.monotonic()
    with subprocess.Popen(args, stdin=subprocess.PIPE) as pipe:
        assert pipe.stdin is not None
        for f in range(3600):
            pipe.stdin.write(film.render(f))
            if f % 150 == 0:
                print(f, round(time.monotonic() - start, 2), flush=True)
        pipe.stdin.close()
        if pipe.wait():
            raise RuntimeError("Video encode failed")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--frame", type=int)
    parser.add_argument(
        "--output", type=Path, default=Path("target/Haunted-Neural-Red.mp4")
    )
    options = parser.parse_args()
    if options.frame is None:
        movie(options.output)
    else:
        s = Film()
        im = Image.frombytes("RGB", s.size, s.render(options.frame))
        im.transpose(Image.Transpose.FLIP_TOP_BOTTOM).save(
            ROOT / f"frame-{options.frame}.png"
        )
