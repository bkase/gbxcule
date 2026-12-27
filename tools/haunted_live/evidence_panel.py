"""1920×1080 spectator display. The panel never paints inside the 6× LCD."""

from bisect import bisect_right
from functools import lru_cache
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from tools.haunted_live import kanto_sm83 as hw
from tools.haunted_live import sm83
from tools.haunted_live.evidence_capture import FRAMES, HEIGHT, WIDTH
from tools.haunted_live.evidence_timeline import GYMS, LEAGUE, Chapters, Tick
from tools.haunted_live.kanto_model import SIZE

VIDEO = (1920, 1080)
LEFT, TOP, SCALE = 56, 108, 6
LCD = (WIDTH * SCALE, HEIGHT * SCALE)
# Indexed by native gray8 value / 85, darkest first.
OLIVE = ((16, 37, 30), (61, 95, 62), (141, 177, 87), (218, 237, 152))
BG, DECK, INSET, EDGE = "#100f20", "#19182c", "#24233c", "#424360"
PAPER, SOFT, DIM = "#fff8e3", "#cacbdc", "#a4aac3"
MINT, GOLD, RED, VIOLET = "#65f5ce", "#ffd14a", "#ff514d", "#bea4ff"
OCCUPIED, DARK, OFF = "#7785b2", "#0b0b18", "#30314c"
MONO, BOLD, ITALIC, BODY, BRAND = (
    "IBMPlexMono-SemiBold",
    "BarlowCondensed-Bold",
    "BarlowCondensed-BlackItalic",
    "Barlow-SemiBold",
    "Barlow-BlackItalic",
)
SPECIES = {
    36: "Pidgey",
    46: "Parasect",
    34: "Onix",
    24: "Tentacool",
    2: "Kangaskhan",
    176: "Charmander",
    178: "Charmeleon",
    180: "Charizard",
}
KEYS = {
    0: "NEUTRAL",
    1: "A",
    2: "B",
    8: "START",
    16: "RIGHT",
    32: "LEFT",
    64: "UP",
    128: "DOWN",
}


@lru_cache(maxsize=48)
def face_at(path: Path, size: int) -> ImageFont.FreeTypeFont:
    return ImageFont.truetype(str(path), size)


@lru_cache(maxsize=2048)
def ink(path: Path, text: str, size: int) -> tuple[Image.Image, int]:
    font = face_at(path, size)
    left, top, right, bottom = map(int, font.getbbox(text, anchor="lm"))
    mask = Image.new("L", (right - left, bottom - top))
    ImageDraw.Draw(mask).text((-left, -top), text, font=font, anchor="lm", fill=255)
    return mask, top


class Panel:
    def __init__(self, fonts: Path, manifest: dict):
        self.fonts = fonts
        self.events = {k: v["frame"] for k, v in manifest["milestones"].items()}
        self.chapters = Chapters(self.events)
        self.uploads = manifest["uploads"]
        self.starts = [u["start_frame"] for u in self.uploads]
        self.base = Image.new("RGB", VIDEO, BG)
        self.bounds: list[tuple[int, int, int, int]] = []
        self.img = self.base
        self.pen = ImageDraw.Draw(self.img)
        self.fixed(manifest["rom_sha256"])
        self.fixed_bounds = self.bounds.copy()
        self.palette = [c for v in range(256) for c in OLIVE[v // 85]]

    def label(
        self,
        x: int,
        y: int,
        text: str,
        size: int,
        color: str = PAPER,
        face: str = MONO,
        *,
        width: int,
        align: str = "left",
    ) -> None:
        """Rasterize once per string and reject overflow in every video frame."""
        mask, t = ink(self.fonts / (face + ".ttf"), text, size)
        if align == "right":
            x -= mask.width
        elif align == "center":
            x -= mask.width // 2
        y += t
        if (
            mask.width > width
            or x < 0
            or x + mask.width > VIDEO[0]
            or y < 0
            or y + mask.height > VIDEO[1]
        ):
            raise ValueError(f"{text!r} at {x},{y} needs {mask.width}px of {width}px")
        box = (x, y, x + mask.width, y + mask.height)
        for left, top, right, bottom in self.bounds:
            if x < right and left < box[2] and y < bottom and top < box[3]:
                raise ValueError(f"overlap with {text!r} at {box}")
        self.bounds.append(box)
        self.img.paste(color, box, mask)

    def check(self, x: int, y: int, on: bool) -> None:
        self.pen.rounded_rectangle(
            (x, y - 10, x + 20, y + 10),
            4,
            MINT if on else BG,
            outline=MINT if on else EDGE,
            width=2,
        )
        if on:
            self.pen.line([(x + 4, y), (x + 9, y + 5), (x + 17, y - 5)], DARK, 3)

    def fixed(self, rom: str) -> None:
        d = self.pen
        d.rectangle((1056, 0, 1919, 1079), DECK)
        d.line((1056, 0, 1056, 1079), EDGE)
        # Pixel waveform and the film's two-colour wordmark.
        for i, n in enumerate((2, 4, 7, 3, 5, 2)):
            x = LEFT + 9 * i
            d.rectangle((x, 53 - 4 * n, x + 5, 53 + 4 * n), RED if i < 3 else PAPER)
        self.label(128, 51, "HAUNTED", 53, PAPER, BRAND, width=264)
        self.label(370, 51, "RED", 53, RED, BRAND, width=130)
        self.label(555, 53, "BLOOD / SM83 REPLAY", 24, SOFT, width=284)
        d.rounded_rectangle((45, 97, 1026, 982), 9, DARK, outline=EDGE, width=2)
        for x, y, dx, dy in [
            (45, 97, 1, 1),
            (1026, 97, -1, 1),
            (45, 982, 1, -1),
            (1026, 982, -1, -1),
        ]:
            d.line([(x + dx * 27, y), (x, y), (x, y + dy * 27)], SOFT, 3)
        self.label(LEFT, 1013, "FRAME", 22, DIM, width=72)
        self.label(323, 1013, "/ 1,840,579", 24, DIM, width=168)
        self.label(562, 1013, "MAP", 22, DIM, width=52)
        self.label(782, 1013, "$D5A2", 22, DIM, width=80)
        d.rectangle((LEFT, 1041, 1015, 1050), EDGE)
        self.check(1090, 39, True)
        self.label(1125, 37, "UNMODIFIED RETAIL red.gb", 30, PAPER, BOLD, width=370)
        self.label(
            1090, 74, "SHA-256  " + rom[:8] + "..." + rom[-8:], 21, SOFT, width=415
        )
        self.label(1884, 38, "0 ROM BYTES EDITED", 22, MINT, width=346, align="right")
        self.label(1884, 74, "0 HELPER BATTLES", 21, SOFT, width=340, align="right")
        for y in (333, 518, 696, 872):
            d.line((1090, y, 1884, y), EDGE, 2)
        d.line((1496, 350, 1496, 500), EDGE, 2)
        self.label(1090, 360, "PHYSICAL PAD", 23, SOFT, MONO, width=214)
        self.label(1524, 360, "PARTY LEAD", 21, DIM, width=188)
        self.label(1524, 459, "SM83 TO RED", 21, DIM, width=176)
        self.label(1090, 548, "ACTIVE SECTION", 21, DIM, width=208)
        self.label(1330, 548, "WEIGHTS STREAMED", 21, DIM, width=265)
        self.label(1634, 548, "BATTLES", 21, DIM, width=200)
        self.label(1090, 627, "VERIFIED SM83 DECISIONS", 21, DIM, width=372)
        self.label(1500, 627, "LATCH", 21, DIM, width=130)
        self.label(1690, 627, "PRNG", 21, DIM, width=120)
        self.label(1090, 724, "MBC3 SRAM  /  32 KiB", 25, PAPER, BOLD, width=290)
        self.label(1090, 900, "GYM BADGES", 23, PAPER, MONO, width=170)
        self.label(1090, 1024, "LEAGUE", 21, SOFT, width=90)
        self.banks()

    @staticmethod
    def segment(bank: int, address: int, size: int) -> tuple[int, int, int, int]:
        # 448-pixel bars covering exactly $A000..$BFFF.
        x = 1132 + round((address - 0xA000) * 448 / 8192)
        r = 1132 + round((address + size - 0xA000) * 448 / 8192)
        y = 751 + bank * 27
        return x, y, max(x, r - 1), y + 16

    def banks(self) -> None:
        for bank, intervals in enumerate(sm83.OCCUPIED):
            self.label(1090, 758 + 27 * bank, f"B{bank}", 20, SOFT, width=38)
            self.pen.rectangle(self.segment(bank, 0xA000, 8192), DARK)
            for lo, hi in intervals:
                self.pen.rectangle(self.segment(bank, lo, hi - lo), OCCUPIED)
        for b, a, n in hw.RESERVED:
            self.pen.rectangle(self.segment(b, a, n), VIOLET)
        for b, a, n in hw.WEIGHTS:
            self.pen.rectangle(self.segment(b, a, n), OFF)
        for i, (color, name) in enumerate(
            [
                (OCCUPIED, "23,434 B  RED DATA"),
                (VIOLET, " 8,072 B  RESERVED"),
                (MINT, " 4,096 B  WEIGHTS*"),
                (DARK, " 1,262 B  FREE"),
            ]
        ):
            y = 758 + i * 27
            self.pen.rectangle((1616, y - 6, 1629, y + 7), color)
            self.label(1644, y, name, 20, SOFT, width=240)

    def memory(self, count: int, target: int, receiving: bool) -> None:
        remaining = count - SIZE * target
        for bank, addr, size in hw.WEIGHTS:
            if target > 0:
                self.pen.rectangle(self.segment(bank, addr, size), MINT)
            n = min(size, remaining)
            if n > 0:
                self.pen.rectangle(
                    self.segment(bank, addr, n), GOLD if receiving else MINT
                )
            remaining -= n
        msg = "* WEIGHTS WITHIN RESERVED"
        if receiving:
            msg = f"RECEIVING  {count - SIZE * target:,} / 4,096 B"
        elif count:
            crc = self.uploads[target]["crc16"].upper()
            msg = f"* IN RESERVED   /   CRC-16 {crc} OK"
        self.label(
            1884, 724, msg, 20, GOLD if receiving else SOFT, width=456, align="right"
        )

    def controller(self, mask: int, accent: str) -> None:
        d = self.pen
        self.label(
            1464,
            359,
            f"0x{mask:02X}",
            26,
            accent if mask else SOFT,
            width=105,
            align="right",
        )
        # Use the physical mask even when it carries payload data or more
        # than one direction. No decay, interpolation or synthetic presses.
        x, y = 1152, 442
        d.rounded_rectangle((x - 60, y - 20, x + 60, y + 20), 5, OFF)
        d.rounded_rectangle((x - 20, y - 60, x + 20, y + 60), 5, OFF)
        for bit, dx, dy in [(16, 1, 0), (32, -1, 0), (64, 0, -1), (128, 0, 1)]:
            a, b = x + dx * 40, y + dy * 40
            if mask & bit:
                d.rounded_rectangle((a - 18, b - 18, a + 18, b + 18), 4, accent)
            d.polygon(
                [
                    (a + 10 * dx, b + 10 * dy),
                    (a - 5 * dx + 8 * dy, b - 5 * dy + 8 * dx),
                    (a - 5 * dx - 8 * dy, b - 5 * dy - 8 * dx),
                ],
                DARK if mask & bit else DIM,
            )
        d.ellipse((x - 10, y - 10, x + 10, y + 10), DARK)
        for bit, cx, cy, name in ((2, 1364, 431, "B"), (1, 1437, 410, "A")):
            d.ellipse(
                (cx - 30, cy - 30, cx + 30, cy + 30),
                accent if mask & bit else OFF,
                EDGE,
                2,
            )
            self.label(
                cx,
                cy - 1,
                name,
                32,
                DARK if mask & bit else SOFT,
                BOLD,
                width=48,
                align="center",
            )
        for bit, cx, name in ((4, 1270, "SELECT"), (8, 1367, "START")):
            d.rounded_rectangle(
                (cx - 40, 472, cx + 40, 501), 12, accent if mask & bit else OFF
            )
            self.label(
                cx,
                485,
                name,
                20,
                DARK if mask & bit else SOFT,
                BOLD,
                width=76,
                align="center",
            )

    def status(self, f: int, row: np.void) -> tuple[str, int, bool]:
        target = max(0, bisect_right(self.starts, f) - 1)
        u = self.uploads[target]
        start, end = u["start_frame"], u["end_frame"]
        receiving = start <= f < end + int(target == 0)
        if f < self.events["pc_cleanup_start"]:
            color, mode = GOLD, "8F BOOTSTRAP"
            msg = "BAG  /  8F  /  USE"
            if receiving:
                msg = f"BOOT STREAM   {f - start + 1:,} / {end - start + 1:,} B"
            elif f > end:
                msg = f"CRC-16 OK   /   {u['crc16'].upper()}"
        elif f <= self.events["pc_cleanup"]:
            color, mode = VIOLET, "PC STARTER CLEANUP"
            msg = f"PARTY {row['party']}   /   0 HELPER BATTLES"
        elif receiving:
            color, mode = GOLD, "LIVE CONTROLLER WEIGHT UPLOAD (CRC-16)"
            msg = f"RX {target:03d}"
            if f < start + 8:
                msg = "SELECT + START"
            elif f >= end - 2:
                msg = "CRC-16"
        else:
            if row["pad"]:
                raise ValueError(f"non-neutral play frame {f}")
            color, mode = MINT, "AUTONOMOUS SM83 NEURAL PLAY"
            msg = "PAD: NEUTRAL 0x00"
        self.pen.rounded_rectangle((1090, 107, 1884, 177), 7, INSET)
        self.pen.rectangle((1090, 107, 1096, 177), color)
        self.label(1115, 140, mode, 33, color, BOLD, width=537)
        self.label(
            1865, 141, msg, 21, PAPER, width=482 if f <= 14668 else 219, align="right"
        )
        title, detail = self.chapters.at(f)
        if 9960 <= f < 12202:
            detail = f"Box 1   /   {6 - int(row['party'])} of 5 helpers deposited"
        elif 13032 <= f < 13552 and not row["bag"]:
            detail = "8F deposited   /   Bag empty"
        elif 13552 <= f < 14216 and row["item"] == 70:
            detail = "Oak’s Parcel withdrawn   /   One item in the Bag"
        self.label(1090, 231, title.upper(), 52, PAPER, ITALIC, width=796)
        self.label(1090, 293, detail, 27, SOFT, BODY, width=796)
        return color, target, receiving

    def counters(self, f: int, row: np.void) -> None:
        # Before the DMA hook is installed the reserved words are not live.
        active = f >= self.events["activation"]
        lead = SPECIES[int(row["species"])].upper()
        self.label(1524, 405, f"{lead}  Lv.{row['level']}", 38, PAPER, BOLD, width=360)
        joy = int(row["joy"])
        output = KEYS[joy] if f > self.events["pc_cleanup"] else "OFF"
        self.label(
            1884,
            458,
            output,
            26,
            MINT if joy and output != "OFF" else SOFT,
            width=170,
            align="right",
        )
        section = f"{row['section']:03d}" if active else "---"
        self.label(1090, 584, section, 34, PAPER, width=86)
        self.label(1169, 585, "/ 158", 24, DIM, width=110)
        self.label(1330, 584, f"{row['weights']:,} B", 32, PAPER, width=282)
        self.label(1634, 584, str(row["battles"]), 34, PAPER, width=88)
        self.label(1713, 585, "/ 223", 24, DIM, width=135)
        self.label(1090, 662, f"{row['decisions']:,}", 34, PAPER, width=140)
        parity = "100% NumPy parity" if row["decisions"] else "NumPy parity  —"
        self.label(
            1240, 664, parity, 23, MINT if row["decisions"] else DIM, BODY, width=232
        )
        self.label(
            1500, 662, str(row["latch"]) if active else "—", 33, PAPER, width=152
        )
        self.label(
            1690, 662, f"0x{row['prng']:04X}" if active else "—", 33, PAPER, width=191
        )

    def progress(self, f: int, row: np.void) -> None:
        badges = int(row["badges"])
        self.label(1272, 899, f"{badges.bit_count()} / 8", 23, GOLD, width=106)
        self.label(
            1884, 899, f"$D356 = 0x{badges:02X}", 20, SOFT, width=226, align="right"
        )
        for i, name in enumerate(GYMS):
            x = 1136 + 100 * i
            on = badges & (1 << i)
            # Octagonal studs, numbered in gym order.
            points = [
                (x + dx, 942 + dy)
                for dx, dy in [
                    (-11, -18),
                    (11, -18),
                    (20, -9),
                    (20, 9),
                    (11, 18),
                    (-11, 18),
                    (-20, 9),
                    (-20, -9),
                ]
            ]
            self.pen.polygon(
                points, GOLD if on else OFF, outline=GOLD if on else EDGE, width=2
            )
            self.label(
                x, 941, f"{i + 1:02d}", 21, BG if on else DIM, width=36, align="center"
            )
            self.label(
                x,
                979,
                name.upper(),
                21,
                PAPER if on else DIM,
                BOLD,
                width=96,
                align="center",
            )
        for x, name in zip((1194, 1300, 1400, 1508, 1600, 1728), LEAGUE, strict=True):
            on = f >= self.events[name]
            self.check(x, 1025, on)
            text = "HALL OF FAME" if name == "hall_of_fame" else name.upper()
            self.label(x + 27, 1023, text, 21, PAPER if on else DIM, BOLD, width=126)

    def paint(self, tick: Tick, gray: np.ndarray, row: np.void) -> Image.Image:
        f = tick.frame
        self.img = self.base.copy()
        self.pen = ImageDraw.Draw(self.img)
        self.bounds = self.fixed_bounds.copy()
        lcd = Image.fromarray(gray)
        lcd.putpalette(self.palette)
        self.img.paste(
            lcd.convert("RGB").resize(LCD, Image.Resampling.NEAREST), (LEFT, TOP)
        )
        self.pen.polygon([(877, 24), (1027, 24), (1014, 81), (864, 81)], GOLD)
        self.label(945, 50, f"{tick.speed}×", 42, BG, BRAND, width=134, align="center")
        self.label(306, 1012, f"{f:,}", 28, PAPER, width=175, align="right")
        self.label(622, 1012, f"{row['map']:03d}", 28, PAPER, width=115)
        self.label(
            872, 1012, f"= {row['hof']}", 28, MINT if row["hof"] else PAPER, width=132
        )
        x = LEFT + round((LCD[0] - 1) * f / FRAMES)
        self.pen.rectangle((LEFT, 1041, x, 1050), MINT)
        color, target, receiving = self.status(f, row)
        self.memory(int(row["weights"]), target, receiving)
        self.controller(int(row["pad"]), color)
        self.counters(f, row)
        self.progress(f, row)
        return self.img
