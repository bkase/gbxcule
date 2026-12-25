"""Original cartridge artwork, beveled plastics, etched boards and studio props."""

import random

import cv2
import numpy as np
from PIL import Image, ImageDraw
from studio import GOLD, INK, MINT, NIGHT, PAPER, ROOT, WHITE, at, font

# An asymmetric, windblown ghost. Large square eyes read even at icon size.
GHOST = [
    "       ######      ",
    "     ##########    ",
    "    ############   ",
    "   ##############  ",
    "   #####  ####  #  ",
    "   #####  ####  #  ",
    "   #####  ####  #  ",
    "  ###############  ",
    "  ################ ",
    " ################# ",
    "############# #### ",
    "  ###  ####    ### ",
    "        ##      ## ",
]


def spirit(pen, x, y, s, fill):
    for j, line in enumerate(GHOST):
        for i, bit in enumerate(line):
            if bit == "#":
                pen.rectangle(
                    (x + i * s, y + j * s, x + i * s + s - 1, y + j * s + s - 1), fill
                )


def icon():
    pic = Image.new("RGBA", (608, 416))
    spirit(ImageDraw.Draw(pic), 0, 0, 32, "white")
    return pic


def printline(d, x, y, s, f, sz, c, anchor="mm"):
    d.text((x, y), s, font=font(f, sz), fill="#" + c, anchor=anchor)


def label():
    # Map the print to the existing inset on every assembled and exploded shell.
    with Image.open(ROOT / "label.png") as art:
        return art.convert("RGBA")


def play_link():
    url = "https://github.com/bkase/gbxcule/blob/main/blood/NEURAL_RL_LAB.md#build-and-play"
    # OpenCV supplies a two-module margin. Use four for a scan from video.
    cells = np.pad(cv2.QRCodeEncoder.create().encode(url), 2, constant_values=255)
    return Image.fromarray(cells.repeat(5, 0).repeat(5, 1)).convert("RGBA")


def circuit():
    rng = random.Random(948)
    im = Image.new("RGBA", (1200, 1200), "#064c49")
    d = ImageDraw.Draw(im)
    for _a in range(4):
        for i in range(58):
            x = 18 + 20 * i
            y = rng.randrange(36, 370)
            x1 = 620 + (x - 600) * 0.57
            y1 = y + abs(x - x1)
            z = rng.choice(["#0b8073", "#147a69", "#369275", "#c2984e", "#218879"])
            d.line([(x, 0), (x, y), (x1, y1), (x1, 600)], z, 5)
            d.ellipse((x - 6, y - 6, x + 6, y + 6), "#ce9d4b")
            d.ellipse((x - 3, y - 3, x + 3, y + 3), "#0a2826")
        im = im.transpose(Image.Transpose.ROTATE_90)
        d = ImageDraw.Draw(im)
    d.rectangle((20, 20, 1180, 1180), outline="#e9e0a6", width=3)
    for _j in range(110):
        x = rng.randrange(30, 1130)
        y = rng.randrange(30, 1140)
        d.rectangle((x, y, x + 30, y + 13), outline="#a7c79c", width=2)
        d.rectangle((x + 4, y + 2, x + 10, y + 10), "#e6b560")
        d.rectangle((x + 20, y + 2, x + 26, y + 10), "#e6b560")
    printline(d, 363, 1060, "GBxCuLE    /    MBC5   •   REV 01", 2, 29, PAPER)
    return im


def die():
    rng = random.Random(331)
    im = Image.new("RGBA", (1024, 1024), "#262241")
    d = ImageDraw.Draw(im)
    for col in range(12):
        for row in range(16):
            x, y = 13 + col * 84, 12 + row * 63
            d.rectangle(
                (x, y, x + 73, y + 54),
                rng.choice(["#564375", "#5a5a94", "#2b917e", "#40375b", "#835f47"]),
            )
            for k in range(10):
                d.line(
                    (x + 3, y + k * 5 + 4, x + rng.randrange(38, 71), y + k * 5 + 4),
                    "#242344",
                    2,
                )
    return im


def setup(s):
    s.art.update(label=label, ghost=icon, board=circuit, die=die, play=play_link)


def seed_die(s, m, seed, tint):
    """The printed face carries the input schedule's random seed."""
    s.box(m, 300, 300, 300, 39, tint, 1.5)
    s.type(str(seed), 0, -2, 192, INK, 0, world=m @ at(0, 0, 151), height=172)
    for face, count in [
        (at(ry=-90), 5),
        (at(ry=90), 3),
        (at(rx=90), 4),
        (at(rx=-90), 2),
        (at(ry=180), 1),
    ]:
        corners = [(-1, -1), (1, 1), (1, -1), (-1, 1)]
        pips = corners[: count - count % 2]
        if count % 2:
            pips.append((0, 0))
        for x, y in pips:
            p = m @ face @ at(x * 72, y * 72, 150)
            s.coin(p, 26, 4, 1.5, INK, 0.55)


def route_pad(s, m, right):
    """Rock the D-pad onto its right contact during the recorded intervention."""
    s.coin(m, 220, 46, 18, "958993", 1.1)
    s.coin(m @ at(0, 0, 13), 211, 42, 16, "ded9cb")
    s.coin(m @ at(0, 0, 30), 196, 25, 11, "aaa2a4")
    cross = m @ at(0, 0, 70, ry=right * 7)
    for ang in (0, 90):
        s.box(cross @ at(rz=ang), 120, 356, 65, 11, "222031", 0.7)
    s.coin(cross @ at(0, 0, 32), 48, 8, 3, INK, 0.55)
    for j in range(4):
        arrow = cross @ at(0, 0, 34, rz=j * 90)
        for i in range(7):
            s.box(
                arrow @ at(0, -158 + i * 7, 0),
                12 * i + 8,
                7,
                4,
                0,
                GOLD if j == 1 and right else "595465",
            )


def chip(s, m, w, h, caption, small=""):
    s.box(m, w, h, 26, 6, "202133", 0.8)
    s.box(m @ at(0, 0, 12), w - 12, h - 12, 6, 2, "282737", 0.4)
    s.coin(m @ at(-w / 2 + 19, -h / 2 + 18, 15), 5, 2, 0.4, "818292", 0.4, 20)
    for side in (-1, 1):
        for i in range(14):
            y = (i - 6.5) * h / 15
            s.box(m @ at(side * (w / 2 + 7), y, -4), 21, 6, 8, 1.7, "c2b688", 1.1)
    s.type(
        caption,
        0,
        -9,
        w * 0.74,
        "ddd6c6",
        2,
        world=m @ at(0, 0, 16),
        size=116,
        lit=True,
    )
    if small:
        s.type(
            small,
            0,
            23,
            w * 0.62,
            "a8abba",
            2,
            world=m @ at(0, 0, 16),
            size=88,
            lit=True,
        )


def pcb(s, m):
    s.box(m, 600, 653, 16, 7, "0e755f")
    s.panel(m @ at(0, -28, 9), 586, 565, WHITE, key="board", lit=True)
    for i in range(32):
        s.box(m @ at((i - 15.5) * 17.8, 289, 9), 14.3, 68, 4, 1.8, "ffbf4a", 1.75)
    for side in (-1, 1):
        s.coin(m @ at(265 * side, -284, 9), 22, 4, 1.5, "d5b160")
        s.coin(m @ at(265 * side, -284, 12), 15, 4, 1.5, NIGHT)
    chip(s, m @ at(-103, -27, 24), 228, 320, "NEURAL RED", "8 MiB  /  ROM")
    chip(s, m @ at(144, -112, 24), 157, 196, "MBC5", "GBxCuLE")
    chip(s, m @ at(144, 102, 24), 155, 168, "SRAM", "128 KiB")
    for i in range(6):
        s.box(m @ at(-175 + i * 55, -238, 15), 40, 22, 12, 3, "ded1a6")
        s.box(m @ at(-175 + i * 55, -238, 19), 24, 24, 11, 2, "a67547")
    s.type("HNR  /  01", 100, 230, 126, PAPER, 2, world=m @ at(0, 0, 11))


def cartridge(s, m, split: float = 0):
    b = m @ at(0, 0, -61 - split * 0.89)
    s.box(b, 680, 735, 55, 22, "a20b21")
    s.box(b @ at(0, 0, -29), 614, 558, 8, 4, "bf1125")
    s.box(b @ at(0, 0, -34), 582, 525, 7, 3, "980c28")
    for k in (-1, 1):
        s.box(b @ at(k * 320, 16, 19), 33, 660, 85, 12, "bc1325")
    if split > 0:
        pcb(s, m @ at(0, 35, -21))
    else:
        for i in range(32):
            s.box(m @ at((i - 15.5) * 17.8, 348, -12), 14.3, 41, 8, 2, "fcae3d", 1.4)
    f = m @ at(0, -13, 32 + split)
    s.box(f, 680, 709, 79, 21, "dc102b", 1.04)
    # Raised face and grip, recessed printed label, 12 injection-molded flutes.
    s.box(f @ at(0, 57, 38), 636, 557, 22, 10, "fa2632")
    s.box(f @ at(0, 40, 49), 597, 466, 9, 4, "940d24")
    s.panel(f @ at(0, 40, 55), 573, 442, WHITE, key="label", lit=True)
    for side in (-1, 1):
        for i in range(6):
            s.box(f @ at(278 * side, -318 + i * 20, 40), 99, 9, 14, 4, "fb343b")
    s.box(f @ at(0, -267, 39), 465, 122, 31, 15, "af0b24")
    s.box(f @ at(0, -267, 49), 446, 108, 19, 9, "e31627")
    s.type("GAME BOY", -1, -262, 348, "931226", 1, world=f @ at(0, 0, 59), lit=True)
    s.type("GAME BOY", 0, -267, 348, "ff6260", 1, world=f @ at(0, 0, 60), lit=True)
    for j in range(7):
        s.panel(f @ at(0, 286 + j * 4, 52), 54 - j * 7, 4, "a20d23", lit=True)


def handheld(s, m, frame, pressed=False, pal=0):
    s.box(m @ at(0, 0, -44), 624, 972, 94, 45, "a5a4a5")
    s.box(m @ at(0, 0, 1), 620, 968, 20, 9, "484653")
    s.box(m @ at(0, 0, 41), 628, 976, 88, 41, "e6e0cb")
    for i in range(3):
        s.box(
            m @ at(0, -425 + i * 4, 83),
            585,
            3,
            5,
            1.4,
            ["b2aea3", "88888b", "fff7e6"][i],
        )
    for a in [-1, 1]:
        s.box(m @ at(a * 228, -449, 83), 6, 55, 6, 2, "96938d")
    bg = m @ at(0, -192, 87)
    s.box(bg, 553, 396, 27, 13, "525263")
    s.box(bg @ at(0, 0, 12), 406, 354, 15, 7, "262435")
    s.box(bg @ at(0, 0, 20), 388, 346, 4, 1, "45463a")
    s.screen(bg @ at(0, 0, 23), 369, frame, pal)
    for j in range(2):
        s.panel(bg @ at(-161, -179 + j * 6, 15), 172, 2, ["a53150", "37477a"][j])
        s.panel(bg @ at(205, -179 + j * 6, 15), 77, 2, ["a53150", "37477a"][j])
    s.type(
        "DOT MATRIX  /  STEREO SOUND",
        44,
        -177,
        216,
        PAPER,
        2,
        world=bg @ at(0, 0, 16),
        size=64,
    )
    s.coin(bg @ at(-238, -36, 15), 9, 5, 2, "621332")
    s.panel(bg @ at(-237, -36, 19), 10, 10, "ff6551")
    s.type("POWER", -237, -11, 45, PAPER, 2, world=bg @ at(0, 0, 16), size=72)
    s.type("GBxCuLE", -201, 43, 140, "2c3267", 1, world=m @ at(0, 0, 87), lit=True)
    s.type("GAME BOY", -12, 40, 218, "293673", 1, world=m @ at(0, 0, 87), lit=True)
    cross = m @ at(-167, 184, 91)
    s.coin(cross, 114, 12, 6, "bbb5aa")
    s.coin(cross @ at(0, 0, 5), 108, 8, 4, "dcd5c3")
    for j in range(2):
        s.box(cross @ at(0, 0, 17, rz=90 * j), 68, 191, 37, 7, "171827")
    s.coin(cross @ at(0, 0, 36), 26, 5, 2, "303140")
    for i in range(4):
        arrow = cross @ at(0, 0, 36, rz=i * 90)
        for j in range(3):
            s.box(arrow @ at(0, -76 + j * 9), 39, 4, 4, 1.7, "41414c")
    pair = m @ at(167, 169, 95, rz=-24)
    s.box(pair, 151, 119, 14, 6, "afaa9e")
    for i in [-1, 1]:
        a = pair @ at(i * 69, 0)
        s.coin(a, 61, 16, 8, "aaa697")
        s.coin(a @ at(0, 0, 6), 52, 9, 4, "4b2c40")
        s.coin(a @ at(0, 0, 24), 47, 36, 8, "ae1048", 1.6)
        s.coin(a @ at(0, 0, 40), 39, 6, 3, "bd164c", 1.08)
        s.type(
            "A" if i > 0 else "B",
            0,
            82,
            25,
            "233261",
            1,
            world=a @ at(0, 0, 1),
            lit=True,
            size=104,
        )
    for i in [-1, 1]:
        b = m @ at(i * 56, 332, 89, rz=-24)
        s.box(b, 97, 37, 12, 5, "afa9a3")
        push = pressed and i < 0
        s.box(b @ at(0, 0, 10 if push else 18), 86, 27, 16, 7, "5d5b68")
        s.type(
            "SELECT" if i < 0 else "START",
            0,
            38,
            78 if i < 0 else 64,
            "2f376e",
            2,
            world=b @ at(0, 0, 1),
            size=100,
            lit=True,
        )
    for j in range(6):
        sl = m @ at(191, 370, 87, rz=-27) @ at((j - 2.5) * 29)
        s.box(sl, 13, 120, 6, 2.6, "aaa59d")
        s.box(sl @ at(1, -4, 3), 9, 111, 4, 1.9, "353442")
    s.box(m @ at(-155, -493, 0), 66, 16, 71, 6, "afa5a4")
    for j in range(10):
        s.box(m @ at(315, -209 + j * 6), 13, 4, 42, 1.8, "535163")


def silicon(s, m, cpu=False):
    s.box(m, 880, 880, 31, 14, "155453")
    s.panel(m @ at(0, 0, 17), 855, 855, WHITE, key="board", lit=True)
    for a in range(4):
        row = m @ at(rz=a * 90)
        for i in range(32):
            s.box(row @ at((i - 15.5) * 26, -442, -4), 12, 33, 11, 3, "e3b353", 1.8)
        for i in range(11):
            slot = row @ at((i - 5) * 56, -370, 26)
            s.box(slot, 26, 71, 15, 4, "ddd3b7")
            s.box(slot @ at(0, 0, 6), 29, 48, 12, 3, "272030")
    s.box(m @ at(0, 0, 35), 658, 658, 36, 16, "272837")
    s.box(m @ at(0, 0, 59), 597, 597, 17, 8, "9faabb", 2)
    s.panel(m @ at(0, 0, 69), 572, 572, WHITE, key="die", lit=True)
    s.box(m @ at(0, 0, 74), 413, 248, 21, 8, "181831")
    s.type("SM83" if cpu else "GB10", 0, -19, 341, PAPER, 1, world=m @ at(0, 0, 86))
    s.type(
        "4.19 MHz" if cpu else "BLACKWELL", 0, 62, 207, MINT, 2, world=m @ at(0, 0, 86)
    )
