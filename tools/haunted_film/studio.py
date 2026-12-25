"""Instanced studio geometry, LCD contact sheet and camera for a 1920×1080 stage."""

from collections import OrderedDict, defaultdict
from functools import lru_cache
from math import cos, pi, radians, sin
from pathlib import Path

import moderngl as gl  # pyright: ignore[reportMissingImports]
import numpy as np
import shaders
from PIL import Image, ImageDraw, ImageFont

ROOT = Path("target/film")
FONT = ROOT / "fonts"
INK = "15132a"
NIGHT = "0c0c1b"
PAPER = "fff3d5"
GOLD = "ffcf28"
RED = "fe3035"
MINT = "59f8d1"
BLUE = "4861e8"
PINK = "fa6f91"
WHITE = "fffdf2"
FONTS = [
    "Anton-Regular",
    "Barlow-BlackItalic",
    "IBMPlexMono-SemiBold",
    "Silkscreen-Bold",
    "BarlowCondensed-BlackItalic",
    "Barlow-SemiBold",
    "BarlowCondensed-Bold",
]


@lru_cache(None)
def color(hexcode):
    return tuple(int(hexcode[i : i + 2], 16) / 255 for i in range(0, 6, 2))


@lru_cache(80)
def font(i, sz):
    return ImageFont.truetype(str(FONT / (FONTS[i] + ".ttf")), sz)


def at(
    x: float = 0,
    y: float = 0,
    z: float = 0,
    rx: float = 0,
    ry: float = 0,
    rz: float = 0,
    s: float = 1,
):
    a, b, c = radians(rx), radians(ry), radians(rz)
    ca, cb, cc = cos(a), cos(b), cos(c)
    sa, sb, sc = sin(a), sin(b), sin(c)
    return np.array(
        (
            (
                s * cc * cb,
                s * (cc * sb * sa - sc * ca),
                s * (cc * sb * ca + sc * sa),
                x,
            ),
            (
                s * sc * cb,
                s * (sc * sb * sa + cc * ca),
                s * (sc * sb * ca - cc * sa),
                y,
            ),
            (-s * sb, s * cb * sa, s * cb * ca, z),
            (0, 0, 0, 1),
        ),
        "f",
    )


def scale(w, h, d: float = 1):
    return np.diag(np.array([w, h, d, 1], "f"))


def plane():
    return np.array(
        [
            (u - 0.5, v - 0.5, 0, 0, 0, 1, u, v)
            for u, v in [(0, 0), (1, 0), (1, 1), (0, 0), (1, 1), (0, 1)]
        ],
        "f",
    )


def rounded(w, h, d, r):
    """Six parameter grids projected onto a rounded solid with continuous normals."""
    box = np.array((w, h, d)) * 0.5
    r = min(r, *box) * 0.999
    core = box - r
    sections = 4 if r > 4 else 2

    def edges(x):
        a = np.linspace(-x, -x + r, sections + 1)
        return np.r_[a, -a[::-1]]

    faces = []
    for i in range(3):
        j, k = (i + 1) % 3, (i + 2) % 3
        u, v = np.meshgrid(edges(box[j]), edges(box[k]))
        for side in (-1, 1):
            p = np.zeros((*u.shape, 3))
            p[:, :, i], p[:, :, j], p[:, :, k] = box[i] * side, u, v
            center = np.clip(p, -core, core)
            n = p - center
            n /= np.linalg.norm(n, axis=2, keepdims=True)
            p = center + n * r
            face = np.concatenate((p, n, p[:, :, :2] / box[:2] * 0.5 + 0.5), axis=2)
            faces.extend(
                (
                    face[:-1, :-1],
                    face[:-1, 1:],
                    face[1:, 1:],
                    face[:-1, :-1],
                    face[1:, 1:],
                    face[1:, :-1],
                )
            )
    return np.stack(faces, axis=2).astype("f").reshape(-1, 8)


def disc(radius, depth, bevel, sides):
    b = min(radius * 0.9, depth * 0.49, bevel)
    profile = [(0, -depth / 2, -pi / 2)]
    for side in (-1, 1):
        for a in np.linspace(-pi / 2, 0, 6) if side < 0 else np.linspace(0, pi / 2, 6):
            profile.append(
                (radius - b + b * cos(a), side * (depth / 2 - b) + b * sin(a), a)
            )
    profile.append((0, depth / 2, pi / 2))
    points = []
    for r, z, a in profile:
        points.append(
            [
                (
                    cos(phi) * r,
                    sin(phi) * r,
                    z,
                    cos(phi) * cos(a),
                    sin(phi) * cos(a),
                    sin(a),
                    0.5 + 0.5 * r * cos(phi) / radius,
                    0.5 + 0.5 * r * sin(phi) / radius,
                )
                for phi in np.linspace(0, 2 * pi, sides + 1)
            ]
        )
    f = np.array(points, "f")
    return np.stack(
        (f[:-1, :-1], f[:-1, 1:], f[1:, 1:], f[:-1, :-1], f[1:, 1:], f[1:, :-1]), axis=2
    ).reshape(-1, 8)


def typeset(content, face, size, stroke):
    f = font(face, size)
    x, y, u, v = f.getbbox(content, stroke_width=stroke)
    im = Image.new("RGBA", (int(u - x) + 6, int(v - y) + 6), (255, 255, 255, 0))
    ImageDraw.Draw(im).text(
        (3 - x, 3 - y), content, font=f, fill="white", stroke_width=stroke
    )
    return im


class Studio:
    def __init__(self, width, height, *, props_only=False):
        # ModernGL 5.13's stubs type every backend keyword as a dict.
        g = self.g = gl.create_context(
            standalone=True,
            backend="egl",  # pyright: ignore[reportArgumentType]
            require=430,
        )
        self.size = (width, height)
        self.prog = g.program(
            vertex_shader=shaders.VERT, fragment_shader=shaders.SURFACE
        )
        self.prog["img"] = 0
        self.prog["lcd"] = 1
        self.back = g.program(
            vertex_shader=shaders.FULL, fragment_shader=shaders.BACKGROUND
        )
        self.bva = g.vertex_array(self.back, [])
        self.post = g.program(
            vertex_shader=shaders.FULL, fragment_shader=shaders.FINISH
        )
        self.pva = g.vertex_array(self.post, [])
        self.multi = g.simple_framebuffer(self.size, components=4, samples=4)
        self.res = g.texture(self.size, 4)
        self.single = g.framebuffer([self.res])
        self.print = g.simple_framebuffer(self.size, components=4)
        self.lcd = g.texture((160 * 16, 144 * 16), 1)
        self.lcd.filter = (gl.NEAREST, gl.NEAREST)
        self.lcd.repeat_x = self.lcd.repeat_y = False
        self.blank = g.texture((1, 1), 4, b"\xff" * 4)
        g.blend_func = (gl.SRC_ALPHA, gl.ONE_MINUS_SRC_ALPHA)
        self.cache = {}
        self.art = {}
        self.textures = OrderedDict()
        self.inst = g.buffer(reserve=24 * 4 * 12000, dynamic=True)
        if props_only:
            return
        self.raw = np.memmap(ROOT / "lcd.gray", "u1", "r").reshape(-1, 144, 160)
        with np.load("tools/haunted_neural_rl/traces/hofP_hold22.npz") as z:
            self.trace = dict(z)
        assert (
            str(self.trace["rom"])
            == "d7e399372f0946396348cecf0ec4c789ce37c5240368f1b6ca5e9e7fb1bd954d"
        )
        assert len(self.raw) * 6 == len(self.trace["inputs"])
        dat = (ROOT / "times.txt").read_text().splitlines()
        self.frames = [list(map(float, row.split())) for row in dat[:3600]]
        self.curves = [list(map(float, row.split())) for row in dat[3600:]]

    def start(self, f, mode, x: float = 960, y: float = 540):
        self.t = f / 30
        self.f = f
        self.jobs = defaultdict(list)
        self.front = []
        self.screens = {}
        self.g.disable(gl.DEPTH_TEST | gl.BLEND)
        self.multi.use()
        self.multi.clear()
        self.back["mode"] = mode
        self.back["time"] = self.t
        self.back["focus"] = (x, y)
        self.bva.render(vertices=3)

    def texture(self, key):
        if key is None:
            return self.blank
        if key not in self.textures:
            im = self.art[key]() if isinstance(key, str) else typeset(*key)
            tx = self.g.texture(im.size, 4, im.tobytes())
            tx.build_mipmaps()
            tx.filter = (gl.LINEAR_MIPMAP_LINEAR, gl.LINEAR)
            tx.anisotropy = 4.0
            tx.repeat_x = tx.repeat_y = False
            self.textures[key] = tx
        self.textures.move_to_end(key)
        return self.textures[key]

    def mesh(self, spec):
        if spec not in self.cache:
            g = self.g
            fn, args = spec
            geometry = g.buffer(fn(*args).tobytes())
            self.cache[spec] = g.vertex_array(
                self.prog,
                [
                    (geometry, "3f 3f 2f", "pos", "normal", "uv0"),
                    (self.inst, "16f 4f 4f /i", "transform", "rgba", "props"),
                ],
            )
        return self.cache[spec]

    def add(
        self,
        spec,
        m,
        tint,
        kind=0,
        gloss: float = 1,
        key=None,
        alpha: float = 1,
        tile=0,
        pal=0,
        hud=False,
    ):
        if alpha <= 0:
            return
        row = (*m.T.flat, *color(tint), alpha, kind, gloss, tile, pal)
        if hud:
            self.front.append(((spec, key), [row]))
        else:
            self.jobs[spec, key].append(row)

    def box(self, m, w, h, d, r, c, gloss: float = 1):
        if r < 0.1:
            m = m @ scale(w, h, d)
            w = h = d = 1
            r = 0.001
        self.add((rounded, (w, h, d, r)), m, c, gloss=gloss)

    def coin(self, m, r, d, b, c, gloss: float = 1, sides=64):
        self.add((disc, (r, d, b, sides)), m, c, gloss=gloss)

    def panel(self, m, w, h, c, alpha: float = 1, key=None, lit=False, hud=False):
        kind = (1 if lit else 3) if key is not None else (0 if lit else 4)
        self.add((plane, ()), m @ scale(w, h), c, kind, 0.42, key, alpha, hud=hud)

    def rect(self, x, y, w, h, c, ang: float = 0, alpha: float = 1):
        self.panel(at(x - 960, y - 540, rz=ang), w, h, c, alpha, hud=True)

    def screen(self, m, width, frame, palette=0, light: float = 1, hud=False):
        n = min(len(self.raw) - 1, max(0, int(frame) // 6))
        if n not in self.screens:
            slot = len(self.screens)
            assert slot < 256
            self.screens[n] = slot
        self.add(
            (plane, ()),
            m @ scale(width, width * 0.9),
            "ffffff",
            2,
            tile=self.screens[n],
            pal=palette,
            alpha=light,
            hud=hud,
        )

    def type(
        self,
        content,
        x,
        y,
        width,
        c=PAPER,
        face=0,
        ang: float = 0,
        alpha: float = 1,
        anchor=0,
        height=None,
        world=None,
        stroke=0,
        size=250,
        lit=False,
    ):
        if alpha <= 0 or width < 1:
            return
        key = (content, face, size, stroke)
        w, h = self.texture(key).size
        ht = height or width * h / w
        m = at(x - 960, y - 540, rz=ang) if world is None else world @ at(x, y, rz=ang)
        self.panel(
            m @ at(anchor * width * 0.5), width, ht, c, alpha, key, lit, world is None
        )

    def draw(self, swipe: float = 0, flash: float = 0, fade: float = 1):
        g = self.g
        g.enable(gl.DEPTH_TEST | gl.BLEND)
        self.lcd.use(1)
        if self.screens:
            for n, slot in self.screens.items():
                self.lcd.write(
                    self.raw[n].tobytes(),
                    viewport=(slot % 16 * 160, slot // 16 * 144, 160, 144),
                )
        self.prog["time"] = self.t
        for k, batches in enumerate((self.jobs.items(), self.front)):
            if k:
                g.disable(gl.DEPTH_TEST)
            self.prog["hud"] = k
            for (spec, key), rows in batches:
                self.texture(key).use(0)
                self.inst.write(np.asarray(rows, "f").tobytes())
                self.mesh(spec).render(instances=len(rows))
        g.disable(gl.DEPTH_TEST | gl.BLEND)
        g.copy_framebuffer(self.single, self.multi)
        self.print.use()
        self.res.use(0)
        self.post["time"] = self.t
        self.post["swipe"] = swipe
        self.post["flash"] = flash
        self.post["fade"] = fade
        self.pva.render(vertices=3)
        while len(self.textures) > 150:
            self.textures.popitem(last=False)[1].release()
        return self.print.read(components=3, alignment=1)
