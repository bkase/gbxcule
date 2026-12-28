"""Decode static map blocks and DMG tile bitplanes from a local US Red dump."""

from __future__ import annotations

import hashlib
import struct
from collections import deque
from pathlib import Path

import numpy as np
from PIL import Image

from gbxcule.rl.haunted_sm83 import RED_SHA256

# Tables in the SHA-checked revision. Addresses inside banks are CPU addresses.
HEADERS = 0x1AE
BANKS = 0xC23D
TILESETS = 0xC7BE
# Same luminance order as the PyBoy DMG display. No smoothing of tile pixels.
LCD = np.array(
    [[230, 239, 223], [153, 181, 186], [72, 100, 122], [23, 33, 52]], np.uint8
)


def address(bank: int, ptr: int) -> int:
    if bank < 1 or not 0x4000 <= ptr < 0x8000:
        raise ValueError(f"Invalid map pointer {bank:02x}:{ptr:04x}")
    return (bank - 1) * 0x4000 + ptr


def tiles(data: bytes) -> np.ndarray:
    """Decode a sheet of 8×8 2-bpp Game Boy background tiles."""
    planes = np.unpackbits(np.frombuffer(data, np.uint8).reshape(-1, 8, 2, 1), axis=3)
    return planes[:, :, 0, :] + 2 * planes[:, :, 1, :]


class Kanto:
    def __init__(self, path: Path = Path("red.gb")):
        self.rom = path.read_bytes()
        self.images: dict[int, Image.Image] = {}
        if hashlib.sha256(self.rom).hexdigest() != RED_SHA256:
            raise ValueError("Use the clean US Red dump for the map atlas")
        origins = self.connect()
        min_x, min_y = map(int, np.min(list(origins.values()), axis=0))
        self.origins = {m: (x - min_x, y - min_y) for m, (x, y) in origins.items()}

    def header(self, m: int) -> int:
        ptr = struct.unpack_from("<H", self.rom, HEADERS + 2 * m)[0]
        return address(self.rom[BANKS + m], ptr)

    def connect(self) -> dict[int, tuple[int, int]]:
        """Place all connected overworld maps in 16×16 movement tiles."""
        origins = {0: (0, 0)}
        pending = deque([0])
        while pending:
            m = pending.popleft()
            x, y = origins[m]
            header = self.header(m)
            h, w = self.rom[header + 1 : header + 3]
            flags = self.rom[header + 9]
            entry = header + 10
            for bit in (8, 4, 2, 1):  # north, south, west, east
                if not flags & bit:
                    continue
                n = self.rom[entry]
                dy, dx = struct.unpack_from("bb", self.rom, entry + 7)
                entry += 11
                if n in origins:
                    continue
                other = self.header(n)
                nh, nw = self.rom[other + 1 : other + 3]
                if bit in (8, 4):
                    origins[n] = x - dx, y + (-nh if bit == 8 else h) * 2
                else:
                    origins[n] = x + (-nw if bit == 2 else w) * 2, y - dy
                pending.append(n)
        return origins

    def blocks(self, m: int) -> tuple[int, np.ndarray]:
        bank = self.rom[BANKS + m]
        kind, h, w, ptr = struct.unpack_from("<BBBH", self.rom, self.header(m))
        offset = address(bank, ptr)
        grid = np.frombuffer(self.rom, np.uint8, h * w, offset).reshape(h, w)
        return kind, grid

    def tile_ids(self, m: int) -> np.ndarray:
        kind, grid = self.blocks(m)
        bank, table = struct.unpack_from("<BH", self.rom, TILESETS + 12 * kind)
        blocks = np.frombuffer(
            self.rom, np.uint8, 16 * (int(grid.max()) + 1), address(bank, table)
        ).reshape(-1, 4, 4)
        h, w = grid.shape
        return blocks[grid].transpose(0, 2, 1, 3).reshape(4 * h, 4 * w)

    def image(self, m: int) -> Image.Image:
        if m in self.images:
            return self.images[m]
        ids = self.tile_ids(m)
        kind, _ = self.blocks(m)
        bank, _, gfx = struct.unpack_from("<BHH", self.rom, TILESETS + 12 * kind)
        pos = address(bank, gfx)
        sheet = tiles(self.rom[pos : pos + 16 * (int(ids.max()) + 1)])
        h, w = ids.shape
        pixels = sheet[ids].transpose(0, 2, 1, 3).reshape(h * 8, w * 8)
        self.images[m] = Image.fromarray(LCD[pixels])
        return self.images[m]

    def world(self) -> Image.Image:
        """Join 36 connected maps at native resolution. Leave non-map space dark."""
        width = max(x * 16 + self.image(m).width for m, (x, _) in self.origins.items())
        height = max(
            y * 16 + self.image(m).height for m, (_, y) in self.origins.items()
        )
        result = Image.new("RGB", (width, height), "#0b1520")
        for m, (x, y) in self.origins.items():
            result.paste(self.image(m), (16 * x, 16 * y))
        return result
