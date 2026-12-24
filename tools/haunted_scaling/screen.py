"""C.1 observation boundary. Only BG maps, OAM, and PPU registers enter."""

from typing import NamedTuple

import numpy as np

# A twenty-byte replacement for OBS_V1's duplicate HUD rows.
HUD = (
    (0, 2),
    (0, 3),
    (0, 4),
    (0, 5),  # enemy name
    (11, 5),  # tens of selected move's PP, ones at grid[53]
    (13, 5),
    (14, 5),
    (15, 5),
    (16, 5),  # four move cursors
    (14, 6),
    (16, 6),  # move initials missed by the grid
    (14, 9),
    (14, 15),
    (16, 9),
    (16, 15),  # fight/party/item/run cursors
    (14, 10),
    (16, 10),  # fight and item labels
    (14, 1),
    (14, 2),
    (16, 1),  # dialogue
)


class Screen(NamedTuple):
    maps: np.ndarray  # $9800..$9fff
    oam: np.ndarray  # $fe00..$fe9f
    registers: np.ndarray  # $ff40..$ff4b, only LCDC/SCY/SCX/WY/WX used


def ppu(ram, *, transfer=None) -> Screen:
    """Narrow the emulator image before handing anything to the actor."""
    slices = (ram[:, 6144:8192], ram[:, 16384:16544], ram[:, 16704:16716])
    if transfer is None:
        return Screen(*slices)
    return Screen(*(transfer(x) for x in slices))


def compose(screen: Screen):
    maps, oam, registers = screen
    lcdc, sy, sx, wy, wx = registers[:, [0, 2, 3, 10, 11]].astype(np.int32).T
    r, c = np.arange(18)[:, None], np.arange(20)
    scy, scx = sy >> 3, sx >> 3
    wr = r - (wy[:, None, None] >> 3)
    wc = c - np.maximum(0, (wx[:, None, None] - 7) >> 3)
    window = ((lcdc[:, None, None] & 32) != 0) & (wr >= 0) & (wc >= 0)
    bg = (
        ((lcdc & 8) << 7)[:, None, None]
        + ((scy[:, None, None] + r) & 31) * 32
        + ((scx[:, None, None] + c) & 31)
    )
    win = ((lcdc & 64) << 4)[:, None, None] + wr * 32 + wc
    index = np.where(window, win, bg)
    tiles = maps[np.arange(len(maps))[:, None, None], index]
    sprites = oam.reshape(-1, 40, 4)
    y, x = sprites[:, :, 0], sprites[:, :, 1]
    valid = (y >= 8) & (y < 152) & (x >= 8) & (x < 168)
    ranks = np.cumsum(valid, axis=1)
    i, j = np.nonzero(valid & (ranks <= 8))
    visible = np.zeros((len(maps), 8, 4), np.uint8)
    visible[i, ranks[i, j] - 1] = sprites[i, j]
    flags = np.column_stack(((lcdc >> 3) & 15, (scy & 1) | ((scx & 1) << 1)))
    return tiles, visible, flags.astype(np.uint8)


def observe(screen: Screen, previous, released, *, version="v2"):
    tiles, sprites, flags = compose(screen)
    n = len(tiles)
    grid = tiles[:, 1::2, ::2].reshape(n, 90)
    if version == "v1":
        hud = tiles[:, 13:16:2, ::2]
    elif version == "odd":
        hud = tiles[:, 13:16:2, 1::2]
    elif version in ("v2", "compact"):
        r, c = zip(*HUD, strict=True)
        hud = tiles[:, r, c]
    elif version == "rows":
        hud = tiles[:, 12:15:2, ::2]
    elif version == "full":
        hud = tiles
    else:
        raise ValueError(version)
    if version in ("v1", "compact"):
        sprites[:, :, :2] >>= 3
        sprites = sprites[:, :, :3]
    parts = (
        grid,
        hud.reshape(n, -1),
        sprites.reshape(n, -1),
        np.broadcast_to(previous, (n,))[:, None],
        np.broadcast_to(released, (n,))[:, None],
        flags,
    )
    return np.hstack(parts).astype(np.uint8, copy=False)
