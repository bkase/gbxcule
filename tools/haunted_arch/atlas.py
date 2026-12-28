"""Offline terrain supervision for the Hall of Fame experts.

Reconstruct the terrain behind the 9x10 observations from the training
image. Collision data and distances never enter a classifier input.
"""

from __future__ import annotations

from collections import deque
from functools import cache
from pathlib import Path

import numpy as np

from .forest import fit
from .terrain import MOVES, archive, path


@cache
def rom() -> bytes:
    return Path("red.gb").read_bytes()


@cache
def decode(i: int):
    x, _, w = archive()
    r = w[i]
    h, b = map(int, r[0x1368:0x136A])
    m = r[0x6E8 : 0x6E8 + (h + 6) * (b + 6)].reshape(h + 6, b + 6)
    bank, lo, hi = map(int, r[0x152B:0x152E])
    base = (bank - 1) * 16384 + hi * 256 + lo
    blocks = np.frombuffer(rom(), np.uint8, 4096, base).reshape(256, 4, 4)[:, 1::2, ::2]
    full = blocks[m].transpose(0, 2, 1, 3).reshape(2 * h + 12, 2 * b + 12)
    z = int(r[0x1530]) + 256 * int(r[0x1531])
    tiles = list(rom()[z : z + 256].split(b"\xff", 1)[0])
    grid = full[6:-6, 6:-6]
    floor = np.isin(grid, tiles)
    objects = {
        (int(r[0x215 + 16 * j]) - 4, int(r[0x214 + 16 * j]) - 4): int(r[0x110 + 16 * j])
        for j in range(int(r[0x14E1]))
    }
    warps = {
        (int(u), int(v)): int(dest)
        for v, u, _, dest in r[0x13AF:0x142F].reshape(-1, 4)[: r[0x13AE]]
    }
    return full, grid, floor, objects, warps


def crop(i: int, u: int, v: int) -> np.ndarray:
    return decode(i)[0][v + 2 : v + 11, u + 2 : u + 12].reshape(-1)


Goal = tuple[int, int, int, int]


@cache
def signature(i: int, u: int, v: int, limit: int = 90):
    """Separate a landmark from adjacent crops, then from other maps."""
    full, g, _, _, _ = decode(i)
    ref = crop(i, u, v)[:limit]
    patches = np.lib.stride_tricks.sliding_window_view(full, (9, 10))[
        2 : 2 + g.shape[0], 2 : 2 + g.shape[1]
    ]
    nearby = patches.reshape(-1, 90)[:, :limit]
    broad = archive()[0][::31, :limit]
    tests = []
    candidates = np.vstack((nearby, broad))
    for _ in range(9):
        matches = candidates == ref
        score = matches.sum(0)
        for col, _ in tests:
            score[col] = len(candidates) + 1
        col = int(score.argmin())
        tests.append((col, int(ref[col])))
        candidates = candidates[matches[:, col]]
    return tests


def field(i: int, u: int, v: int, final: int, *, blocked=(), clear=(), swim=False):
    """Reverse flood from a visual goal with absorbing doors and ledges."""
    _, g, mask, objects, warps = decode(i)
    f = mask.copy()
    if swim:
        f |= g == 20
    cave = archive()[2][i, 0x1367] == 17
    out = archive()[2][i, 0x1367] == 0
    for a, b in (*objects, *blocked):
        if a >= 0 and b >= 0:
            f[b, a] = False
    for a, b in clear:
        f[b, a] = True
    labels = {(u, v): final}
    todo = deque(labels)
    while todo:
        a, b = todo.popleft()
        for (dx, dy), act in MOVES.items():
            x, y = a - dx, b - dy
            if out and dy == 1 and y > 0 and g[y, x] == 55:
                y -= 1
            if not (0 <= x < f.shape[1] and 0 <= y < f.shape[0]) or (x, y) in labels:
                continue
            if not f[y, x] and (x, y) not in warps:
                continue
            if cave and (
                (g[y, x] == 5 and g[b, a] in (32, 33, 42, 65))
                or (g[b, a] == 5 and g[y, x] in (32, 33, 42, 65))
            ):
                continue
            labels[x, y] = act
            if (x, y) not in warps:
                todo.append((x, y))
    return {crop(i, x, y).tobytes(): a for (x, y), a in labels.items()}


@cache
def terrain(goals: tuple[Goal, ...], trails=(), blocked=(), clear=(), swim=False):
    labels = {}
    for i, u, v, final in goals:
        labels.update(
            field(
                i,
                u,
                v,
                final,
                blocked=[(x, y) for k, x, y in blocked if k == i],
                clear=[(x, y) for k, x, y in clear if k == i],
                swim=swim,
            )
        )
    x, _, _ = archive()
    for start, end, last in trails:
        for j, act in path(start, end, last, reject_fades=True):
            labels[x[j, :90].tobytes()] = act
    return fit(
        np.frombuffer(b"".join(labels), np.uint8).reshape(-1, 90),
        np.array(list(labels.values())),
        seed=133,
        trees=3,
        max_depth=100,
    )
