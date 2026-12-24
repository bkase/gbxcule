"""Training-only distances read from the currently loaded map."""

from __future__ import annotations

from collections import deque
from functools import lru_cache
from pathlib import Path

import numpy as np


def terrain_distances(floor, targets, *, pushing=False, ledges=None, cavern=None):
    """Terrain distance to live features, ignoring other sprites.

    A boulder can approach a tile only if the player has room behind it.
    This excludes dead ends that look promising under Manhattan distance.
    Return only distances, without a path, player targets or actions.
    """
    walkable = np.pad(floor, 2)
    jumps = None if ledges is None else np.pad(ledges, 2)
    # In Cavern, exposed edges of elevated ground are passable tiles
    # individually. TilePairCollisionsLand disallows crossing their seam.
    level = None
    if cavern is not None:
        level = np.pad(
            np.where(
                cavern == 5,
                1,
                np.where(np.isin(cavern, [0x20, 0x41, 0x2A, 0x21]), -1, 0),
            ),
            2,
        )

    def connected(y, x, dy, dx):
        return level is None or level[y, x] * level[y + dy, x + dx] != -1

    distance = np.full(walkable.shape, np.inf)
    distance[2:-2, 2:-2][targets] = 0
    queue = deque(map(tuple, np.argwhere(distance == 0)))
    while queue:
        y, x = queue.popleft()
        # South-facing ledges work only downhill. In a reverse distance
        # pass, credit the takeoff square from the landing side.
        if (
            jumps is not None
            and jumps[y - 1, x]
            and walkable[y - 2, x]
            and np.isinf(distance[y - 2, x])
        ):
            distance[y - 2, x] = distance[y, x] + 1
            queue.append((y - 2, x))
        for dy, dx in ((0, 1), (0, -1), (1, 0), (-1, 0)):
            if (
                walkable[y + dy, x + dx]
                and connected(y, x, dy, dx)
                and (
                    not pushing
                    or (
                        walkable[y + 2 * dy, x + 2 * dx]
                        and connected(y + dy, x + dx, dy, dx)
                    )
                )
                and np.isinf(distance[y + dy, x + dx])
            ):
                distance[y + dy, x + dx] = distance[y, x] + 1
                queue.append((y + dy, x + dx))
    return distance[2:-2, 2:-2]


class Terrain:
    """Decode collision tiles from the renderer's loaded block IDs."""

    def __init__(self, blocks, collision, count, *, target=None):
        self.target = target
        rom = Path("red.gb").read_bytes()
        # A 4x4 block has four collision tiles, one per 2x2 walking cell.
        layout = np.frombuffer(rom, np.uint8, count * 16, blocks).reshape(count, 4, 4)
        self.cells = layout[:, 1::2, ::2]
        self.floor = list(rom[collision : collision + 64].split(b"\xff", 1)[0])
        self.distances = lru_cache(maxsize=32)(self._distances)

    def read(self, row, exits=(), *, walking=False):
        height, width = map(int, row[0x1368:0x136A])
        length = (height + 6) * (width + 6)
        if not height or not width or length > 0x500:
            return None
        return self.distances(
            height, width, row[0x6E8 : 0x6E8 + length].tobytes(), exits, walking
        )

    def _distances(self, height, width, data, exits, walking):
        # Read only the current map from wOverworldMap. Skip its border
        # of three blocks on each side. Recompute if a barrier changes.
        blocks = np.frombuffer(data, np.uint8).reshape(height + 6, width + 6)
        inner = blocks[3:-3, 3:-3]
        if (inner >= len(self.cells)).any():
            return None
        tiles = self.cells[inner].transpose(0, 2, 1, 3).reshape(height * 2, width * 2)
        floor = np.isin(tiles, self.floor)
        if self.target is not None:
            return terrain_distances(
                floor, tiles == self.target, pushing=not walking, cavern=tiles
            )
        targets = np.zeros_like(floor)
        for y, x in exits:
            if y < height * 2 and x < width * 2:
                targets[y, x] = True
        return terrain_distances(floor, targets, ledges=tiles == 0x37)


class OutdoorExits:
    """Prefer a reachable outdoor entrance to a higher-priority room."""

    def __init__(self, regions):
        self.regions = regions
        # Overworld_Block and Overworld_Coll in the verified ROM.
        self.terrain = Terrain(0x645E0, 0x1735, 256)

    def __call__(self, w):
        score = np.zeros(len(w))
        outdoor = (w[:, 0x1367] == 0) & (w[:, 0x1057] == 0)
        for i in np.flatnonzero(outdoor):
            row = w[i]
            current = self.regions[row[0x135E]]
            warps = row[0x13AF:0x142F].reshape(-1, 4)[: row[0x13AE]]
            exits = tuple(
                (int(y), int(x))
                for y, x, _, dest in warps
                if dest != 255 and self.regions[dest] > current
            )
            if exits:
                distance = self.terrain.read(row, exits)
                y, x = row[0x1361:0x1363]
                if (
                    distance is not None
                    and y < distance.shape[0]
                    and x < distance.shape[1]
                ):
                    score[i] = max(0, 100 - 1.5 * distance[y, x])
        return score


class CaveBoulders:
    """Score live Strength puzzles using the game's own terrain and sprites."""

    def __init__(self, *, drop=False):
        # Cavern_Block and Cavern_Coll in the verified ROM. The lower-left
        # collision tile distinguishes a hole (0x22) from a switch (0x2D).
        self.drop = drop
        self.terrain = Terrain(0x6D0C0, 0x17AC, 128, target=0x22 if drop else 0x2D)

    def __call__(self, w):
        result = np.zeros(len(w))
        cave = np.isin(w[:, 0x135E], [108, 194, 198]) & (w[:, 0x1367] == 17)
        active = cave & (w[:, 0x1057] == 0) & ((w[:, 0x1728] & 1) != 0)
        present = np.arange(15) < w[:, 0x14E1, None]
        boulders = present & (w[:, 0x110:0x200:16] == 63)
        for i in np.flatnonzero(active & boulders.any(1)):
            row = w[i]
            distances = self.terrain.read(row)
            if distances is None:
                continue
            y, x = map(int, row[0x1361:0x1363])
            bonus = 0.0
            if self.drop and y < distances.shape[0] and x < distances.shape[1]:
                approach = self.terrain.read(row, walking=True)
                if approach is not None:
                    bonus = max(0, 110 - 2 * approach[y, x])
            for j in np.flatnonzero(boulders[i]):
                sy = int(row[0x214 + 16 * j]) - 4
                sx = int(row[0x215 + 16 * j]) - 4
                if 0 <= sy < distances.shape[0] and 0 <= sx < distances.shape[1]:
                    near = max(0, 16 - abs(y - sy) - abs(x - sx))
                    score = 6 * (40 - distances[sy, sx]) + near + bonus
                    # One solved or unreachable section should not mask the
                    # progress of a second boulder elsewhere on this floor.
                    result[i] += max(0, score)
        return result
