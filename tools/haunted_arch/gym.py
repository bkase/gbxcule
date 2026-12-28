"""Learn local movement towards the 15 switch panels and the Vermilion leader.

All geometry stays in training. The SM83 sees local tile comparisons and
the facing sprite, without the world map or the randomly chosen switches.
"""

from collections import deque

import numpy as np

from .forest import Expert, fit
from .terrain import MOVES, RIGHT, A, archive

# Search panels in a serpentine order. On each positive first lock this
# also attempts an adjacent second lock before continuing the search.
PANELS = [
    (u, v) for v in (11, 9, 7) for u in ((0, 2, 4, 6, 8) if v != 9 else (8, 6, 4, 2, 0))
]
LEADER = (4, 1)


def floor(closed: bool) -> np.ndarray:
    x, _, w = archive()
    # Vote across overlapping views. Use the unlit gate until the lock
    # message confirms that the exit is open.
    counts = np.zeros((26, 20, 256), np.uint16)
    yy, xx = np.indices((9, 10))
    for i in range(27406, 28623):
        if (
            x[i, 110] != 9
            or x[i, 60] == 124
            or x[i, 137]
            or x[i, 5] == 124
            or w[i, 0x1057]
            or (x[i, :90] == 255).any()
        ):
            continue
        u, v = map(int, w[i, [0x1362, 0x1361]])
        counts[v + yy, u + xx, x[i, :90].reshape(9, 10)] += 1
    grid = counts.argmax(2).astype(np.uint8)
    grid[counts.max(2) == 0] = 15
    grid[8, 8:10] = 48 if closed else 17
    return grid


def approach(
    grid: np.ndarray, goal: tuple[int, int], seed: int, *, west: bool = False
) -> Expert:
    # Reverse BFS labels a recovery direction at every passable crop,
    # including cells never stepped on by the demonstration.
    occupied = {(x + 1, y) for x, y in PANELS}
    occupied.update(
        {(3, 8), (1, 10), (2, 10), (3, 10), (9, 6), (4, 14), (3, 14), (6, 14), (5, 1)}
    )
    if west:
        occupied.add((0, 10))
    labels = {goal: RIGHT}
    todo = deque(labels)
    while todo:
        u, v = todo.popleft()
        for (dx, dy), action in MOVES.items():
            xy = (u - dx, v - dy)
            x, y = xy
            if xy in occupied or xy in labels:
                continue
            if 0 <= x < 10 and 1 <= y <= 17 and (y >= 6 or 4 <= x <= 5 or y < 4):
                labels[xy] = action
                todo.append(xy)
    terrain = []
    y = []
    for (u, v), action in labels.items():
        for facing in (9, 10):
            row = np.zeros(112, np.uint8)
            row[:90] = grid[v : v + 9, u : u + 10].ravel()
            row[111] = facing
            terrain.append(row)
            y.append(A if (u, v) == goal and facing == 10 else action)
    return fit(np.stack(terrain), np.array(y), seed=seed)


def specialists() -> dict[str, Expert]:
    grid = floor(True)
    experts = {
        f"panel-{i}": approach(grid, goal, 710 + i) for i, goal in enumerate(PANELS)
    }
    experts["leader"] = approach(floor(False), LEADER, 730)
    return experts
