"""Training-only segmentation and translation augmentation of the H3 replay."""

from __future__ import annotations

from functools import cache
from pathlib import Path

import numpy as np

from tools.haunted_scaling.screen import observe, ppu

CACHE = Path("target/haunted_h3")
A, B, UP, DOWN, LEFT, RIGHT = 1, 2, 4, 5, 6, 7
MOVES = {(0, -1): UP, (0, 1): DOWN, (-1, 0): LEFT, (1, 0): RIGHT}

# Inclusive supervised segments, last attempted direction at each warp.
# This information is discarded before emitting the model. Gates between
# visits to the same location depend only on visible landmark detections.
LAB_EXIT = [(0, 8, DOWN), (11, 28, UP), (29, 83, UP)]
CENTER_EXIT = [(2507, 2511, DOWN)]
STAGES = [
    LAB_EXIT + [(84, 111, UP)],  # Outbound
    [
        (142, 145, DOWN),
        (148, 176, DOWN),
        (177, 262, DOWN),
        (263, 284, UP),
        (287, 298, RIGHT),
    ],
    [(543, 558, DOWN)]
    + LAB_EXIT
    + [
        (779, 893, UP),
        (894, 1745, UP),
        (1748, 1761, UP),
        (1764, 2217, UP),
        (2253, 2313, UP),
        (2324, 2356, UP),
        (2357, 2374, UP),
        (2414, 2419, UP),
    ],
    CENTER_EXIT + [(4190, 4296, UP), (4300, 4514, RIGHT)],
    [(5680, 5695, DOWN), (3360, 3738, UP), (2414, 2419, UP)],
    CENTER_EXIT
    + [
        (6793, 6862, RIGHT),
        (6863, 8584, UP),
        (8585, 8640, UP),
        (8643, 9159, LEFT),
        (9163, 9190, RIGHT),
        (9194, 11906, DOWN),
        (11909, 11927, RIGHT),
        (11931, 12068, RIGHT),
        (12069, 12088, UP),
        (12091, 12290, UP),
    ],
    [(12405, 12409, DOWN), (12412, 12433, UP), (12436, 12951, RIGHT)],
    [(13267, 13290, DOWN), (13293, 13324, UP), (12091, 12290, UP)],
]


@cache
def archive():
    ram = np.load(CACHE / "ram.npy", mmap_mode="r")
    actions = np.load(CACHE / "actions.npy")
    if ram.shape != (91233, 16896) or actions.shape != (91232,):
        raise ValueError("Run the full H3 CPU replay first")
    x = np.vstack(
        [
            observe(ppu(ram[i : i + 1024]), 0, 0, version="compact")
            for i in range(0, len(ram), 1024)
        ]
    )
    x[1:, 134] = actions
    return x, actions, ram[:, 8192:16384]


def path(start, end, final, *, reject_fades: bool = False):
    """Erase loops in the successful walk. Use adjacent poses as labels."""
    x, actions, w = archive()
    visits = {}
    for i in range(start, end + 1) if end >= start else range(start, end - 1, -1):
        if (
            w[i, 0x1057]
            or (reject_fades and (x[i, :90] == 255).any())
            or (
                start >= 29049
                and ((x[i, :90] == 127).all() or (x[i, [5, 15, 25, 35]] == 124).all())
            )
            or x[i, 60] == 124
            or x[i, 110] != 9
            or x[i, 137]
            or x[i, 111] not in (9, 10)
        ):
            continue
        key = tuple(map(int, w[i, [0x1362, 0x1361]]))
        if key in visits:
            while next(reversed(visits)) != key:
                visits.popitem()
        visits[key] = i
    coords = list(visits)
    for j, (loc, i) in enumerate(visits.items()):
        act = final
        if j + 1 < len(coords):
            dx, dy = np.subtract(coords[j + 1], loc)
            act = MOVES.get((np.sign(dx), np.sign(dy)), int(actions[i]))
        if act >= 4:
            yield i, act


def examples(
    phase: int,
    radius: int,
    bill: bool = False,
    surge: bool = False,
    tunnel: bool = False,
    reject_fades: bool = False,
):
    """Learn the last departure at repeated poses and local return actions.

    Translate terrain only, never OAM, and fill newly exposed cells from
    overlapping demonstrations. No coordinates survive feature generation.
    """
    x, _, w = archive()
    labels: dict[bytes, tuple[int, int]] = {}
    later = {
        10: [*CENTER_EXIT, (2374, 2358, DOWN), (2356, 2333, UP)],
        11: CENTER_EXIT
        + [(20270, 20327, UP), (20328, 20383, RIGHT), (20384, 21070, UP)],
        12: [(21167, 21206, UP)],
        13: [(21265, 21290, DOWN)],
        14: [
            (21362, 21383, DOWN),
            (21698, 21784, LEFT),
            (21787, 21844, DOWN),
            (21848, 21875, UP),
            (21879, 21885, UP),
        ],
        15: CENTER_EXIT
        + [
            (21935, 22068, UP),
            (22072, 22219, UP),
            (22222, 22497, DOWN),
            (22500, 22552, UP),
            (22556, 22561, UP),
            (22565, 22605, DOWN),
            (22609, 22612, DOWN),
            (22616, 24116, DOWN),
            (24119, 24260, UP),
        ],
        16: [(24273, 24282, UP)],
        17: CENTER_EXIT
        + [
            (24430, 24600, DOWN),
            (24602, 24605, DOWN),
            (24608, 24650, LEFT),
            (24654, 25779, UP),
            (25783, 25820, RIGHT),
        ],
        18: [
            (25911, 26481, LEFT),
            (26485, 26539, UP),
            (26543, 26586, UP),
            (26590, 26642, UP),
            (26646, 26726, UP),
            (26730, 26740, UP),
        ],
    }
    later.update(
        {
            28: [(29049, 29128, DOWN), (29131, 29168, UP)],
            29: [(29176, 29211, LEFT), (24252, 24260, UP), (2414, 2419, UP)],
            30: CENTER_EXIT
            + [
                (26854, 26868, UP),
                (29211, 29215, UP),
                (29218, 29286, UP),
                (29289, 29293, RIGHT),
                (29296, 29340, UP),
                (29343, 29352, DOWN),
                (29356, 29401, UP),
                (29402, 29426, UP),
            ],
            31: [(29435, 29608, RIGHT), (29609, 29725, RIGHT)],
            32: [(29756, 31465, RIGHT), (31466, 31515, UP), (2414, 2419, UP)],
            33: CENTER_EXIT
            + [
                (31626, 31799, UP),
                (31802, 31962, UP),
                (31965, 32825, LEFT),
                (32828, 33308, UP),
                (33311, 34233, LEFT),
                (34236, 34719, RIGHT),
                (34722, 35751, DOWN),
                (35752, 35765, UP),
                (2414, 2419, UP),
            ],
            34: CENTER_EXIT
            + [
                (36011, 36018, LEFT),
                (36019, 36522, UP),
                (36525, 36531, UP),
                (36534, 36586, LEFT),
                (36589, 36597, DOWN),
                (36600, 36661, LEFT),
                (36662, 36784, RIGHT),
            ],
            35: [(36794, 37120, DOWN)],
            36: [(37131, 37213, UP), (37217, 38592, RIGHT)],
            37: [(38637, 39813, UP)],
        }
    )
    if surge:
        later[18][-1] = (2414, 2419, UP)
        later[22] = CENTER_EXIT + [(26854, 27057, RIGHT)]
        later[25] = [(27366, 27402, UP), (27406, 27504, RIGHT)]
    if bill:
        later[11].append((21073, 21115, DOWN))
    segments = STAGES[phase] if phase < len(STAGES) else later[phase]
    for start, end, last in segments:
        mosaic = np.full((280, 280), 255, np.uint8)
        # On the final Rock Tunnel floor the last frame at a trainer can
        # be a full-screen flash. Keep the preceding terrain for that pose.
        patches = list(
            path(start, end, last, reject_fades=reject_fades and phase == 33)
        )
        if tunnel and start == 33311:
            # Reinstate the actual adjacent crops on the detour west of the
            # trainer. A synthetic one-cell shift misses the unseen column.
            patches.extend([(33977, RIGHT), (34169, RIGHT), (34149, UP), (34148, UP)])
        for i, _ in patches:
            u, v = map(int, w[i, [0x1362, 0x1361]])
            mosaic[v + 4 : v + 13, u + 4 : u + 14] = x[i, :90].reshape(9, 10)
        if start == 6863:
            for u in (22, 23, 24):
                key = mosaic[9:18, u + 4 : u + 14].tobytes()
                labels[key] = (0, RIGHT)
        for i, act in patches:
            if i == 34182:
                act = UP
            if i == 8065:
                act = RIGHT
            u, v = map(int, w[i, [0x1362, 0x1361]])
            labels[x[i, :90].tobytes()] = (0, act)
            for dy in range(-radius, radius + 1):
                for dx in range(-radius, radius + 1):
                    dist = abs(dx) + abs(dy)
                    if not 0 < dist <= radius:
                        continue
                    z = mosaic[
                        v + 4 + dy : v + 13 + dy, u + 4 + dx : u + 14 + dx
                    ].copy()
                    missing = z == 255
                    z[missing] = x[i, :90].reshape(9, 10)[missing]
                    key = z.tobytes()
                    if key not in labels or labels[key][0] > dist:
                        move = (
                            (UP if dy > 0 else DOWN)
                            if dy
                            else (LEFT if dx > 0 else RIGHT)
                        )
                        labels[key] = (dist, move)
    features = np.frombuffer(b"".join(labels), np.uint8).reshape(-1, 90)
    actions = np.array([a for _, a in labels.values()])
    return features, actions


def cue(anchor: int, columns: range, length: int = 7) -> list[tuple[int, int]]:
    """Pick a small conjunction of glyphs that separates a training landmark."""
    x = archive()[0]
    ref = x[anchor]
    negatives = x[:, columns]
    active = list(columns)
    tests = []
    for _ in range(length):
        matches = negatives == ref[active]
        index = int(matches.sum(0).argmin())
        col = active.pop(index)
        tests.append((col, int(ref[col])))
        negatives = np.delete(negatives[matches[:, index]], index, axis=1)
    return tests


@cache
def intro_examples():
    """Split H4's 32 perturbed demonstrations at two visible landmarks."""
    x = archive()[0]
    before, after = [], []
    for i in range(32):
        rows = np.fromfile(
            f"target/haunted_coldboot/examples/{i}.bin", np.uint8
        ).reshape(-1, 139)
        portraits = np.flatnonzero((rows[:, [0, 10, 20]] == 102).all(1))
        if not len(portraits):
            continue
        p = portraits[0]
        exits = np.flatnonzero((rows[p:, :90] == x[7, :90]).all(1))
        if len(exits):
            before.append(rows[:p])
            after.append(rows[p : p + exits[0]])
    early = np.vstack(before)
    # Only retain field screens seen in the bedroom, house and Pallet.
    # Include post-blackout exit images, absent from the Kanto clean run.
    home = early[
        ~np.isin(early[:, 0], [15, 17, 13, 29])
        & (early[:, 110] == 9)
        & (early[:, 60] != 124)
        & (early[:, 138] >= 4)
    ]
    return early, np.vstack(after), home
