"""Gather imitation targets in fresh, unmodified, no-save Red sessions.

Map coordinates are used here only, to label examples from live play. Neither
the teacher nor its waypoints are used by the actor. Store only the 138-byte
observation and one target button per example.
"""

from __future__ import annotations

import argparse
import hashlib
import io
import random
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from pyboy import PyBoy

from gbxcule.rl.haunted_sm83 import RED_SHA256
from gbxcule.rl.haunted_spec import extract_obs

from . import BUTTONS, DOWN, LEFT, RIGHT, ROOT, START, UP, A, B

# Directed segments of the training teacher's navigation field. Off the
# centerline steer toward the closest point, including after a sticky turn.
TRAILS = {
    (38, False): [(3, 6), (5, 6), (5, 1), (7, 1)],
    (37, False): [(7, 1), (7, 6), (3, 6), (3, 8)],
    (0, False): [(12, 12), (9, 12), (9, 6), (10, 6), (10, -1)],
    (12, False): [
        (10, 35),
        (10, 28),
        (8, 28),
        (8, 26),
        (12, 26),
        (12, 21),
        (11, 21),
        (11, 20),
        (9, 20),
        (9, 18),
        (13, 18),
        (13, 17),
        (15, 17),
        (15, 11),
        (14, 11),
        (14, 3),
        (12, 3),
        (12, 2),
        (11, 2),
        (11, -1),
    ],
    (1, False): [
        (21, 35),
        (21, 32),
        (20, 32),
        (20, 28),
        (19, 28),
        (19, 21),
        (29, 21),
        (29, 19),
    ],
    (42, True): [(2, 5), (2, 6), (3, 6), (3, 8)],
    (1, True): [(29, 20), (21, 20), (21, 26), (20, 26), (20, 36)],
    (12, True): [
        (10, 0),
        (10, 3),
        (8, 3),
        (8, 11),
        (7, 11),
        (7, 15),
        (8, 15),
        (8, 16),
        (9, 16),
        (9, 18),
        (11, 18),
        (11, 20),
        (12, 20),
        (12, 30),
        (11, 30),
        (11, 36),
    ],
    (0, True): [(11, 0), (11, 2), (16, 2), (16, 12), (12, 12), (12, 11)],
}


def toward(x, y, tx, ty):
    if x != tx:
        return RIGHT if x < tx else LEFT
    return DOWN if y < ty else UP


def directions(points):
    result = {}
    for (x, y), (u, v) in zip(points[:-1], points[1:], strict=True):
        while (x, y) != (u, v):
            result[x, y] = toward(x, y, u, v)
            x += (u > x) - (u < x)
            y += (v > y) - (v < y)
    return result


FIELDS = {key: directions(points) for key, points in TRAILS.items()}


def navigate(k, x, y, flags, party, parcel, face):
    if k == 40:
        if x != 5 and y >= 4:
            return toward(x, y, 5, y)
        if party and not parcel:
            return DOWN
        if y > 3:
            return UP
        if x != 5:
            return DOWN
        if parcel:
            return A if face == 4 else UP
        return A if face == 12 else RIGHT
    if k == 0 and not parcel and x < 9 and y <= 6:
        return RIGHT
    if k == 0 and not parcel and y <= 6 and x == 10:
        return UP
    if k == 0 and not parcel and x < 9 and not flags:
        return UP
    if k == 42 and not parcel:
        return A
    if k in (39, 41, 43):  # neighboring houses and the Pokémon Center
        if y < 6:
            return DOWN
        return DOWN if x == 3 else toward(x, y, 3, y)
    field = FIELDS.get((k, bool(parcel)))
    if not field:
        return A
    if (x, y) in field:
        return field[x, y]
    u, v = min(field, key=lambda p: abs(p[0] - x) + abs(p[1] - y))
    return toward(x, y, u, v)


def label(o, k, x, y, flags, party, parcel, face, battle):
    if o[1:5].tobytes() == bytes.fromhex("84939284"):
        return B  # Options
    if o[21:25].tobytes() == bytes.fromhex("80818283"):
        return START  # accept name
    if battle:
        if battle == 1 and o[105] == 133 and o[106] == 136:
            for cursor, action in zip(o[101:105], (RIGHT, DOWN, RIGHT, A), strict=True):
                if cursor == 237:
                    return action
        return A
    if o[60] == 124 or not o[110] or not (party or flags or k in (37, 38) or x):
        return A
    if o[5] == o[15] == o[25] == o[35] == 124:
        return B
    return navigate(k, x, y, flags, party, parcel, face)


def episode(seed: int):
    rng = random.Random(seed)
    rom = Path("red.gb").read_bytes()
    assert hashlib.sha256(rom).hexdigest() == RED_SHA256
    g = PyBoy(io.BytesIO(rom), window="null", sound_emulated=False)
    g.set_emulation_speed(0)
    m = g.memory
    seen = set()
    bursts = []
    previous = 0
    released = False
    stats = Counter()
    rows = []
    stalled = 0
    last = None

    # Every disturbance below is a real button sent to the running emulator.
    # The teacher cannot undo or rewind a takeover.
    def hijack(name, keys):
        if name not in seen and not bursts and seed % 8:
            seen.add(name)
            bursts.extend(keys)
            stats["bursts"] += 1

    try:
        for _ in range(1500):
            o = extract_obs(
                m[0x8000:0xA000],
                m[0xFE00:0xFEA0],
                m[0xFF00:0xFF4C],
                previous,
                int(released),
                compact=True,
            )
            k, x, y, flags, party, parcel, face, battle = (
                m[j]
                for j in (
                    0xD35E,
                    0xD362,
                    0xD361,
                    0xD74B,
                    0xD163,
                    0xD74E,
                    0xC109,
                    0xD057,
                )
            )
            if parcel == 3:
                stats["delivered"] = 1
                break
            if k == 42:
                stats["shop"] = 1
            if flags & 8:
                stats["rival"] = 1
            if battle == 1:
                stats["wild"] = 1
            if o[1:5].tobytes() == bytes.fromhex("84939284"):
                stats["options"] = 1
            if k == 38 and o[110] == 9:
                stats["room"] = 1
            if k == 40:
                stats["lab"] = 1
            target = label(o, k, x, y, flags, party, parcel, face, battle)
            if o[0] == 124 and o[7] == 124 and o[20] == 125 and not k:
                hijack("option", [DOWN, A])
            if target >= 4 and o[110] == 9 and not battle:
                if k == 38:
                    hijack("bedroom", [LEFT] * rng.randint(1, 2) + [START])
                if k == 37 and y == 6:
                    hijack("house", [RIGHT, START])
                if k == 0 and not flags and x == 8:
                    hijack("pallet", [LEFT, LEFT])
                if k == 40 and flags == 131 and not party:
                    hijack("balls", [DOWN, START])
                if k == 40 and flags & 8 and not parcel and y == 9:
                    hijack("exit", [UP, UP])
                if k == 12 and y in (12, 31):
                    hijack(
                        f"grass-{y}-{parcel}", [rng.choice((LEFT, RIGHT)), DOWN, START]
                    )
                if k == 1 and x == 25:
                    hijack(f"city-{parcel}", [LEFT, START])
                if k == 42 and parcel:
                    hijack("shop", [UP, START])
                if k == 0 and parcel and x == 16:
                    hijack("return", [UP, LEFT, START])
            if (
                k == 0
                and party
                and not parcel
                and x == 12
                and y == 12
                and seed % 3 == 1
            ):
                hijack("wrong-door", [UP, UP])
            human = bool(bursts)
            key = bursts.pop(0) if bursts else target
            position = k, x, y
            stalled = stalled + 1 if last == position else 0
            last = position
            if not human:
                rows.append(o.tobytes() + bytes([target]))
                if rng.random() < 0.15:
                    key = previous
                    stats["sticky"] += 1
                elif (
                    target >= 4
                    and not battle
                    and (rng.random() < 0.055 or stalled >= 5)
                ):
                    key = rng.choice((UP, DOWN, LEFT, RIGHT, B))
                previous = key
            else:
                stats["human"] += 1
            released = human
            if key:
                g.button(BUTTONS[key], delay=8)
            g.tick(24, False, False)
        stats["steps"] = len(rows)
        out = ROOT / "examples"
        out.mkdir(exist_ok=True, parents=True)
        (out / f"{seed}.bin").write_bytes(b"".join(rows))
        return seed, dict(stats)
    finally:
        g.stop(save=False)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--start", type=int, default=0)
    p.add_argument("--episodes", type=int, default=96)
    p.add_argument("--jobs", type=int, default=6)
    a = p.parse_args()
    total = Counter()
    with ProcessPoolExecutor(a.jobs) as pool:
        for seed, stats in pool.map(episode, range(a.start, a.start + a.episodes)):
            total.update(stats)
            print(seed, stats, flush=True)
    print("totals", total)


if __name__ == "__main__":
    main()
