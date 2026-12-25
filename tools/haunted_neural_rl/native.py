"""Cold boot the actual linked ROM and verify releases and every committed step."""

import argparse
import time
from collections import Counter
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from gbxcule.rl import haunted_sm83 as hw
from gbxcule.rl.haunted_spec import ACTION_MASKS, sample_action
from gbxcule.rl.haunted_verify import word
from tools.haunted_coldboot.verify import Progress
from tools.haunted_wave1.native import inputs as scheduled_inputs
from tools.haunted_wave1.verify import blood_events
from tools.haunted_wave2.native import digest, patches, pyboy

from . import ROM, ROOT, log
from .link import compile_cart
from .model import expert_id, forward, slot

CAPTURE_STRIDE = 6
LEAGUE = {245: "lorelei", 246: "bruno", 247: "agatha", 113: "lance", 120: "champion"}


def inputs(profile, backend, frames):
    base, _, late = profile.partition("+")
    keys = bytearray(scheduled_inputs(base, backend, frames))
    if late:
        start = int(late)
        assert 0 <= start <= frames - 240 and not any(keys[start : start + 240])
        keys[start : start + 240] = bytes([8]) * 120 + bytes([9]) * 120
    return bytes(keys)


def blood(cart, keys, path, fill="ff"):
    path.write_bytes(keys)
    cmd = [
        "target/neural_cpu",
        "verify-trace",
        "--backend",
        "cpu",
        "--timing",
        "sm83",
        "--rom",
        str(cart.path),
        "--sram-fill",
        fill,
        "--steps",
        str(len(keys)),
        "--frames-per-step",
        "1",
        "--inputs",
        str(path),
        "--cart-region",
        "8000:818a",
        "--mem-region",
        "c000:c001",
        "--wram-region",
        "d057:d774",
    ]
    yield from blood_events(cmd, len(keys), True)


class Check:
    def __init__(self, cart):
        self.cart = cart
        self.state = np.zeros(128, "i1")
        self.seed = cart.seed
        self.count = self.prev = 0
        self.release = False
        self.seen = Counter()

    def event(self, key, button, d):
        assert d[:2] == b"H1"
        if key:
            assert d[2] == hw.HUMAN and button == key & ~hw.SELECT_MASK
            assert d[12] == 0 and d[13]
            self.release = True
            self.seen[key] += 1
        n = word(d, hw.DECISIONS)
        if self.count % 65536 != n:
            assert not key and n == (self.count + 1) % 65536
            self.count += 1
            assert tuple(d[-4:-2]) == (self.prev, int(self.release))
            y, e, self.state = forward(
                self.cart.tensors, self.cart.memory, d[256:], self.state
            )
            self.prev, self.seed = sample_action(y, self.seed, self.cart.sampling)
            assert (d[3], d[4]) == (self.prev, slot(e))
            assert d[160:176] == y.tobytes() and word(d, hw.RNG) == self.seed
            assert button == ACTION_MASKS[self.prev] and d[12] == 23
            self.release = False
        assert d[32:160] == self.state.tobytes()


def run(cart, name, profile, backend, frames, verify=True, fill="ff", capture=False):
    base = ROOT / f"{name}_{profile}"
    keys = inputs(profile, backend, frames)
    stats = {}
    if capture:
        assert verify and backend == "pyboy"
        with base.with_suffix(".gray").open("wb") as out:
            return evaluate(
                cart,
                base,
                profile,
                backend,
                keys,
                verify,
                fill,
                stats,
                (out, CAPTURE_STRIDE),
            )
    return evaluate(cart, base, profile, backend, keys, verify, fill, stats)


def evaluate(cart, base, profile, backend, keys, verify, fill, stats, capture=None):
    stream = (
        blood(cart, keys, base.with_suffix(".inputs"), fill)
        if backend == "blood"
        else pyboy(
            cart,
            keys,
            stats,
            verify,
            fill=fill,
            costs=base.with_suffix(".costs.npy"),
            capture=capture,
        )
    )
    check = Check(cart)
    early = Progress()
    events = early.milestones
    prev = 0
    old = None
    rows = []
    inventory = []
    party = []
    field_moves = []
    attempts = blackouts = 0
    start = time.monotonic()
    for frame, key, button, d, w in stream:
        assert d is not None and w is not None
        if verify:
            check.event(key, button, d)
        n = word(d, hw.DECISIONS)
        if prev == n:
            continue
        assert n == (prev + 1) % 65536
        prev = n
        if "delivered" not in events:
            early.update(frame, w[: 0xD74F - 0xD057])
        m, x, y, level, badges, face = (
            w[j - 0xD057] for j in (0xD35E, 0xD362, 0xD361, 0xD18C, 0xD356, 0xD109)
        )
        hp = int.from_bytes(w[0x115:0x117], "big")
        maximum = int.from_bytes(w[0x136:0x138], "big")
        pp = w[0x131:0x135]
        moves = w[0x11C:0x120]
        # Host-only proof of item acquisition. Preserve the actual occupied slots,
        # independent of the milestone labels and any stale data beyond the bag.
        bag = w[0xD31D - 0xD057 : 0xD346 - 0xD057]
        items = bytes(bag[1 : 1 + 2 * min(20, bag[0]) : 2])
        inventory.append(items.ljust(20, b"\0"))
        # Host telemetry only. The first byte tracks walking, biking and
        # surfing. Bit 0 of the second enables Strength on the current map.
        movement, flags = w[0xD700 - 0xD057], w[0xD728 - 0xD057]
        field_moves.append((movement, flags))
        count = min(w[0x10C], 6)
        second = w[0x10E] if count >= 2 else 0
        partner_moves = w[0x148:0x14C] if second else bytes(4)
        party.append(
            [
                count,
                w[0x10D] if count else 0,
                second,
                *partner_moves,
                w[0xD5A2 - 0xD057],
            ]
        )
        if "delivered" in events:
            for i, k in enumerate(
                (
                    "brock",
                    "misty",
                    "surge",
                    "erika",
                    "koga",
                    "sabrina",
                    "blaine",
                    "giovanni",
                )
            ):
                if badges & (1 << i):
                    events.setdefault(k, frame)
            for item, k in (
                (63, "ticket"),
                (196, "hm01"),
                (74, "lift_key"),
                (72, "silph_scope"),
                (73, "flute"),
                (64, "teeth"),
                (198, "hm03"),
                (199, "hm04"),
            ):
                if item in items:
                    events.setdefault(k, frame)
            if "hm04" in events:
                for area, label in (
                    (7, "left_warden"),
                    (10, "saffron"),
                    (181, "silph"),
                    (212, "silph_7f"),
                    (235, "silph_11f"),
                    (178, "saffron_gym"),
                    (197, "diglett_cave"),
                    (0, "pallet_return"),
                    (32, "route21"),
                    (8, "cinnabar"),
                    (165, "mansion"),
                    (166, "cinnabar_gym"),
                    (45, "viridian_gym"),
                    (33, "route22"),
                    (34, "route23"),
                    (108, "victory_road"),
                    (194, "victory_2f"),
                    (198, "victory_3f"),
                    (9, "indigo"),
                ):
                    if m == area:
                        events.setdefault(label, frame)
                for item, label in (
                    (60, "fresh_water"),
                    (48, "card_key"),
                    (43, "secret_key"),
                ):
                    if item in items:
                        events.setdefault(label, frame)
                if w[0] == 2 and m == 212:
                    events.setdefault("silph_rival", frame)
                if second == 19:
                    events.setdefault("lapras", frame)
                    if 57 in partner_moves:
                        events.setdefault("surf", frame)
                    if 70 in partner_moves:
                        events.setdefault("strength", frame)
                if m == 235 and (x, y) == (7, 12):
                    if w[0] == 2:
                        events.setdefault("silph_giovanni", frame)
                    elif "silph_giovanni" in events and not w[0] and hp:
                        events.setdefault("silph_victory", frame)
                if m == 32 and movement == 2:
                    events.setdefault("surf_crossing", frame)
                if m == 33 and badges == 255:
                    if w[0] == 2:
                        events.setdefault("route22_rival", frame)
                    elif "route22_rival" in events and not w[0] and hp:
                        events.setdefault("route22_victory", frame)
                if m == 108 and flags & 1:
                    events.setdefault("strength_active", frame)
                if "victory_3f" in events and m == 34:
                    events.setdefault("route23_north", frame)
                if (
                    m in (194, 198)
                    and rows
                    and rows[-1][1] == m
                    and flags & 1
                    and not (field_moves[-2][1] & 1)
                ):
                    events.setdefault(
                        "strength_2f" if m == 194 else "strength_3f", frame
                    )
                if m == 174:
                    events.setdefault("lobby", frame)
                    if 126 in moves:
                        events.setdefault("fire_blast", frame)
                if m in LEAGUE and rows:
                    label = LEAGUE[m]
                    if w[0] == 2 and rows[-1][4] != 2:
                        if m == 245:
                            attempts += 1
                        events[label + "_battle"] = frame
                    if rows[-1][1] == m and rows[-1][4] == 2 and w[0] == 0:
                        events[label + "_victory"] = frame
                if "lobby" in events and w[0] == 255 and rows[-1][4] != 255:
                    blackouts += 1
                if m == 118 and badges == 255:
                    events.setdefault("hall_room", frame)
                if m == 118 and badges == 255 and party[-1][-1] == 1:
                    events.setdefault("hall_of_fame", frame)
            if 91 in moves:
                events.setdefault("dig", frame)
            if "flute" in events and m == 23 and (x, y) == (10, 61) and w[0] == 1:
                events.setdefault("snorlax", frame)
            if 15 in moves:
                events.setdefault("cut", frame)
            if "cut" in events:
                for area, k in (
                    (96, "deck2"),
                    (95, "deck1"),
                    (94, "dock"),
                    (5, "vermilion"),
                    (92, "gym"),
                ):
                    if area == m:
                        events.setdefault(k, frame)
                if m == 5 and (x, y) == (15, 18):
                    events.setdefault("tree_crossing", frame)
                if m == 92 and y <= 4:
                    events.setdefault("beyond_barrier", frame)
                if m == 92 and y <= 3 and w[0] == 2:
                    events.setdefault("leader_battle", frame)
                if "surge" in events:
                    for area, k in (
                        (5, "left_gym"),
                        (17, "route6"),
                        (119, "underground"),
                        (3, "cerulean_return"),
                        (20, "route9"),
                        (21, "route10"),
                        (81, "route10_center"),
                        (82, "rock_tunnel"),
                        (232, "rock_b1f"),
                        (4, "lavender"),
                        (141, "lavender_center"),
                        (19, "route8"),
                        (80, "east_entrance"),
                        (121, "west_path"),
                        (77, "west_exit"),
                        (18, "route7"),
                        (6, "celadon"),
                        (134, "celadon_gym"),
                        (133, "celadon_center"),
                        (135, "game_corner"),
                        (199, "hideout"),
                        (142, "tower"),
                        (145, "tower_4f"),
                        (146, "tower_5f"),
                        (147, "tower_6f"),
                        (148, "tower_7f"),
                        (149, "fuji_house"),
                        (23, "route12"),
                        (24, "route13"),
                        (25, "route14"),
                        (26, "route15"),
                        (154, "fuchsia_center"),
                        (7, "fuchsia"),
                        (157, "fuchsia_gym"),
                        (156, "safari_gate"),
                        (220, "safari_zone"),
                        (222, "secret_house"),
                        (155, "warden"),
                    ):
                        if area == m:
                            events.setdefault(k, frame)
                    if m == 5 and (x, y) == (15, 18):
                        events.setdefault("second_crossing", frame)
            if (
                old
                and old[0] == m
                and m in (58, 64, 89, 81, 141, 133, 146, 154, 174)
                and not w[0]
                and hp == maximum == old[2]
                and hp > old[1]
                and sum(pp) > sum(old[3])
            ):
                events.setdefault(f"hp_pp{m}", frame)
        old = m, hp, maximum, pp
        prior = rows[-1][158] + (rows[-1][159] << 8) if rows else 0
        rows.append(
            [
                frame,
                m,
                x,
                y,
                w[0],
                level,
                d[3],
                expert_id(cart.memory, d[4], prior),
                *d[256:],
                badges,
                hp,
                maximum,
                *pp,
                *moves,
                face,
                *d[32:34],
                word(d, hw.TICKS),
            ]
        )
        if len(rows) % 10000 == 0:
            print(base.name, frame, m, x, y, level, badges, flush=True)
    if verify:
        assert check.count == len(rows) > 0
        if 9 in keys:
            assert {4, 20} <= set(check.seen)
    a = np.array(rows, "i4")
    np.save(base.with_suffix(".npy"), a)
    np.save(base.with_suffix(".field.npy"), np.asarray(field_moves, dtype="u1"))
    np.save(base.with_suffix(".party.npy"), np.asarray(party, dtype="u1"))
    np.save(
        base.with_suffix(".bag.npy"),
        np.frombuffer(b"".join(inventory), "u1").reshape(len(a), 20),
    )
    duration = time.monotonic() - start
    log(
        base.name,
        "Matched cold boot with fixed physical sabotage and no emulator state",
        backend=backend,
        frames=len(keys),
        fill=fill,
        attempts=attempts,
        blackouts=blackouts,
        capture_stride=capture[1] if capture else 0,
        verified=check.count,
        decisions=len(rows),
        sps=len(rows) / duration,
        profile=profile,
        rom=digest(cart.build.rom),
        marks=events,
        inputs=digest(keys),
        polls=dict(check.seen),
        releases=int(a[:, 143].sum()),
        div_peak=int(a[:, -1].max() * 64),
        stats=stats,
        last=a[-1, :8].tolist(),
        banks=cart.build.banks_used,
        experts=np.bincount(a[:, 7]).tolist(),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("name")
    p.add_argument("--profiles", nargs="+")
    p.add_argument("--backend", choices=("blood", "pyboy"), default="blood")
    p.add_argument("--frames", type=int, default=1800000)
    p.add_argument("--jobs", type=int, default=3)
    p.add_argument("--fast", action="store_true")
    p.add_argument("--fill", choices=("ff", "00"), default="ff")
    p.add_argument("--capture", action="store_true")
    args = p.parse_args()
    if not __debug__:
        p.error("Verification requires assertions")
    ROOT.mkdir(parents=True, exist_ok=True)
    cart = compile_cart(ROOT / f"{args.name}.gb" if args.profiles else ROM)
    if not args.profiles:
        patches(cart)
        print(cart.path, digest(cart.build.rom), cart.build.banks_used)
    else:
        with ProcessPoolExecutor(args.jobs) as pool:
            jobs = [
                pool.submit(
                    run,
                    cart,
                    args.name,
                    k,
                    args.backend,
                    args.frames,
                    not args.fast,
                    args.fill,
                    args.capture,
                )
                for k in args.profiles
            ]
            for task in jobs:
                task.result()
