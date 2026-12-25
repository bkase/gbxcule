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
from tools.haunted_wave1.native import inputs
from tools.haunted_wave1.verify import blood_events
from tools.haunted_wave2.native import digest, patches, pyboy

from . import ROM, ROOT, log
from .link import compile_cart
from .model import forward


def blood(cart, keys, path):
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
        "ff",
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
            assert (d[3], d[4]) == (self.prev, e)
            assert d[160:176] == y.tobytes() and word(d, hw.RNG) == self.seed
            assert button == ACTION_MASKS[self.prev] and d[12] == 23
            self.release = False
        assert d[32:160] == self.state.tobytes()


def run(cart, name, profile, backend, frames, verify=True):
    base = ROOT / f"{name}_{profile}"
    keys = inputs(profile, backend, frames)
    stats = {}
    stream = (
        blood(cart, keys, base.with_suffix(".inputs"))
        if backend == "blood"
        else pyboy(cart, keys, stats, verify)
    )
    check = Check(cart)
    early = Progress()
    events = early.milestones
    prev = 0
    old = None
    rows = []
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
        if "delivered" in events:
            for i, k in enumerate(("brock", "misty", "surge", "erika")):
                if badges & (1 << i):
                    events.setdefault(k, frame)
            bag = w[0xD31D - 0xD057 : 0xD346 - 0xD057]
            for item, k in ((63, "ticket"), (196, "hm01")):
                if item in bag[1 : 1 + 2 * min(20, bag[0]) : 2]:
                    events.setdefault(k, frame)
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
                        (82, "rock_tunnel"),
                        (4, "lavender"),
                        (6, "celadon"),
                    ):
                        if area == m:
                            events.setdefault(k, frame)
                    if m == 5 and (x, y) == (15, 18):
                        events.setdefault("second_crossing", frame)
            if (
                old
                and old[0] == m
                and m in (58, 64, 89)
                and not w[0]
                and hp == maximum == old[2]
                and hp > old[1]
                and sum(pp) > sum(old[3])
            ):
                events.setdefault(f"hp_pp{m}", frame)
        old = m, hp, maximum, pp
        rows.append(
            [
                frame,
                m,
                x,
                y,
                w[0],
                level,
                d[3],
                d[4],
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
            print(profile, frame, m, x, y, events, flush=True)
    if verify:
        assert check.count == len(rows) > 0
        if 9 in keys:
            assert {4, 20} <= set(check.seen)
    a = np.array(rows, "i4")
    np.save(base.with_suffix(".npy"), a)
    duration = time.monotonic() - start
    log(
        base.name,
        "Matched cold boot with fixed physical sabotage and no emulator state",
        backend=backend,
        frames=frames,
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
                    run, cart, args.name, k, args.backend, args.frames, not args.fast
                )
                for k in args.profiles
            ]
            for task in jobs:
                task.result()
