"""Checkpointed, deterministic 32768-lane timing search from button movies.

Run one stage per locked GPU burst. All persistent parents are input streams.
"""

import argparse
import sys
from collections import Counter
from pathlib import Path
from random import Random

import numpy as np

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from tools.alphaglitch.engine import Engine
from tools.alphaglitch.search import (
    BEDROOM,
    HALL,
    OUT,
    SELECT,
    START,
    A,
    B,
    D,
    L,
    R,
    U,
    Work,
    batch,
    hold,
    load,
    mash,
    opening,
    runs,
    save,
)

BASE = OUT / "routes/phase2_best.json"
LAB = OUT / "search/phase3"
SEED = 3703
LANES = 32768
FLOOR = 0x25


def record(first, second=b"", **extra):
    return dict(
        first=first.hex(), second=second.hex(), total=len(first) + len(second), **extra
    )


def decode(row):
    return bytes.fromhex(row["first"]), bytes.fromhex(row["second"])


def read(stage):
    return load(LAB / f"{stage}.json")["rows"]


class Beam:
    def __init__(self, gpu, stage):
        self.gpu, self.stage = gpu, stage
        self.r = Random(f"{SEED}:{stage}")
        self.work = Work()
        self.n = gpu.count

    def ancestors(self, rows):
        """Use separate warps for distinct ancestors to avoid path divergence."""
        ids = np.arange(len(rows)) * 32
        assert ids[-1] < self.n
        self.gpu.reset_cold(ids)
        for boot, seqs in enumerate(zip(*(decode(row) for row in rows), strict=True)):
            if not any(seqs):
                continue
            assert all(seqs)
            if boot:
                self.gpu.power_cycle(ids)
            padded = [b""] * (int(ids[-1]) + 1)
            for j, seq in zip(ids, seqs, strict=True):
                padded[j] = seq
            self.gpu.play(*batch(padded))
            self.work.setup_frames += sum(map(len, seqs))
            self.work.setup_lanes += len(seqs)
            assert not self.gpu.telemetry()["trapped"][ids].any()
        self.gpu.snapshot_to_pool(ids, np.arange(len(rows)))

    def setup(self, rows):
        self.ancestors(rows)
        src = np.arange(self.n) * len(rows) // self.n
        self.gpu.fork(src)
        return src

    def play(self, sequences):
        return self.work.play(self.gpu, sequences)

    def advance(self, seqs):
        """Continue a batch without counting its branches twice."""
        data, lengths = batch(seqs)
        self.gpu.play(data, lengths)
        self.work.frames += int(lengths.sum())
        t = self.gpu.telemetry()[: len(seqs)]
        assert not t["trapped"].any()
        return t

    def first_hit(self, seqs, start, address, values, *, continuation=False):
        """Resolve single-frame endpoints without a full telemetry read per tick."""
        data, lengths = batch(seqs)
        assert np.all(lengths == len(data))
        self.gpu.step_frames(data[:start])
        if not continuation:
            self.work.trajectories += self.n
        self.work.frames += self.n * len(data)
        times = np.zeros(self.n, np.int32)
        for f in range(start, len(data) + 1):
            if f > start:
                self.gpu.step_frames(data[f - 1])
            observed = self.gpu.peek_wram([address])[:, 0]
            times[(times == 0) & np.isin(observed, values)] = f
        assert not self.gpu.telemetry()["trapped"].any()
        return times

    def finish(self, rows, **stats):
        rows = sorted(rows, key=lambda r: r["total"])
        if not rows:
            raise ValueError(f"No survivors in {self.stage}")
        data = dict(work=self.work.report(), rows=rows, stats=stats)
        save(LAB / f"{self.stage}.json", data)
        print(self.stage, len(rows), data["work"], stats, flush=True)
        for row in rows[:12]:
            print({k: v for k, v in row.items() if k not in ("first", "second")})


def rhythm(k):
    return (
        bytes([A, B]),
        bytes([B, A]),
        bytes([B, A | B]),
        bytes([A, A | B]),
        bytes([A, B, A | B, B]),
        bytes([B, A | B, B, A]),
        bytes([A, 0]),
        bytes([B, B, A, A]),
    )[k % 8]


def repeat(pattern, n):
    return (pattern * (n // len(pattern) + 1))[:n]


def title(q):
    """Sweep erase confirmation, both intros, options and NEW GAME edges."""
    r = q.r
    first, _ = opening(load(BASE))
    seqs = []
    for i in range(q.n):
        before = r.randrange(0, 430)
        end = r.randrange(688, 697)
        confirm = r.randrange(1, 9)
        seq = hold((0, A, B, START, 70)[i % 5], before) + hold(70, end - before)
        seq += hold(D, confirm) + hold(A, 40)
        # Change both the animation interrupt and the new-game input phase.
        h = r.choice([0, 1, 2, 8])
        pre = r.randrange(0, 330)
        seq += hold(h, pre)
        pulse = r.choice([b"\1\0", b"\10\0", b"\2\1", b"\1\1\0"])
        if i % 3 == 0:
            seq += repeat(pulse, 621 - pre + r.randrange(-4, 5))
            seq += hold(D, r.randrange(5, 11)) + hold(A, r.randrange(25, 33))
            seq += hold(r.choice([L, R]), r.randrange(4, 12)) + hold(
                B, r.randrange(17, 26)
            )
        else:
            seq += repeat(pulse, 606 - pre + r.randrange(-8, 6))
        seq += bytes(r.randrange(0, 28)) + repeat(
            r.choice([b"\1\0", b"\1\1\0", b"\1\1\0\0"]), 300
        )
        seqs.append(seq[:1540])
    seqs[0] = first[:1540]
    times = q.first_hit(seqs, 1360, 0xD35E, [BEDROOM])
    fields = q.gpu.peek_wram([0xD355, 0xD359, 0xD35A])
    ok = np.flatnonzero(times)
    keep = {}
    for i in ok[np.argsort(times[ok], kind="stable")]:
        opt, hi, lo = map(int, fields[i])
        kind = "high" if hi == HALL else "low" if lo == HALL else "control"
        key = (opt, kind)
        if key in keep or opt not in (1, 3):
            continue
        if not np.all(q.gpu.read_cart(int(i))[0x2598:0x3524] == 255):
            continue
        assert times[i] > 1360
        keep[key] = record(seqs[i][: times[i]], speed=opt, tid=[hi, lo], kind=kind)
    q.finish(
        keep.values(),
        initialized=len(ok),
        high=int(sum(fields[ok, 1] == HALL)),
        low=int(sum(fields[ok, 2] == HALL)),
    )


def names(q):
    """Search button cadence and menu timing, including typing one letter."""
    seeds = [s for s in read("title") if s["kind"] != "control"]
    src = q.setup(seeds)
    r = q.r
    seqs = []
    tags = []

    def pick(custom):
        if custom:
            return (
                bytes(2)
                + hold(A, 9)
                + bytes(37)
                + hold(A, r.randrange(3, 7))
                + hold(START, 8)
            )
        return hold(r.choice([D, D, D, U]), r.randrange(3, 8)) + hold(A, 4)

    for i in range(q.n):
        custom1, custom2 = (i // 8) % 4 == 1, (i // 32) % 4 == 1
        k = r.choice([0, 1, 2, 3, 4, 5, 6, 7])
        p = r.randrange(776, 783)
        a = repeat(rhythm(k), p) + pick(custom1)
        # A preselected A may be held over from Oak. Release before typing.
        j = r.choice([0, 1, 2, 4, 5])
        b = repeat(rhythm(j), 1146 + 72 * custom1 + r.randrange(-3, 6) - len(a)) + pick(
            custom2
        )
        t = r.randrange(8)
        seqs.append(a + b + repeat(rhythm(t), 1940 - len(a + b)))
        tags.append([k, j, t])
    times = q.first_hit(seqs, 1740, 0xD3B2, [FLOOR])
    names = q.gpu.peek_wram([0xD158, 0xD159, 0xD34A, 0xD34B])
    ok = np.flatnonzero(times)
    keep = {}
    labels = {0x91: "RED", 0x81: "BLUE", 0x80: "A", 0x86: "GARY"}
    for i in ok[np.argsort(times[ok], kind="stable")]:
        p = seeds[src[i]]
        a, b, c, d = map(int, names[i])
        key = src[i], a, b, c, d
        if key in keep:
            continue
        assert times[i] > 1740
        player = "ASH" if a == 0x80 and b != 0x50 else labels.get(a, "other")
        rival = labels.get(c, "other")
        keep[key] = {
            **p,
            **record(decode(p)[0] + seqs[i][: times[i]]),
            "player": player,
            "rival": rival,
            "cadence": tags[i],
            "oak": int(times[i]),
        }
    q.finish(
        keep.values(), successes=len(ok), cadences=[list(rhythm(k)) for k in range(8)]
    )


def save_cut(q):
    """Measure SAVE acknowledgement, then test every tick of each finalist's write."""
    r = q.r
    seeds = read("names")
    src = q.setup(seeds)
    seqs = []
    for _ in range(q.n):
        steps = r.choice([0, 0, 0, 1, 2, 3])
        walk = hold(R, steps * 16 + r.randrange(1, 10)) if steps else b""
        start = r.randrange(20, 30) if steps else r.randrange(28, 35)
        period = r.choice([4, 4, 4, 5, 5, 6])
        press = r.randrange(1, period)
        nav = (hold(D, press) + bytes(period - press)) * 2 + hold(D, r.randrange(2, 6))
        text = repeat(rhythm(r.choice([0, 0, 0, 1, 3, 4])), r.randrange(58, 71))
        seq = walk + hold(START, start) + nav + text + mash(18) + hold(A, 110)
        seqs.append(seq[:208])
    times = q.first_hit(seqs, 110, 0xD088, [2])
    t = q.gpu.telemetry()
    ok = np.flatnonzero((times != 0) & (t["text_box_id"] == 20))
    keep = {}
    for i in ok[np.argsort(times[ok], kind="stable")]:
        x, y = int(t["x"][i]), int(t["y"][i])
        p = seeds[src[i]]
        key = src[i], x, y
        if key in keep:
            continue
        assert times[i] > 110
        prefix = decode(p)[0] + seqs[i][: times[i] - 1]
        keep[key] = {**p, **record(prefix), "x": x, "y": y, "bedroom": p["total"]}
    parents = list(keep.values())
    ids = np.arange(len(parents))
    q.ancestors(parents)
    # Holding A cannot skip past an earlier valid reset. Enumerate all ticks
    # through the party overwrite for these exact prefixes, including the
    # first main-data store. Reject uninitialized or partially loaded maps.
    count = 16
    sources = np.repeat(ids, count)
    lanes = np.arange(len(sources))
    q.gpu.restore_from_pool(sources, lanes)
    offsets = np.tile(np.arange(1, count + 1), len(parents))
    q.gpu.play(A, offsets)
    q.work.frames += int(offsets.sum())
    q.gpu.power_cycle(lanes)
    t = q.play([mash(855)] * len(lanes))
    valid = (
        (t["party_count"] == 255) & (t["cur_map"] == BEDROOM) & (t["save_status"] == 2)
    )
    tid = q.gpu.peek_wram([0xD359, 0xD35A])
    rows = {}
    for i in np.flatnonzero(valid):
        p = parents[sources[i]]
        if list(tid[i]) != p["tid"] or (t["x"][i], t["y"][i]) != (p["x"], p["y"]):
            continue
        first = decode(p)[0] + hold(A, int(offsets[i]))
        key = p["kind"], p["speed"], p["player"], p["rival"], p["x"]
        if key not in rows or len(first) < rows[key]["total"]:
            rows[key] = {**p, **record(first), "offset": int(offsets[i])}
    q.finish(
        rows.values(),
        prompts=len(ok),
        prefixes=len(parents),
        cuts=len(sources),
        successful_cuts=int(valid.sum()),
    )


def reboot(q):
    """Sweep the second intro, title, two Continue polls and upstairs path."""
    seeds = [
        p
        for p in read("save_cut")
        if p["player"] == "RED" and p["rival"] == "BLUE" and p["speed"] == 3
    ]
    r = q.r
    ids = np.arange(len(seeds))
    q.work.play(q.gpu, [decode(p)[0] for p in seeds], setup=True)
    q.gpu.power_cycle(ids)
    q.gpu.snapshot_to_pool(ids, ids)
    src = np.arange(q.n) * len(seeds) // q.n
    q.gpu.fork(src)
    seqs = []
    for i in range(q.n):
        seed = seeds[src[i]]
        start = r.randrange(0, 416)
        a = r.choice([A, B, START, 0])
        phase = r.randrange(616, 650)
        seq = hold(a, start) + repeat(
            r.choice([b"\x01\0", b"\10\0", b"\2\1"]), phase - start
        )
        t = r.randrange(726, 750)
        seq += repeat(r.choice([b"\1\0", b"\1\1\0", b"\1\1\0\0"]), t - phase)
        seq += repeat(
            r.choice([b"\1\0", b"\1\1\0", b"\1\1\0\0"]), r.randrange(799, 830) - t
        )
        right = r.randint(0, 7 - seed["x"])
        if right:
            seq += hold(R, max(1, 826 - len(seq) + 16 * right + r.randint(-8, 5)))
        seq += hold(U, max(1, 826 - len(seq) + 16 * right + 80 + r.randint(-12, 9)))
        seqs.append((seq + hold(R, 130))[:1010])
    times = q.first_hit(seqs, 912, 0xD35E, [FLOOR])
    ok = np.flatnonzero(times)
    keep = {}
    for i in ok[np.argsort(times[ok], kind="stable")]:
        k = src[i]
        if k in keep:
            continue
        assert times[i] > 912
        p = seeds[k]
        keep[k] = {
            **p,
            **record(decode(p)[0], seqs[i][: times[i]]),
            "reboot": int(times[i]),
        }
    q.finish(keep.values(), arrivals=len(ok))


# Phase 2 representatives. Slots are one-based in both menus.
FAMILIES = [
    (5, 10, 10, 11),
    (9, 10, 10, 11),
    (6, 10, 10, 11),
    (9, 10, 11, 10),
    (4, 10, 11, 10),
    (2, 10, 10, 11),
]


def pulses(button, count, period, press):
    return (hold(button, press) + bytes(period - press)) * count


def party_inputs(r, slots, x, period, press):
    """Aim for the last step before opening START. Try fresh edges at each poll."""
    down = r.randint(154, 173)
    turn = 174 + 17 * (7 - x)
    walk = hold(D, down) + hold(L, max(0, turn - r.randint(2, 15) - down))
    menu = walk + hold(START, turn + r.randint(3, 20) - len(walk))
    menu += hold(A, turn + 47 + r.choice([-2, -1, 0, 0, 0, 1, 2]) - len(menu))
    a, b, c, d = slots

    def scroll(n):
        if not n:
            return b""
        button = D if n > 0 else U
        return pulses(button, abs(n) - 1, period, press) + hold(
            button, r.choice([3, 4, 4, 4, 5])
        )

    def swap(n):
        step = r.choice([2, 3, 3, 3, 4])
        return (
            hold(A, step)
            + hold(D, step)
            + hold(A, r.choice([13, 14, 15, 15, 15, 16]))
            + scroll(n)
            + hold(A, 4)
        )

    first = menu + scroll(a - 1) + swap(b - a)
    second = bytes(r.choice([34, 36, 37, 37, 37, 38, 40])) + scroll(c - b) + swap(d - c)
    return first, second


def menu_party(q):
    """Measure both switch results, then stop at the first poll back in START."""
    seeds = read("reboot")
    src = q.setup(seeds)
    r = q.r
    tags = []
    halves = []
    for i in range(q.n):
        slots = FAMILIES[i % len(FAMILIES)]
        period = r.choice([2, 3, 4, 5, 5, 5, 5, 5, 6])
        press = r.randrange(1, period)
        x = r.choice([3, 4, 4, 5, 6, 7])
        halves.append(party_inputs(r, slots, x, period, press))
        tags.append((slots, period, press))
    first, second = zip(*halves, strict=True)
    t = q.play(first)
    expanded = (t["bag_count"] == 255) & (t["menu_swap"] == 0) & (t["menu_cursor"] == 9)
    # Track the same lanes to the second swap and through the return animation.
    t = q.advance(second)
    from tools.alphaglitch.discover_hof import observations

    e = observations(q.gpu, q.n)
    ok = (
        expanded
        & (t["bag_count"] == 255)
        & (t["menu_swap"] == 0)
        & (e["lead"] == 255)
        & (e["owned"] == 0)
        & (t["y"] == 7)
        & (t["cur_map"] == FLOOR)
    )
    tail = bytes(32) + hold(B, 54)
    times = q.first_hit([tail] * q.n, 55, 0xCC29, [0xCB], continuation=True)
    keep = {}
    rhythms = Counter()
    for i in np.flatnonzero(ok & (times > 55)):
        p = seeds[src[i]]
        a, b = decode(p)
        slots, period, press = tags[i]
        x = int(t["x"][i])
        seq = first[i] + second[i] + tail[: times[i]]
        key = (src[i], x, slots)
        rhythms[period] += 1
        if key not in keep or len(seq) < keep[key]["party_ticks"]:
            keep[key] = {
                **p,
                **record(a, b + seq),
                "door_x": x,
                "family": slots,
                "scroll": [press, period - press],
                "party_ticks": len(seq),
            }
    q.finish(
        keep.values(),
        successes=sum(rhythms.values()),
        periods=dict(rhythms),
        families=len({k[2] for k in keep}),
    )


def bag_inputs(r, mode):
    """Probe wrap, both selection orders and redraw-dependent repeat timing."""
    period = r.choice([3, 4, 4, 5, 5, 6])
    step = r.choice([2, 3, 3, 4])
    seq = hold(D, step) + hold(A, r.randint(14, 20))
    if mode == "wrap":
        seq += hold(U, r.randint(26, 120))
    seq += pulses(D, r.choice([0, 1, 2, 2, 2, 3]), period, r.randint(1, period - 1))
    first = r.randint(309, 348) if mode != "reverse" else r.randint(382, 430)
    seq += hold(D, first - len(seq))
    mark = r.randint(6, 29)
    seq += hold(SELECT, mark)
    # Vary the gap immediately after the slow first redraw, as well as
    # uninterrupted DOWN and repeated edges. The repeat delay is nonlinear.
    stop = r.randint(100, 146)
    button = U if mode == "reverse" else D
    mid = b""
    if r.randrange(2):
        gap = r.randint(39, 75)
        mid = hold(button, gap) + pulses(
            button, r.randint(1, 10), period, r.randint(1, period - 1)
        )
    seq += mid[: stop - mark] + hold(button, max(0, stop - mark - len(mid)))
    return seq + hold(SELECT, r.randint(5, 26))


def menu_bag(q):
    seeds = [p for p in read("menu_party") if p["kind"] == "high"]
    src = q.setup(seeds)
    modes = [
        "wrap" if i % 16 == 0 else "reverse" if i % 16 == 1 else "down"
        for i in range(q.n)
    ]
    seqs = [bag_inputs(q.r, m) for m in modes]
    q.play(seqs)
    tail = hold(B, 68)
    times = q.first_hit([tail] * q.n, 1, 0xCC29, [0xCB], continuation=True)
    t = q.gpu.telemetry()
    last = q.gpu.peek_wram([0xD365])[:, 0]
    ok = np.flatnonzero(
        (times > 1) & (last == HALL) & (t["menu_swap"] == 0) & (t["cur_map"] == FLOOR)
    )
    keep = {}
    for i in ok:
        p = seeds[src[i]]
        a, b = decode(p)
        seq = seqs[i] + tail[: times[i]]
        key = (p["x"], p["door_x"], tuple(p["family"]), modes[i])
        if key not in keep or len(b + seq) < len(keep[key]["second"]) // 2:
            keep[key] = {
                **p,
                **record(a, b + seq),
                "bag_ticks": len(seq),
                "direction": modes[i],
            }
    q.finish(
        keep.values(),
        successes=len(ok),
        trials=dict(Counter(modes)),
        valid_by_mode=dict(Counter(modes[i] for i in ok)),
    )


def finish_credits(q, lanes, credit_offsets, elapsed):
    """Continue the finalists through all entries and both END tile rows."""
    from tools.alphaglitch.verify_routes import END_BOTTOM, END_TOP

    ids = np.arange(len(lanes))
    q.gpu.snapshot_to_pool(lanes, ids)
    q.gpu.restore_from_pool(ids, ids)
    # Windows are relative to the *observed* first entry. CPU adjudication
    # separately detects each transition and THE END without using this table.
    windows = [
        0,
        196,
        533,
        728,
        1056,
        1231,
        1557,
        1891,
        2072,
        2397,
        2728,
        3181,
        3646,
        5238,
        5438,
    ]
    for count, delay in enumerate(windows, 1):
        target = credit_offsets + delay + 90
        ticks = target - elapsed
        assert (ticks >= 0).all()
        q.gpu.play(0, ticks)
        q.work.frames += int(ticks.sum())
        elapsed = target
        t = q.gpu.telemetry()[: len(ids)]
        assert not t["trapped"].any()
        assert np.all(
            (t["credits_mons"] == count) & (t["cur_map"] == HALL) & (t["hof_flag"] == 1)
        )
    q.advance([bytes(47)] * len(ids))
    for j in ids:
        w = q.gpu.read_bus(j)
        assert w[0xD64B] == 0 and w[0xFF47] == 0xF0
        assert (
            w[0xC444:0xC450].tobytes() == END_TOP
            and w[0xC458:0xC464].tobytes() == END_BOTTOM
        )
        assert int(q.gpu.read_cart(j)[0x2598:0x3524].sum()) % 256 == 255


def door_and_oak(q):
    seeds = [
        p for x in [4, 6] for p in [r for r in read("menu_bag") if r["door_x"] == x][:8]
    ]
    print("Starting door stage", flush=True)
    src = q.setup(seeds)
    r = q.r
    print("Replayed ancestors", flush=True)
    exits = []
    for lane in range(q.n):
        p = seeds[src[lane]]
        n = r.randint(1, 19)
        close = hold(r.choice([START, B]), n)
        walk = hold(L, max(1, 17 * (p["door_x"] - 3) + r.randint(-4, 25) - n))
        exits.append((close + walk).ljust(96, bytes([D])))
    arrival = q.first_hit(exits, 21, 0xD35E, [HALL])
    winners = {}
    for i in np.argsort(arrival, kind="stable"):
        if arrival[i] > 21:
            winners.setdefault(src[i], i)
    print("Reached Hall", len(winners), flush=True)
    ids = list(winners.values())
    parents = [seeds[k] for k in winners]
    q.gpu.snapshot_to_pool(ids, np.arange(len(ids)))
    src = np.arange(q.n) * len(ids) // q.n
    q.gpu.fork(src)
    # Alternate A/B to advance text, then vary the phase independently for
    # Oak and the trainer card. Include shorter chords and deliberate gaps.
    texts = []
    for i in range(q.n):
        k = i % 8
        first = r.randrange(570, 720)
        second = r.randrange(850, 1180)
        texts.append(
            repeat(rhythm(k), first)
            + repeat(rhythm(r.randrange(6)), second - first)
            + repeat(rhythm(r.randrange(8)), 1440 - second)
        )
    flag = q.first_hit([s[:870] for s in texts], 790, 0xD5A2, [1])
    print("Reached Hall flag", int(np.count_nonzero(flag)), flush=True)
    credits = q.first_hit(
        [s[870:].ljust(1010, b"\0") for s in texts], 920, 0xCD3E, [1], continuation=True
    )
    valid = np.flatnonzero((flag > 790) & (credits > 920))
    keep = {}
    for i in valid[np.argsort(credits[valid], kind="stable")]:
        j = ids[src[i]]
        if j in keep:
            continue
        p = parents[src[i]]
        first, second = decode(p)
        seq = exits[j] + texts[i]
        row = {
            **p,
            **record(first, second + seq),
            "hall": p["total"] + int(arrival[j]),
            "flag": p["total"] + 96 + int(flag[i]),
            "credits": p["total"] + 966 + int(credits[i]),
        }
        keep[j] = (i, row)
    top = sorted(keep.values(), key=lambda pair: pair[1]["credits"])[:16]
    best = [i for i, _ in top]
    print("Reached credits", len(valid), flush=True)
    finish_credits(q, best, credits[best] + 870, 1880)
    q.finish(
        [row for _, row in top],
        arrivals=int(np.count_nonzero(arrival)),
        oak_successes=len(valid),
        complete=len(top),
        credit_entries=15,
    )


def shorten(r, runs_in, index):
    """Shorten one held button or idle run, allowing it to disappear."""
    mask, duration = runs_in[index]
    runs_in[index] = (mask, max(0, duration - r.randint(1, 3)))


def evolve(q):
    """Mutate menu and walk run lengths, scoring the actual map transition."""
    seeds = sorted(read("door_and_oak"), key=lambda p: p["hall"])[:10]
    parents = []
    menus = []
    for p in seeds:
        a, b = decode(p)
        parents.append(record(a, b[: p["reboot"]]))
        menus.append(runs(b[p["reboot"] : p["hall"] - len(a)]))
    src = q.setup(parents)
    r = q.r
    inputs = []
    for i, k in enumerate(src):
        timing = menus[k].copy()
        if i and k == src[i - 1]:
            for _ in range(r.choice([1, 2, 3, 5, 8])):
                shorten(r, timing, r.randrange(len(timing)))
            if i % 5 == 0:
                shorten(
                    r, timing, r.choice([j for j, (m, _) in enumerate(timing) if not m])
                )
        seq = b"".join(hold(m, t) for m, t in timing)
        inputs.append(seq.ljust(1040, bytes([D])))
    data, _ = batch(inputs)
    q.gpu.step_frames(data[:940])
    hits = np.zeros(q.n, np.int32)
    for j in range(940, len(data)):
        q.gpu.step_frames(data[j])
        warp, here = q.gpu.peek_wram([0xD365, 0xD35E]).T
        hits[(hits == 0) & (warp == HALL) & (here == HALL)] = j + 1
    t = q.gpu.telemetry()
    elapsed = t["frame"] - np.array([seeds[i]["reboot"] for i in src])
    assert ((elapsed == len(data)) | t["trapped"]).all()
    q.work.trajectories += q.n
    q.work.frames += int(elapsed.sum())
    ok = np.flatnonzero((hits > 941) & (t["trapped"] == 0) & (t["cur_map"] == HALL))
    keep = {}
    for i in ok[np.argsort(hits[ok], kind="stable")]:
        k = src[i]
        if k in keep:
            continue
        a, b = decode(parents[k])
        keep[k] = record(a, b + inputs[i][: hits[i]], parent=int(k), reboot=len(b))
    q.finish(
        keep.values(),
        successes=len(ok),
        traps=int(t["trapped"].sum()),
        parent_hall=seeds[0]["hall"],
        decrements=[1, 2, 3],
    )


def tail_inputs(count, r):
    variants = []
    # 4 x 4 cadences, 2,048 proposals each. Keep a copy of the best
    # discovered suffix even if it has a longer neutral lead-in to Oak.
    for p in sorted(read("door_and_oak"), key=lambda v: v["credits"])[:4]:
        a, b = decode(p)
        variants.append(b[p["hall"] - len(a) :])
    inputs = []
    for i in range(count):
        idx = i // 2048 % 4
        text = variants[idx]
        end = i % 2048
        if end >= len(text):
            # Spend the remaining lanes on small edits near the two text boxes.
            end = r.randint(1350, 1400)
            n = r.randint(1, 3)
            j = r.choice([r.randint(160, 710), r.randint(1030, 1370)])
            text = text[:j] + text[j + n :]
        inputs.append(text[:end].ljust(1940, b"\0"))
    return inputs


def evolve_tail(q):
    """Sweep every stopping frame for the retained cadences, plus text edits."""
    parents = read("evolve")[:4]
    src = q.setup(parents)
    inputs = tail_inputs(q.n, q.r)
    flags = q.first_hit([s[:895] for s in inputs], 840, 0xD5A2, [1])
    credits = q.first_hit(
        [s[895:] for s in inputs], 970, 0xCD3E, [1], continuation=True
    )
    valid = np.flatnonzero((flags > 840) & (credits > 970))

    def rank(i):
        return (
            parents[src[i]]["total"] + int(credits[i]),
            len(inputs[i].rstrip(b"\0")),
            int(flags[i]),
        )

    i = min(valid, key=rank)
    p = parents[src[i]]
    a, b = decode(p)
    suffix = inputs[i].rstrip(b"\0")
    deadline = 895 + int(credits[i])
    print("Winning cadence", i, len(suffix), deadline, flush=True)
    row = record(
        a,
        b + suffix,
        hall=p["total"],
        flag=p["total"] + int(flags[i]),
        credits=p["total"] + deadline,
    )
    q.finish([row], winner_lane=int(i))


def cuts(q):
    p = read("evolve_tail")[0]
    a, b = decode(p)
    seq = b[: p["hall"] - len(a)]
    suffix = b[len(seq) :]
    q.ancestors([record(a, seq)])
    deadline = p["credits"] - p["hall"]
    # A mutant can beat the starting cadences. Test every prefix of the actual
    # winner, including zero, under exactly the same neutral continuation.
    cuts = np.arange(len(suffix) + 1)
    q.gpu.restore_from_pool(np.zeros(len(cuts), int), cuts)
    t = q.play([suffix[:cut].ljust(deadline, b"\0") for cut in cuts])
    reached = (t["credits_mons"] == 1) & (t["cur_map"] == HALL) & (t["hof_flag"] == 1)
    earliest = int(np.flatnonzero(reached)[0])
    assert earliest > 0 and reached[-1]
    row = {**p, **record(a, seq + suffix[:earliest])}
    finish_credits(q, [earliest], np.array([deadline]), deadline)
    q.finish(
        [row],
        complete=1,
        credit_entries=15,
        cuts=len(cuts),
        first_success=earliest,
        cut_deadline=p["credits"],
    )


STAGES = {
    "title": title,
    "names": names,
    "save_cut": save_cut,
    "reboot": reboot,
    "menu_party": menu_party,
    "menu_bag": menu_bag,
    "door_and_oak": door_and_oak,
    "evolve": evolve,
    "evolve_tail": evolve_tail,
    "cuts": cuts,
}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=STAGES)
    args = p.parse_args()
    if not __debug__:
        raise RuntimeError("Run with assertions enabled")
    with Engine(LANES, pool_size=4096) as gpu:
        STAGES[args.stage](Beam(gpu, args.stage))


if __name__ == "__main__":
    main()
