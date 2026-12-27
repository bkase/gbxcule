"""Beam search for fast openings and exhaustive retirement-time SAVE cuts.

Run each stage separately under the shared GPU lock. Checkpoints contain only
joypad inputs and observations. Every stage starts from empty SRAM.
"""

import argparse
import sys
import zlib
from base64 import b64encode
from bisect import bisect_left, bisect_right
from collections import Counter
from hashlib import sha256
from pathlib import Path

import numpy as np

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from tools.alphaglitch.engine import Engine
from tools.alphaglitch.search import (
    BEDROOM,
    CACHE,
    HALL,
    OUT,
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
    movie,
    save,
)


def save_beam(stage, work, rows, **details):
    if not rows:
        raise ValueError(f"No survivors for {stage}")
    save(CACHE / f"{stage}.json", {"work": work.report(), "rows": rows, **details})
    print(stage, len(rows), work.report(), details, flush=True)
    for r in rows[:8]:
        print({k: v for k, v in r.items() if k != "seq"}, len(r["seq"]) // 2)


def parents(gpu, work, stage):
    seeds = load(CACHE / f"{stage}.json")["rows"]
    seqs = [bytes.fromhex(r["seq"]) for r in seeds]
    work.play(gpu, seqs, setup=True)
    ids = np.arange(len(seeds))
    gpu.snapshot_to_pool(ids, ids)
    src = np.arange(gpu.count) * len(seeds) // gpu.count
    gpu.fork(src)
    return seeds, seqs, src


def title(gpu, rng):
    """Search title/menu timing. Keep early arrivals and useful inventory bytes."""
    n, work = gpu.count, Work()
    seqs = []
    for i in range(n):
        skip = int(rng.integers(0, 421))
        clear = int(rng.integers(682, 711))
        confirm = int(rng.integers(2, 12))
        speed = i % 5
        wait = int(rng.integers(0, 40))
        # Clear SRAM through the title chord. Re-enter via the main menu.
        seq = hold((0, A, START, 0x46)[i % 4], skip) + hold(0x46, clear - skip)
        seq += hold(D, confirm) + hold(A, 40)
        if speed < 2:
            seq += mash(621) + hold(D, 8) + hold(A, 30)
            seq += hold((L, R)[speed], 8) + hold(B, 24) + bytes(wait)
        else:
            seq += mash(608) + bytes(wait)
        # Vary the phase of the title and NEW GAME presses.
        period = 1 + (i // 4) % 5
        seq += (hold(A, period) + bytes(period)) * 90
        seqs.append(seq[:1610].ljust(1610, b"\x01"))
    # Capture the first tick that Red initializes the bedroom. This is an
    # intro landmark, not yet an overworld state.
    work.play(gpu, [s[:1360] for s in seqs])
    arrived = np.zeros(n, np.int32)
    addresses = [0xD35E, 0xD355, 0xD359, 0xD35A]
    fields = gpu.peek_wram(addresses)
    arrived[fields[:, 0] == BEDROOM] = 1360
    for f in range(1364, 1601, 4):
        data = np.frombuffer(b"".join(s[f - 4 : f] for s in seqs), np.uint8)
        gpu.step_frames(data.reshape(n, 4).T)
        work.frames += n * 4
        fields = gpu.peek_wram(addresses)
        arrived[(arrived == 0) & (fields[:, 0] == BEDROOM)] = f
    ok = np.flatnonzero(arrived)
    hist = {}
    keep = {}
    for i in ok[np.argsort(arrived[ok], kind="stable")]:
        _, opt, hi, lo = map(int, fields[i])
        hist[opt] = hist.get(opt, 0) + 1
        # In an expanded bag alternating WRAM bytes become item IDs and
        # quantities. Keep the target byte in either alignment, and controls.
        key = opt, hi == HALL, lo == HALL
        if key not in keep and all(gpu.read_cart(int(i))[0x2F2C:0x30C0] == 255):
            keep[key] = {
                "seq": seqs[i][: arrived[i]].hex(),
                "options": opt,
                "id": [hi, lo],
            }
    save_beam(
        "title",
        work,
        list(keep.values()),
        successes=hist,
        high=int(sum(fields[ok, 2] == HALL)),
        low=int(sum(fields[ok, 3] == HALL)),
    )


def names(gpu, rng):
    """Evolve Oak advance rhythms and preset name choices for each title elite."""
    n, work = gpu.count, Work()
    seeds, seqs, src = parents(gpu, work, "title")
    picks = [hold(D, 7), hold(U, 7), bytes([D, D, 0, 0, 0, D, D, D]), hold(D, 4)]
    choices = rng.integers(0, 4, (n, 2))
    timing = rng.integers(-8, 9, (n, 2))
    variants = []
    for i, ((a, b), (p, q)) in enumerate(zip(choices, timing, strict=True)):
        # Alternate A/B to hold the text accelerator while generating edges.
        def advance(frames, index=i):
            return mash(frames, *((A, B), (B, A))[index % 2])

        seq = advance(782 + p) + picks[a] + hold(A, 4)
        seq += advance(359 + q) + picks[b] + hold(A, 4)
        seq += advance(710)
        variants.append(seq)
    work.play(gpu, [s[:1752] for s in variants])
    end = np.zeros(n, np.int32)
    for f in range(1752, 1821, 2):
        if f > 1752:
            gpu.step_frames(
                np.frombuffer(b"".join(s[f - 2 : f] for s in variants), np.uint8)
                .reshape(n, 2)
                .T
            )
            work.frames += 2 * n
        warp = gpu.peek_wram([0xD3B2])[:, 0]
        end[(end == 0) & (warp == 0x25)] = f
    names_found = gpu.peek_wram([0xD158, 0xD159, 0xD34A, 0xD34B])
    keep = {}
    for i in np.argsort(end, kind="stable"):
        if not end[i]:
            continue
        parent = src[i]
        p, r = (bytes(x).hex() for x in np.split(names_found[i], 2))
        key = (parent, p, r)
        if key not in keep:
            seq = seqs[parent] + variants[i][: end[i]]
            keep[key] = {**seeds[parent], "seq": seq.hex(), "player": p, "rival": r}
    save_beam(
        "names",
        work,
        sorted(keep.values(), key=lambda r: len(r["seq"])),
        successes=int(np.count_nonzero(end)),
    )


def save_menu(gpu, rng):
    """Search for the first successful SAVE prompt, retaining bedroom diversity."""
    n, work = gpu.count, Work()
    seeds, seqs, src = parents(gpu, work, "names")
    candidates = []
    for _ in range(n):
        steps = int(rng.choice([0, 0, 1, 2]))
        turn = int(rng.integers(3, 11))
        walk = hold(R, turn + 16 * steps) if steps else b""
        delay = int(rng.integers(27, 36)) if not steps else int(rng.integers(20, 31))
        rhythm = int(rng.choice([4, 5, 5, 5, 6]))
        nav = (hold(D, 2) + bytes(rhythm - 2)) * 2 + hold(D, int(rng.integers(2, 5)))
        text = mash(int(rng.integers(60, 68)), A, B)
        confirm = mash(int(rng.integers(6, 15)), A, 0) + bytes(1)
        candidates.append(walk + hold(START, delay) + nav + text + confirm)
    results = work.play(gpu, [s + hold(A, 22) for s in candidates])
    ok = np.flatnonzero((results["save_status"] == 2) & (results["text_box_id"] == 20))
    keep = {}
    for i in ok:
        parent = src[i]
        seed = seeds[parent]
        pos = [int(results[i][k]) for k in ("x", "y")]
        key = (*seed["id"], seed["options"], *pos, seed["player"], seed["rival"])
        seq = seqs[parent] + candidates[i]
        if key not in keep or len(seq) * 2 < len(keep[key]["seq"]):
            keep[key] = {
                **seed,
                "position": pos,
                "bedroom": len(seqs[parent]),
                "seq": seq.hex(),
            }
    save_beam(
        "save",
        work,
        sorted(keep.values(), key=lambda r: len(r["seq"])),
        successes=len(ok),
    )


SAVE_FIRST, CHECKSUM = 0x2598, 0x3523
FIELDS = (
    "cur_map",
    "x",
    "y",
    "party_count",
    "bag_count",
    "badges",
    "hof_flag",
    "wram_hash",
    "save_status",
    "trapped",
    "pc_region_mask",
)


def intervals(cart, trace, start, first):
    """Partition every integer cut time. Unchanged stores cannot split a state."""
    data = bytearray(cart)
    total = sum(data[SAVE_FIRST : CHECKSUM + 1]) & 255
    ticks = [start] + [ts for ts, _, a, _, _ in trace if a == 65535]
    valid = []
    lo = start

    def emit(hi):
        if total != 255 or hi < lo:
            return
        j = bisect_left(ticks, lo)
        k = bisect_right(ticks, hi) - 1
        valid.append(
            {
                "cycles": [lo, hi],
                "frames": [first + j, first + k] if j <= k else None,
                "sram_sha256": sha256(data).hexdigest(),
                "stored_checksum": data[CHECKSUM],
            }
        )

    for ts, _, a, before, after in trace:
        if a == 65535 or before == after:
            continue
        assert data[a] == before
        emit(ts - 1)
        data[a] = after
        if SAVE_FIRST <= a <= CHECKSUM:
            total = (total + after - before) & 255
        lo = ts
    emit(ticks[-1])
    return valid, ticks, bytes(data)


def atlas(gpu, rng, *, remaining=False):
    """Power cycle at every distinct valid cut, in two bounded batches."""
    seeds = load(CACHE / "save.json")["rows"]
    # Cover the observed name pairs at each speed, plus all positions for
    # both alignments of the target byte. Always keep the shortest prefix.
    keep = {}
    for i, s in enumerate(seeds):
        keep.setdefault((s["options"], s["player"], s["rival"]), i)
        hi, lo = s["id"]
        keep.setdefault((s["options"], hi == HALL, lo == HALL, *s["position"]), i)
    indices = sorted(set(keep.values()))
    previous = {"work": {}, "states": [], "variants": [], "cuts": []}
    if remaining:
        previous = load(OUT / "save_atlas.json")
        if [r["seed"] for r in previous["variants"]] != indices:
            raise ValueError("Run the initial atlas batch for this search first")
        indices = sorted(set(range(len(seeds))) - set(indices))
        if not indices:
            return
    work = Work(**previous["work"])
    seqs = [bytes.fromhex(seeds[i]["seq"]) for i in indices]
    n = len(seqs)
    before = work.play(gpu, seqs, setup=True)
    carts = [gpu.read_cart(i).tobytes() for i in range(n)]
    assert all(
        c[SAVE_FIRST : CHECKSUM + 1] == b"\xff" * (CHECKSUM + 1 - SAVE_FIRST)
        for c in carts
    )
    ids = np.arange(n)
    gpu.snapshot_to_pool(ids, ids)
    span = 170
    logs = gpu.journal(n, A, span)
    work.frames += n * span
    work.trajectories += n
    variants, cuts, sources, durations = [], [], [], []
    for j, (idx, journal) in enumerate(zip(indices, logs, strict=True)):
        seed = seeds[idx]
        start = int(before[j]["cycles"])
        first = len(seqs[j])
        trace = journal.tolist()
        valid, ticks, final = intervals(carts[j], trace, start, first)
        assert len(ticks) == span + 1 and final == gpu.read_cart(j).tobytes()
        stores = [row for row in trace if row[2] != 65535]
        assert (
            stores
            and stores[-1][0] < ticks[-20]
            and valid[-1]["cycles"][1] == ticks[-1]
        )
        variants.append(
            {
                **{k: v for k, v in seed.items() if k != "seq"},
                "seed": idx,
                "prefix_sha256": sha256(seqs[j]).hexdigest(),
                "frames": [first, first + span],
                "cycles": [start, ticks[-1]],
                "stores": len(stores),
                "last_store": stores[-1][0],
            }
        )
        for v in valid:
            # Choose a tick when one exists. Otherwise test the exact first
            # valid retirement, even for windows shorter than an instruction.
            t = v["cycles"][0] if not v["frames"] else ticks[v["frames"][0] - first]
            cuts.append({"variant": j, **v})
            sources.append(j)
            durations.append(t - start)
            work.frames += bisect_right(ticks, t) - 1
            work.partial_tick_tcycles += t - ticks[bisect_right(ticks, t) - 1]
    m = len(cuts)
    print(n, "variants", m, "valid windows", flush=True)
    ids = np.arange(m)
    gpu.restore_from_pool(sources, ids)
    gpu.play(A, durations, cycles=True)
    for i, c in enumerate(cuts):
        assert sha256(gpu.read_cart(i)).hexdigest() == c["sram_sha256"]
    gpu.power_cycle(ids)
    reboot = mash(850)
    data, lengths = batch([reboot] * m)
    gpu.play(data, lengths)
    after = gpu.telemetry()[:m]
    work.trajectories += m
    work.frames += int(after["frame"].sum())
    states = {tuple(s[k] for k in FIELDS): i for i, s in enumerate(previous["states"])}
    for c, t in zip(cuts, after, strict=True):
        key = tuple(int(t[k]) for k in FIELDS)
        c["state"] = states.setdefault(key, len(states))
        c["variant"] += len(previous["variants"])
    variants = previous["variants"] + variants
    cuts = previous["cuts"] + cuts
    for v in variants:
        data = bytes.fromhex(seeds[v["seed"]]["seq"])
        assert sha256(data).hexdigest() == v["prefix_sha256"]
        v["prefix_zlib_base64"] = b64encode(zlib.compress(data, 9)).decode()
    out = {
        "work": work.report(),
        "intervals": "inclusive, absolute boot-0 T-cycles / completed ticks",
        "reboot": "850 ticks alternating A, neutral",
        "save_input": "Hold A from the end of the prefix to the chosen cut",
        "search_variants": len(set(keep.values())),
        "variants": variants,
        "states": [dict(zip(FIELDS, key, strict=True)) for key in states],
        "cuts": cuts,
    }
    save(OUT / "save_atlas.json", out)
    print(
        len(states),
        "distinct states",
        work.report(),
        Counter(
            (s["cur_map"], s["party_count"], s["bag_count"], s["trapped"])
            for s in out["states"]
        ),
    )


def extend(gpu, rng):
    """Fill the remaining combinations of position, names, ID and options."""
    atlas(gpu, rng, remaining=True)


def reboot(gpu, rng):
    """Search Continue timing, measuring earliest *actionable* post-cut tick."""
    n, work = gpu.count, Work()
    atlas = load(OUT / "save_atlas.json")
    seeds = load(CACHE / "save.json")["rows"]
    roots = []
    for c in atlas["cuts"]:
        if c["variant"] >= atlas["search_variants"]:
            continue
        t = atlas["states"][c["state"]]
        if (
            not c["frames"]
            or t["party_count"] != 255
            or t["cur_map"] != BEDROOM
            or t["trapped"]
        ):
            continue
        v = atlas["variants"][c["variant"]]
        seq = bytes.fromhex(seeds[v["seed"]]["seq"])
        first = c["frames"][0]
        roots.append((first, seq + hold(A, first - len(seq)), v, c))
    roots.sort(key=lambda r: r[0])
    ids = np.arange(len(roots))
    work.play(gpu, [r[1] for r in roots], setup=True)
    for i, r in enumerate(roots):
        assert sha256(gpu.read_cart(i)).hexdigest() == r[3]["sram_sha256"]
    gpu.power_cycle(ids)
    gpu.snapshot_to_pool(ids, ids)
    src = np.arange(n) * len(roots) // n
    gpu.fork(src)
    # A successful open of START proves a usable overworld. Store the
    # exact prefix before START and also the menu timing for reproduction.
    seqs = []
    for i in range(n):
        dash = int(rng.integers(0, 475))
        button = (A, B, START, 0)[i % 4]
        period = int(rng.choice([1, 1, 2, 3, 4, 5]))
        title_skip = hold(button, dash)
        phase = int(rng.integers(675, 729))
        cont = title_skip + ((hold(A, period) + bytes(period)) * 400)[: phase - dash]
        speed = int(rng.choice([1, 1, 2, 3, 4]))
        cont += (hold(A, speed) + bytes(speed)) * 90
        seqs.append(cont[: int(rng.integers(798, 852))])
    t = work.play(gpu, [s + hold(START, 23) for s in seqs])
    menu = gpu.peek_wram([0xCC25, 0xCC29])
    ok = np.flatnonzero(
        (menu[:, 0] == 11)
        & (menu[:, 1] == 0xCB)
        & (t["party_count"] == 255)
        & (t["cur_map"] == BEDROOM)
    )
    keep = {}
    for i in ok:
        first, seq, v, c = roots[src[i]]
        key = (v["options"], *v["id"], *v["position"])
        if key in keep and keep[key]["total"] <= first + len(seqs[i]):
            continue
        keep[key] = {
            "first": seq.hex(),
            "second": seqs[i].hex(),
            "total": first + len(seqs[i]),
            "variant": c["variant"],
            "bedroom": v["bedroom"],
            "id": v["id"],
            "position": v["position"],
            "options": v["options"],
        }
    rows = sorted(keep.values(), key=lambda r: r["total"])
    if not rows:
        raise ValueError("No successful Continue")
    save(CACHE / "reboot.json", {"work": work.report(), "rows": rows})
    best = rows[0]
    first, second = bytes.fromhex(best["first"]), bytes.fromhex(best["second"])
    save(
        OUT / "opening_best.json",
        movie(
            first,
            second,
            {str(len(first)): "save-cut", str(best["total"]): "expanded-party"},
        ),
    )
    print(len(ok), "successes", len(rows), "elites", work.report())
    for r in rows[:10]:
        print(
            r["id"],
            r["position"],
            r["total"],
            len(r["first"]) // 2,
            len(r["second"]) // 2,
        )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "stage", choices=["title", "names", "save", "atlas", "extend", "reboot"]
    )
    p.add_argument("--lanes", type=int, default=16384)
    p.add_argument("--seed", type=int, default=2701)
    args = p.parse_args()
    if not __debug__:
        raise RuntimeError("Run the sweep with assertions enabled")
    with Engine(args.lanes, pool_size=4096) as gpu:
        globals()[args.stage if args.stage != "save" else "save_menu"](
            gpu, np.random.default_rng(args.seed)
        )


if __name__ == "__main__":
    main()
