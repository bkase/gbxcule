"""Novelty-only MAP-Elites from two bedroom checkpoints. One GPU burst per mode."""

import argparse
import os
import sys
import zlib
from base64 import b64decode, b64encode
from collections import Counter, defaultdict
from pathlib import Path
from random import Random
from time import monotonic
from typing import Any

import numpy as np

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from tools.alphaglitch.engine import Engine
from tools.alphaglitch.search import (
    CACHE,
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
    expand,
    hold,
    load,
    mash,
    movie,
    runs,
    save,
)

FIELDS = (
    "cur_map",
    "x",
    "y",
    "party_count",
    "bag_count",
    "badges",
    "hof_flag",
    "wram_hash",
)
LAB = CACHE / "phase3"
OUTPUT = OUT / "unguided_qd_summary.json"
LANES = 32768
SEED = 7429
STEP = 80
POOL = 4096
DIRECTIONS = (U, D, L, R)
BUTTONS = (0, A, A, B, B, SELECT, START)
MODES = ("clean", "rebooted")


def roots(mode):
    """Neither starting movie includes any inputs from the guided route on 1F."""
    p = load(LAB / "save_cut.json")["rows"][0]
    first = bytes.fromhex(p["first"])
    if mode == "clean":
        return [first[: p["bedroom"]] + bytes(40)]
    return [first, mash(855)]


def actions(r):
    """Generic random walks, holds, taps, chords and idles, identical in both modes."""
    out = b""
    while len(out) < STEP:
        if r.random() < 0.65:
            m = r.choice(DIRECTIONS)
            if r.randrange(6) == 0:
                m |= r.choice([A, B])
        else:
            m = r.choice(BUTTONS)
        if r.randrange(4) == 0:
            period = r.randint(3, 12)
            press = r.randint(1, period - 1)
            out += (hold(m, press) + bytes(period - press)) * r.randint(1, 6)
        else:
            out += hold(m, r.choice([2, 5, 9, 16, 19, 25, 34, 51, 68, 80]))
    return out[:STEP]


def descriptors(t):
    # Convert columns separately to preserve uint64 hashes without a float cast.
    return list(zip(*(t[f].tolist() for f in FIELDS), strict=True))


def balanced(candidates, slots, r):
    """Round robin over maps and coarse cells before taking sibling hashes."""
    groups = defaultdict(lambda: defaultdict(list))
    for key, i in candidates:
        groups[key[0]][key[1:-1]].append(i)
    queues = []
    for group in groups.values():
        cells = list(group.values())
        r.shuffle(cells)
        for cell in cells:
            r.shuffle(cell)
        stack = []
        while cells:
            stack.extend(c.pop() for c in cells)
            cells = [c for c in cells if c]
        queues.append(stack[::-1])
    r.shuffle(queues)
    picked = []
    while queues and len(picked) < slots:
        picked.extend(q.pop() for q in queues)
        queues = [q for q in queues if q]
    return picked[:slots]


def explore(mode, rounds):
    start = monotonic()
    prefix = roots(mode)
    rng = Random(SEED)
    work = Work()
    history = []
    # Persistent host archive of shortest observed input movies per full cell.
    # The pool is a rotating, stratified parent sample, four cohorts deep.
    archive = {}
    cohort_size = POOL // 4
    parents = [b""] * POOL
    cohorts = [[], [], [], [0]]
    latest = [0]
    with Engine(LANES, pool_size=POOL) as gpu:
        t = work.play(gpu, [prefix[0]], setup=True)
        for seq in prefix[1:]:
            gpu.power_cycle([0])
            t = work.play(gpu, [seq], setup=True)
        initial = descriptors(t)[0]
        archive[initial] = b""
        gpu.snapshot_to_pool([0], [0])
        for generation in range(rounds):
            if history and monotonic() - start > 32:
                break
            old = sum(cohorts, [])
            source = sorted(
                rng.choices(latest, k=LANES * 3 // 4) + rng.choices(old, k=LANES // 4)
            )
            gpu.fork(source)
            seqs = [actions(rng) for _ in range(LANES)]
            data = np.frombuffer(b"".join(seqs), np.uint8).reshape(LANES, STEP)
            frame = gpu.telemetry()["frame"].copy()
            gpu.step_frames(data.T)
            t = gpu.telemetry()
            work.frames += int((t["frame"] - frame).sum())
            work.trajectories += LANES
            keys = descriptors(t)
            prior = len(archive)
            improved = {}
            for i, key in enumerate(keys):
                if t["trapped"][i]:
                    continue
                parent = parents[source[i]]
                if key in archive and len(archive[key]) <= len(parent) + STEP:
                    continue
                archive[key] = parent + seqs[i]
                improved[key] = i
            selected = balanced(improved.items(), cohort_size, rng)
            if selected:
                group = generation % 4
                latest = list(
                    range(group * cohort_size, group * cohort_size + len(selected))
                )
                gpu.snapshot_to_pool(selected, latest)
                for slot, i in zip(latest, selected, strict=True):
                    parents[slot] = archive[keys[i]]
                cohorts[group] = latest
            history.append(
                dict(
                    new=len(archive) - prior,
                    cells=len(archive),
                    replacements=len(improved) - len(archive) + prior,
                    traps=int(t["trapped"].sum()),
                )
            )
            print(
                mode,
                len(history),
                history[-1],
                round(monotonic() - start, 2),
                flush=True,
            )
    # Only report on states actually seen at endpoints. Do not infer a map
    # visit from uninitialized memory, a reset screen or a warp destination.
    counts = Counter(key[0] for key in archive)
    coarse = Counter(key[:-1] for key in archive)

    def interesting(key):
        return (coarse[key[:-1]], -len(archive[key]))

    representatives = {}
    for key in archive:
        group = (key[0], *key[3:7])
        if group not in representatives or interesting(key) < interesting(
            representatives[group]
        ):
            representatives[group] = key
    discoveries = [
        dict(state=dict(zip(FIELDS, k, strict=True)), suffix=runs(archive[k]))
        for k in representatives.values()
    ]
    row = dict(
        mode=mode,
        work=work.report(),
        rounds=len(history),
        generations=history,
        root_lengths=list(map(len, prefix)),
        root=dict(zip(FIELDS, initial, strict=True)),
        prefix_zlib_base64=[b64encode(zlib.compress(s)).decode() for s in prefix],
        maps=sorted(counts),
        cells_by_map=dict(counts),
        map_xy=len({k[:3] for k in coarse}),
        xy=len({k[1:3] for k in coarse}),
        coarse_cells=len(coarse),
        unique_states=len(archive),
        unique_hashes=len({k[-1] for k in archive}),
        max_ticks=max(map(len, archive.values())),
        discoveries=discoveries,
    )
    for i, field in enumerate(FIELDS[3:7], start=3):
        row[field] = sorted({k[i] for k in coarse})
    save(LAB / f"qd_{mode}.json", row)
    print(mode, work.report(), row["maps"], row["map_xy"], len(discoveries), flush=True)


def replay_elite(prefix, discovery):
    from tools.alphaglitch.verify_pyboy import replay

    seqs = prefix.copy()
    seqs[-1] += expand(discovery["suffix"])
    script = (
        movie(*seqs) if len(seqs) == 2 else dict(events=runs(seqs[0]), milestones={})
    )

    def check(p, boot, frame, mask, label):
        if label != "final":
            return
        h = 0xCBF29CE484222325
        for b in [*p.memory[0xCC00:0xCC40], *p.memory[0xD000:0xD887]]:
            h = ((h ^ b) * 0x100000001B3) & 0xFFFFFFFFFFFFFFFF
        assert discovery["state"]["wram_hash"] == h

    report = replay(script, on_frame=check)
    last = report["milestones"][-1]
    for name in FIELDS[:-1]:
        assert last[name] == discovery["state"][name], (name, last, discovery)
    return dict(
        frames=report["frames"],
        wram_sha256=last["wram_sha256"],
        sram_sha256=report["final_sram_sha256"],
    )


def verify(recheck=False):
    if os.environ.get("CUDA_VISIBLE_DEVICES") != "":
        raise RuntimeError("Run verification CPU-only")
    data: dict[str, Any] = (
        load(OUTPUT)
        if recheck
        else dict(
            lanes=LANES,
            step_ticks=STEP,
            seed=SEED,
            descriptor=FIELDS,
            pyboy="2.6.1",
            method=(
                "Minimum ticks per observed cell. Balanced sampling over maps and"
                " cells. Identical generic joypad proposals. No route inputs or "
                "resets during exploration."
            ),
            coverage=(
                "Distinct generation endpoints including the root. map_xy "
                "includes the map ID, xy does not. Badges and flags are raw "
                "bytes. WRAM hashes include menu state."
            ),
            evidence=(
                "One rare coordinate per (map, party, bag, badges, flag) profile."
                " Concatenate uncompressed prefix boots with the suffix on the "
                "last boot."
            ),
            modes=[load(LAB / f"qd_{mode}.json") for mode in MODES],
        )
    )
    for row in data["modes"]:
        prefix = [zlib.decompress(b64decode(s)) for s in row["prefix_zlib_base64"]]
        assert list(map(len, prefix)) == row["root_lengths"]
        for d in row["discoveries"]:
            evidence = replay_elite(prefix, d)
            if recheck:
                assert evidence == d["verified"]
            else:
                d["verified"] = evidence
        print(row["mode"], len(row["discoveries"]), "PyBoy cold boots passed")
    rounds = min(row["rounds"] for row in data["modes"])
    matched = dict(
        rounds=rounds,
        trajectories=rounds * data["lanes"],
        unique_states={
            row["mode"]: row["generations"][rounds - 1]["cells"]
            for row in data["modes"]
        },
    )
    if recheck:
        assert matched == data["matched_budget"]
    else:
        data["matched_budget"] = matched
        save(OUTPUT, data)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=(*MODES, "verify", "recheck"))
    parser.add_argument("--rounds", type=int, default=20)
    args = parser.parse_args()
    if not __debug__:
        raise RuntimeError("Run with assertions enabled")
    if args.stage in MODES:
        explore(args.stage, args.rounds)
    else:
        verify(args.stage == "recheck")


if __name__ == "__main__":
    main()
