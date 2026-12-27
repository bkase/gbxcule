"""Offline PyBoy adjudication and an independent, locked CUDA parity pass."""

import argparse
import json
import os
import sys
import zlib
from base64 import b64decode
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
from pathlib import Path

import numpy as np

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from tools.alphaglitch.discover_hof import STAGES, events, lineage
from tools.alphaglitch.engine import Engine
from tools.alphaglitch.reference import capture
from tools.alphaglitch.search import (
    BEDROOM,
    CACHE,
    HALL,
    OUT,
    batch,
    hold,
    load,
    mash,
    movie,
    opening,
    save,
)
from tools.alphaglitch.verify_pyboy import FIELDS, replay

PROOF = CACHE / "proof"
ARCHIVE = OUT / "route_archive.json"
END_TOP = bytes.fromhex("60 7f 62 7f 64 7f 7f 64 7f 66 7f 68")
END_BOTTOM = bytes.fromhex("61 7f 63 7f 65 7f 7f 65 7f 67 7f 69")
FPS = 59.7275


def detect(first, second):
    """Locate map loads, real swaps, Oak's script, all credits and THE END."""
    times = {}
    maps = [[], []]
    party = []
    bag = []
    roll = []
    cut = len(first)
    swap = selected = 0
    battle_frames = 0

    def observe(p, b, f, mask, label):
        nonlocal swap, selected, battle_frames
        w = p.memory
        absolute = cut * b + f
        current = w[0xD35E]
        if not maps[b] and current != BEDROOM:
            return
        if not maps[b] or maps[b][-1]["id"] != current:
            maps[b].append({"frame": absolute, "id": current})
        if not b:
            if w[0xD3B2] == 0x25:
                times.setdefault("bedroom", absolute + 16)
            return
        if w[0xD057] != 0:
            battle_frames += 1
        if current != HALL:
            item, keys = w[0xCC35], w[0xCC29]
            if keys == 3 and w[0xCC28] == 254:
                times.setdefault("party", absolute + 18)
                if swap and not item:
                    party.append([swap, w[0xCC26] + 1, absolute])
            if keys == 7:
                times.setdefault("bag", absolute + 20)
                if not swap and item:
                    selected = item
                    times.setdefault("select", absolute + 6)
                if swap and not item:
                    bag.append([selected, w[0xCC36] + w[0xCC26] + 1, absolute])
            if w[0xD365] == HALL or w[0xD3B2] == HALL or w[0xD3B6] == HALL:
                times.setdefault("warp-set", absolute)
            swap = item
            return
        times.setdefault("hall-map", absolute)
        if w[0xD64B] == 1:
            times.setdefault("oak-walk", absolute + 38)
        if "oak-walk" in times and w[0xD64B] == 2 and w[0xD5A2] == 1:
            times.setdefault("hall-flag", absolute)
        if "hall-flag" not in times:
            return
        # CD3E also stores menu positions and the Hall party index. Require
        # all fifteen increments after the trainer card and actual END tiles.
        count = w[0xCD3E]
        if absolute - times["hall-flag"] > 500 and count == len(roll) + 1:
            roll.append(absolute)
        if (
            len(roll) == 15
            and count == 15
            and w[0xFF47] == 0xF0
            and bytes(w[0xC444:0xC450]) == END_TOP
            and bytes(w[0xC458:0xC464]) == END_BOTTOM
        ):
            times.setdefault("the-end", absolute)
            if w[0xD64B] == 0:
                times.setdefault("end-save", absolute)

    trial = second + bytes(6000)
    replay(movie(first, trial), on_frame=observe)
    if len(roll) != 15 or "end-save" not in times:
        raise ValueError(f"Incomplete ending {times} {roll}")
    # Leave the final record save enough time to finish its second checksum.
    stop = times["end-save"] + 16
    marks = {
        600: "title",
        700: "erase",
        1260: "new-game-title",
        1800: "oak-intro",
        times["bedroom"]: "bedroom",
        cut - 42: "save-menu",
        cut: "save-cut",
        cut + 600: "reboot-title",
        cut + 760: "continue",
        cut + 833: "expanded-party",
        maps[1][1]["frame"] + 105: "downstairs",
        times["party"]: "party",
        party[0][2] - 42: "party-switch",
        times["bag"]: "expanded-bag",
        times["select"]: "item-select",
        times["warp-set"]: "warp-set",
        times["hall-map"] - 12: "door",
        times["hall-map"]: "hall-map",
        times["oak-walk"]: "oak-walk",
        times["oak-walk"] + 191: "oak-congratulations",
        times["hall-flag"]: "hall-flag",
        times["hall-flag"] + 320: "trainer-card",
        roll[0] - 40: "credits-title",
        roll[0]: "credits-first",
        roll[0] + 68: "credits-mon",
        roll[0] + 145: "director",
        roll[-1]: "credits-last",
        times["the-end"]: "the-end",
        stop: "final",
    }
    for k, (_, _, f) in enumerate(party):
        marks[f] = f"switch-{k + 1}"
    evidence = {
        "maps_by_boot": maps,
        "party_swaps": party,
        "bag_swaps": bag,
        "battle_frames_boot1": battle_frames,
        "frames": stop,
        "milestones": times,
        "credit_frames": roll,
    }
    return movie(
        first, trial[: stop - cut], {str(f): v for f, v in sorted(marks.items())}
    ), evidence


def detect_node(args):
    index, variant, path, first, second = args
    script, evidence = detect(first, second)
    evidence.update(node=index, variant=variant, lineage=path)
    return script, evidence


def record_node(args):
    rank, (script, evidence) = args
    path = PROOF / f"route-{rank}"
    save(path.with_suffix(".json"), script)
    report = capture(
        path.with_suffix(".npz"), script, OUT / "hof_screens" if rank == 0 else None
    )
    final = report["milestones"][-1]
    assert (final["cur_map"], final["hof_flag"], final["credits_mons"]) == (HALL, 1, 15)
    assert report["frames"] == evidence["frames"]
    assert all(
        b["stored_checksum"] == b["expected_checksum"] for b in report["batteries"]
    )
    evidence.update(
        boot_frames=[b["frame"] for b in report["batteries"]],
        boot_tcycles=[
            r["cycles"]
            for r in report["milestones"]
            if r["label"] in ("save-cut", "final")
        ],
        sram_sha256=[b["sha256"] for b in report["batteries"]],
        final={k: final[k] for k in FIELDS},
        seconds=round(report["frames"] / FPS, 6),
        movie_sha256=sha256(path.with_suffix(".json").read_bytes()).hexdigest(),
    )
    return evidence


def adjudicate(nodes, indices):
    if os.environ.get("CUDA_VISIBLE_DEVICES") != "":
        raise RuntimeError("Run PyBoy with CUDA_VISIBLE_DEVICES='' outside flock")
    jobs = [
        (
            i,
            nodes[i]["variant"],
            lineage(nodes, i),
            *opening({"events": events(nodes, i)}),
        )
        for i in indices
    ]
    with ProcessPoolExecutor(max_workers=8) as workers:
        candidates = list(workers.map(detect_node, jobs))
        candidates.sort(key=lambda pair: pair[1]["frames"])
        print(
            "Complete credits sequences",
            len(candidates),
            "best",
            candidates[0][1],
            flush=True,
        )
        rows = list(workers.map(record_node, enumerate(candidates)))
    capture(PROOF / "opening.npz", load(OUT / "opening_best.json"))
    save(PROOF / "index.json", rows)
    print("Verified cold boots", len(rows), flush=True)
    return rows


def prepare():
    """Adjudicate every archived credits rollout, including off-beam mutations."""
    nodes = load(CACHE / "evolve.json")["nodes"]
    adjudicate(
        nodes,
        [
            i
            for i, node in enumerate(nodes)
            if node["stage"] in ("credits", "mutant-roll")
        ],
    )


def write_archive(rows):
    """Retain the winning trace graph. Intern repeated actions such as Oak mash."""
    nodes = load(CACHE / "evolve.json")["nodes"]
    edges, actions, seen = {}, [], {}
    for i in sorted({j for row in rows for j in row["lineage"]}):
        node = nodes[i]
        key = json.dumps(node["delta"])
        if key not in seen:
            seen[key] = len(actions)
            actions.append(node["delta"])
        edges[i] = {
            "parent": node["parent"],
            "stage": node["stage"],
            "variant": node["variant"],
            "action": seen[key],
        }
    keep = (
        "node",
        "frames",
        "boot_tcycles",
        "sram_sha256",
        "movie_sha256",
        "full_bus_checks",
    )
    save(
        ARCHIVE,
        {
            "tail": (
                "After the last action, hold neutral through the indicated total frame."
            ),
            "actions": actions,
            "nodes": edges,
            "movies": [{k: r[k] for k in keep} for r in rows],
        },
    )


def read_archive():
    data = load(ARCHIVE)
    nodes = {
        int(i): {**edge, "delta": data["actions"][edge["action"]]}
        for i, edge in data["nodes"].items()
    }
    return nodes, data["movies"]


def recheck():
    """Regenerate all movie files and CPU evidence without repeating the search."""
    nodes, movies = read_archive()
    rows = adjudicate(nodes, [m["node"] for m in movies])
    for expected, row in zip(movies, rows, strict=True):
        for name in ("node", "frames", "boot_tcycles", "sram_sha256", "movie_sha256"):
            assert expected[name] == row[name], (expected["node"], name)


def parity():
    """Play independent cold boots. One active warp per movie avoids branch skew."""
    rows = load(PROOF / "index.json")
    paths = [PROOF / f"route-{i}" for i in range(len(rows))] + [PROOF / "opening"]
    refs = [np.load(p.with_suffix(".npz")) for p in paths]
    reports = [json.loads(str(ref["report"])) for ref in refs]
    scripts = [load(p.with_suffix(".json")) for p in paths[:-1]] + [
        load(OUT / "opening_best.json")
    ]
    boots = [opening(s) for s in scripts]
    lanes = np.arange(len(paths)) * 32
    n = int(lanes[-1]) + 1
    checks = [0] * len(paths)
    with Engine(n) as gpu:
        for boot in range(2):
            if boot:
                gpu.power_cycle(lanes)
            targets = [
                [r for r in report["milestones"] if r["boot"] == boot]
                for report in reports
            ]
            starts = [0] * len(paths)
            for j in range(max(map(len, targets))):
                seqs = [b""] * n
                for i, lane in enumerate(lanes):
                    if j < len(targets[i]):
                        end = targets[i][j]["frame"]
                        seqs[lane] = boots[i][boot][starts[i] : end]
                        starts[i] = end
                if any(seqs):
                    gpu.play(*batch(seqs))
                t = gpu.telemetry()
                for i, lane in enumerate(lanes):
                    if j >= len(targets[i]):
                        continue
                    expected = targets[i][j]
                    frame = expected["frame"]
                    assert not t["trapped"][lane]
                    for field in (
                        "cycles",
                        "frame",
                        "pc",
                        "sp",
                        "af",
                        "bc",
                        "de",
                        "hl",
                        "event_bits_set",
                        *FIELDS,
                    ):
                        got = int(t[field][lane])
                        assert got == expected[field], (
                            i,
                            boot,
                            frame,
                            field,
                            got,
                            expected[field],
                        )
                    bus = gpu.read_bus(lane)
                    cpu = refs[i][f"bus_{boot}_{frame}"]
                    mismatch = np.flatnonzero(bus != cpu)
                    if len(mismatch):
                        a = mismatch[0]
                        raise AssertionError(
                            (i, boot, frame, hex(a), bus[a], cpu[a], len(mismatch))
                        )
                    checks[i] += 1
            for i, lane in enumerate(lanes):
                assert starts[i] == len(boots[i][boot])
                assert np.array_equal(gpu.read_cart(lane), refs[i]["carts"][boot])
            print(
                "PASS boot",
                boot,
                "full bus milestones",
                dict(Counter(checks)),
                "and all battery bytes",
                flush=True,
            )
    save(
        PROOF / "parity.json",
        {
            "checks": checks,
            "index_sha256": sha256((PROOF / "index.json").read_bytes()).hexdigest(),
        },
    )


def check_window(args):
    """Verify one battery interval reachable by PyBoy's tick API."""
    v, c, state = args
    prefix = zlib.decompress(b64decode(v["prefix_zlib_base64"]))
    assert sha256(prefix).hexdigest() == v["prefix_sha256"]
    assert len(prefix) == v["frames"][0]
    first = prefix + hold(1, c["frames"][0] - len(prefix))

    def hash_wram(p, boot, frame, mask, label):
        if label != "final":
            return
        h = 0xCBF29CE484222325
        for x in [*p.memory[0xCC00:0xCC40], *p.memory[0xD000:0xD887]]:
            h = ((h ^ x) * 0x100000001B3) & 0xFFFFFFFFFFFFFFFF
        assert h == state["wram_hash"], (v["seed"], frame, h)

    report = replay(movie(first, mash(850)), on_frame=hash_wram)
    assert report["batteries"][0]["sha256"] == c["sram_sha256"]
    assert c["cycles"][0] <= report["milestones"][1]["cycles"] <= c["cycles"][1]
    for field in FIELDS.keys() & state.keys():
        assert report["milestones"][-1][field] == state[field]
    return c["state"]


def atlas():
    if os.environ.get("CUDA_VISIBLE_DEVICES") != "":
        raise RuntimeError("Replay outside the GPU lock with CUDA_VISIBLE_DEVICES=''")
    path = OUT / "save_atlas.json"
    data = load(path)
    cases = [
        (data["variants"][c["variant"]], c, data["states"][c["state"]])
        for c in data["cuts"]
        if c["frames"]
    ]
    with ProcessPoolExecutor(max_workers=4) as workers:
        verified = list(workers.map(check_window, cases))
    evidence = {
        "sha256": sha256(path.read_bytes()).hexdigest(),
        "pyboy_intervals": len(verified),
        "pyboy_states": len(set(verified)),
    }
    save(PROOF / "atlas.json", evidence)
    print(evidence)


def signature(row):
    return (
        tuple((a, b) for a, b, _ in row["party_swaps"]),
        tuple((a, b) for a, b, _ in row["bag_swaps"]),
        tuple(tuple(m["id"] for m in maps) for maps in row["maps_by_boot"]),
    )


def menu_changes(path):
    """Explain the warp with bytes from the compared PyBoy milestone buses."""
    changes = []
    with np.load(path) as ref:
        for r in json.loads(str(ref["report"]))["milestones"]:
            label = r["label"]
            if label not in (
                "party",
                "item-select",
                "warp-set",
                "door",
            ) and not label.startswith("switch-"):
                continue
            w = ref[f"bus_{r['boot']}_{r['frame']}"]
            changes.append(
                {
                    "frame": r["total_frame"],
                    "label": r["label"],
                    "player_id_hex": w[0xD359:0xD35B].tobytes().hex(),
                    "last_map": int(w[0xD365]),
                    "warp_destinations": [int(w[0xD3B2]), int(w[0xD3B6])],
                    "owned_bits": sum(int(b).bit_count() for b in w[0xD2F7:0xD30A]),
                    "bag_count": int(w[0xD31D]),
                }
            )
    return changes


def publish():
    proof = load(PROOF / "parity.json")
    assert (
        proof["index_sha256"] == sha256((PROOF / "index.json").read_bytes()).hexdigest()
    )
    rows = load(PROOF / "index.json")
    assert len(proof["checks"]) == len(rows) + 1
    families = {}
    for i, row in enumerate(rows):
        source = PROOF / f"route-{i}.json"
        assert sha256(source.read_bytes()).hexdigest() == row["movie_sha256"]
        row.update(full_bus_checks=proof["checks"][i])
        key = signature(row)
        if key not in families:
            rank = len(families)
            name = (
                "routes/phase2_best.json"
                if rank == 0
                else f"routes/route-{rank:02d}.json"
            )
            row.update(
                movie=name,
                family_size=0,
                menu_changes=menu_changes(source.with_suffix(".npz")),
            )
            families[key] = row
            save(OUT / name, load(source))
        families[key]["family_size"] += 1
    write_archive(rows)
    with np.load(PROOF / "route-0.npz") as ref:
        report = json.loads(str(ref["report"]))
    save(OUT / "routes/phase2_pyboy.json", report)
    with np.load(PROOF / "opening.npz") as ref:
        opened = json.loads(str(ref["report"]))
    work = {}
    generations = []
    for stage in ["title", "names", "save", "reboot", *STAGES]:
        result = load(CACHE / (stage + ".json"))
        work[stage] = result["work"]
        generations.extend(result.get("stats", []))
    atlas = load(OUT / "save_atlas.json")
    atlas_proof = load(PROOF / "atlas.json")
    assert (
        atlas_proof["sha256"]
        == sha256((OUT / "save_atlas.json").read_bytes()).hexdigest()
    )
    work["atlas"] = atlas["work"]
    totals = Counter()
    for counts in work.values():
        totals.update(counts)
    frame_cuts = [c for c in atlas["cuts"] if c["frames"]]
    frame_states = [atlas["states"][c["state"]] for c in frame_cuts]
    assert atlas_proof["pyboy_intervals"] == len(frame_cuts)
    atlas_counts = {
        **atlas_proof,
        "variants": len(atlas["variants"]),
        "cut_times": sum(
            v["cycles"][1] - v["cycles"][0] + 1 for v in atlas["variants"]
        ),
        "stores": sum(v["stores"] for v in atlas["variants"]),
        "valid_intervals": len(atlas["cuts"]),
        "valid_frame_intervals": len(frame_cuts),
        "frame_interval_party_counts": dict(
            Counter(s["party_count"] for s in frame_states)
        ),
        "subframe_only_intervals": len(atlas["cuts"]) - len(frame_cuts),
        "distinct_states": len(atlas["states"]),
        "distinct_batteries": len({v["sram_sha256"] for v in atlas["cuts"]}),
        "subframe_only_map_ff": sum(
            s["cur_map"] == 255 and s not in frame_states for s in atlas["states"]
        ),
        "verification": (
            "PyBoy replay at the first frame of each tick-accessible interval. "
            "Other intervals are CUDA-only sub-frame measurements."
        ),
    }
    summary = {
        "pyboy": report["pyboy"],
        "rom_sha256": report["rom_sha256"],
        "fps": FPS,
        "goal": (
            "All 15 credits entries and THE END. Stop 16 ticks after the Hall "
            "script resets for the closing save."
        ),
        "search": (
            "Goal-directed menu and movement macros, MAP-Elites archive, then "
            "crossover and hold-duration mutations."
        ),
        "opening": {
            "control": 5165,
            "frames": opened["frames"],
            "saved": 5165 - opened["frames"],
            "boot_frames": [b["frame"] for b in opened["batteries"]],
            "full_bus_checks": proof["checks"][-1],
        },
        "gpu_search": dict(totals),
        "accounting": (
            "Completed lane ticks and branch rollouts in the recorded search. "
            "Setup replays are separate. Tests, diagnostics and verification are "
            "excluded."
        ),
        "gpu_all_search_ticks": totals["frames"] + totals["setup_frames"],
        "work_by_stage": work,
        "generations": generations,
        "save_atlas": atlas_counts,
        "route_units": (
            "Cumulative frames. Swaps are [one-based source, one-based "
            "destination, frame]. Maps exclude uninitialized RAM before the "
            "bedroom."
        ),
        "verified": {
            "movies": len(rows),
            "archive": ARCHIVE.name,
            "archive_sha256": sha256(ARCHIVE.read_bytes()).hexdigest(),
            "full_bus_checks": sum(proof["checks"][:-1]),
            "sram_images": 2 * len(rows),
            "battle_free_boot1": sum(r["battle_frames_boot1"] == 0 for r in rows),
            "map_chains": len({signature(r)[2] for r in rows}),
            "families": len(families),
            "selection": (
                "Fastest movie per observed ordered party swaps, "
                "bag swaps and map chain."
            ),
        },
        "routes": list(families.values()),
    }
    (OUT / "discovery_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(
        json.dumps(
            {"best": rows[0], "gpu": dict(totals), "atlas": atlas_counts}, indent=2
        )
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "stage", choices=["prepare", "recheck", "parity", "atlas", "publish"]
    )
    if not __debug__:
        raise RuntimeError("Run verification with assertions enabled")
    globals()[p.parse_args().stage]()


if __name__ == "__main__":
    main()
