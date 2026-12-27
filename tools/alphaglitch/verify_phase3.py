"""Adjudicate the Phase 3 movie on CPU, then compare to CUDA in a separate burst."""

import argparse
import json
import os
import sys
from collections import Counter
from hashlib import sha256
from pathlib import Path

import numpy as np

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from tools.alphaglitch.engine import Engine
from tools.alphaglitch.optimize_speedrun import BASE, LAB, LANES, STAGES, decode, read
from tools.alphaglitch.reference import capture, cartridge
from tools.alphaglitch.search import HALL, OUT, START, batch, load, movie, opening, save
from tools.alphaglitch.verify_pyboy import FIELDS, replay
from tools.alphaglitch.verify_routes import FPS, detect, menu_changes

PROOF = LAB / "proof"
ROUTE = OUT / "hof_route_best.json"
REPORT = OUT / "hof_pyboy.json"
SCREENS = OUT / "best_screens"
SUMMARY = OUT / "phase3_summary.json"


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def cpu_only():
    if os.environ.get("CUDA_VISIBLE_DEVICES") != "":
        raise RuntimeError("Run CPU replays outside flock with CUDA_VISIBLE_DEVICES=''")


def trace(a, b, final):
    """Measure menu times, bedroom fade-in and the last changed SRAM byte."""
    times = {}
    previous = b""

    def observe(p, boot, f, mask, label):
        nonlocal previous
        w = p.memory
        total = f + boot * len(a)
        if not boot:
            if w[0xD35E] == 0x26 and w[0xD3B2] == 0x25:
                times.setdefault("bedroom_warp", total)
            return
        if w[0xD35E] == 0x26 and w[0xD163] == 255 and w[0xD088] == 2:
            if w[0xFF47] == 0:
                times["fade"] = total
            elif w[0xFF47] == 0xE4 and "fade" in times:
                times.setdefault("reloaded_bedroom", total)
        if w[0xD35E] == 0x25:
            times.setdefault("first_floor", total)
            if mask & START:
                times.setdefault("start_input", total)
            if w[0xCC29] == 0xCB:
                times.setdefault("start_menu", total)
            if w[0xCC29] == 7:
                times.setdefault("bag_menu", total)
        if total >= final - 25:
            now = cartridge(p)
            if previous and now != previous:
                times["last_sram_change"] = total
                if now[0x3523] != previous[0x3523]:
                    times["last_checksum"] = total
            previous = now

    report = replay(movie(a, b + bytes(60)), on_frame=observe)
    assert times.pop("last_checksum") == times["last_sram_change"] <= final
    assert sum(previous[0x2598:0x3524]) % 256 == 255
    assert report["final_sram_sha256"] == sha256(previous).hexdigest()
    times.pop("fade")
    times.update(boot0=len(a), last_input=len(a) + len(b.rstrip(b"\0")), finish=final)
    return times, report["final_sram_sha256"]


def prepare(recheck=False):
    cpu_only()
    a, b = opening(load(ROUTE)) if recheck else decode(read("cuts")[0])
    b = b.rstrip(b"\0")
    # The Phase 2 detector adds 6,000 neutral ticks. Supply enough to see
    # the full roll even though this movie stops all inputs much earlier.
    script, evidence = detect(a, b + bytes(512))
    a, full = opening(script)
    times, battery = trace(a, full, evidence["frames"])
    assert times["last_input"] == len(a) + len(b)
    credit = evidence["credit_frames"]
    assert evidence["battle_frames_boot1"] == 0 and len(credit) == 15
    assert [r["id"] for r in evidence["maps_by_boot"][1]] == [0x26, 0x25, HALL]
    times.update(
        hall=evidence["milestones"]["hall-map"],
        flag=evidence["milestones"]["hall-flag"],
        warp_set=evidence["milestones"]["warp-set"],
        the_end=evidence["milestones"]["the-end"],
        credits_first=credit[0],
        credits_last=credit[-1],
    )
    if not recheck:
        row = read("cuts")[0]
        assert (row["hall"], row["flag"], row["credits"]) == (
            times["hall"],
            times["flag"],
            credit[0],
        )

    # Removing the last input is an independent negative control from boot 0.
    shorter = movie(a, b[:-1].ljust(len(full), b"\0"))
    negative = replay(shorter)
    stopped = negative["milestones"][-1]
    assert stopped["credits_mons"] == 0 and stopped["hof_flag"] == 1
    assert negative["final_sram_sha256"] != battery
    evidence["one_tick_earlier"] = {
        k: stopped[k] for k in ("total_frame", "cur_map", "hof_flag", "credits_mons")
    }
    evidence["one_tick_earlier"]["final_sram_sha256"] = negative["final_sram_sha256"]
    marks = {
        int(f): label
        for f, label in script["milestones"].items()
        if label
        not in {
            "party-switch",
            "save-menu",
            "oak-congratulations",
            "expanded-party",
            "oak-intro",
        }
    }
    marks.update(
        {
            1520: "oak-intro",
            2238: "player",
            2636: "rival",
            len(a) - 14: "save-menu",
            times["reloaded_bedroom"] + 3: "expanded-party",
            times["first_floor"]: "first-floor",
            times["start_menu"] + 2: "start-menu",
            evidence["party_swaps"][0][2] - 29: "party-switch",
            times["hall"] + 207: "oak-ceremony",
            times["hall"] + 279: "hall-text",
            times["last_input"]: "last-input",
            times["last_sram_change"]: "closing-checksum",
        }
    )
    for i, frame in enumerate(credit[1:-1], 2):
        marks[frame] = f"credit-{i:02d}"
    script = movie(a, full, {str(f): label for f, label in sorted(marks.items())})
    if recheck:
        assert script == load(ROUTE)
    save(PROOF / "movie.json", script)
    report = capture(PROOF / "movie.npz", script, SCREENS, all_sram=True)
    assert report["final_sram_sha256"] == battery
    assert all(
        v["expected_checksum"] == v["stored_checksum"] for v in report["batteries"]
    )
    assert report["milestones"][-1]["badges"] == 0
    if recheck:
        assert report == load(REPORT)
    evidence.update(times=times, menu_changes=menu_changes(PROOF / "movie.npz"))
    save(PROOF / "observed.json", evidence)
    print(
        times,
        negative["final_sram_sha256"],
        len(report["milestones"]),
        "milestones",
        flush=True,
    )


def parity():
    """Full reads from two independent emulators, including all four RAM banks."""
    path = PROOF / "movie.json"
    boots = opening(load(path))
    checks = []
    with np.load(PROOF / "movie.npz") as cpu, Engine() as gpu:
        report = json.loads(str(cpu["report"]))
        for boot, seq in enumerate(boots):
            if boot:
                gpu.power_cycle()
            pos = 0
            for target in report["milestones"]:
                if target["boot"] != boot:
                    continue
                end = target["frame"]
                if end > pos:
                    gpu.play(*batch([seq[pos:end]]))
                pos = end
                t = gpu.telemetry()[0]
                assert not t["trapped"]
                for name in (
                    "frame",
                    "pc",
                    "sp",
                    "af",
                    "bc",
                    "de",
                    "hl",
                    "cycles",
                    "event_bits_set",
                    *FIELDS,
                ):
                    assert t[name] == target[name], (
                        boot,
                        end,
                        name,
                        int(t[name]),
                        target[name],
                    )
                bus = gpu.read_bus()
                sram = gpu.read_cart()
                for name, actual in (("bus", bus), ("sram", sram)):
                    expected = cpu[f"{name}_{boot}_{end}"]
                    if not np.array_equal(actual, expected):
                        where = np.flatnonzero(actual != expected)
                        raise AssertionError(
                            (boot, end, name, len(where), hex(where[0]))
                        )
                checks.append(
                    dict(
                        boot=boot,
                        frame=end,
                        label=target["label"],
                        bus_sha256=sha256(bus.tobytes()).hexdigest(),
                        sram_sha256=sha256(sram.tobytes()).hexdigest(),
                    )
                )
            assert pos == len(seq) and np.array_equal(
                gpu.read_cart(), cpu["carts"][boot]
            )
        assert len(checks) == len(report["milestones"])
    proof = dict(
        movie_sha256=digest(path),
        reference_sha256=digest(PROOF / "movie.npz"),
        milestones=len(checks),
        bus_bytes_each=65536,
        sram_bytes_each=32768,
        mismatched_bytes=0,
        checks=checks,
    )
    save(PROOF / "parity.json", proof)
    print("PASS", len(checks), "full bus, SRAM and register comparisons")


def with_times(values):
    return {k: dict(frames=v, seconds=round(v / FPS, 6)) for k, v in values.items()}


def comparison(t, phase2):
    a, b = opening(load(BASE))
    prior, cart = trace(a, b, phase2["frames"])
    assert cart == phase2["sram_sha256"][-1]
    times = phase2["milestones"]
    prior.update(
        hall=times["hall-map"],
        flag=times["hall-flag"],
        warp_set=times["warp-set"],
        the_end=times["the-end"],
        credits_first=phase2["credit_frames"][0],
        credits_last=phase2["credit_frames"][-1],
    )
    segments = {}
    for name, start, end in [
        ("boot0", None, "boot0"),
        ("reboot_to_1f", "boot0", "first_floor"),
        ("1f_to_start_menu", "first_floor", "start_menu"),
        ("start_menu_to_warp", "start_menu", "warp_set"),
        ("warp_to_hall", "warp_set", "hall"),
        ("hall_to_flag", "hall", "flag"),
        ("flag_to_credits", "flag", "credits_first"),
        ("credits_to_the_end", "credits_first", "the_end"),
        ("the_end_to_finish", "the_end", "finish"),
        ("1f_to_hall", "first_floor", "hall"),
        ("start_menu_to_hall", "start_menu", "hall"),
        ("start_input_to_hall", "start_input", "hall"),
        ("hall_to_last_input", "hall", "last_input"),
    ]:
        old, new = [x[end] - x.get(start, 0) for x in (prior, t)]
        segments[name] = dict(
            phase2=old, phase3=new, saved=old - new, seconds=round(new / FPS, 6)
        )
    return dict(
        phase2=with_times(prior),
        phase3=with_times(t),
        saved_frames={k: prior[k] - v for k, v in t.items()},
        segments=segments,
    )


def publish():
    cpu_only()
    proof = load(PROOF / "parity.json")
    assert proof["reference_sha256"] == digest(PROOF / "movie.npz")
    assert proof["movie_sha256"] == digest(PROOF / "movie.json")
    with np.load(PROOF / "movie.npz") as ref:
        report = json.loads(str(ref["report"]))
    observed = load(PROOF / "observed.json")
    t = observed.pop("times")
    phase2 = load(OUT / "discovery_summary.json")["routes"][0]
    assert digest(BASE) == phase2["movie_sha256"]
    qd = load(OUT / "unguided_qd_summary.json")
    checkpoints = {k: load(LAB / f"{k}.json") for k in STAGES}
    by_stage = {k: row["work"] for k, row in checkpoints.items()}
    guided = Counter()
    for w in by_stage.values():
        guided.update(w)
    all_work = guided.copy()
    highlights = {}
    for mode in qd["modes"]:
        all_work.update(mode["work"])
        highlights[mode["mode"]] = {
            k: mode[k]
            for k in (
                "maps",
                "xy",
                "map_xy",
                "unique_states",
                "unique_hashes",
                "party_count",
                "bag_count",
                "badges",
                "hof_flag",
                "work",
                "rounds",
                "root_lengths",
                "max_ticks",
                "coarse_cells",
            )
        }
        highlights[mode["mode"]]["pyboy_replays"] = len(mode["discoveries"])
    checks = proof["checks"]
    proof.pop("reference_sha256")
    proof["boot_tcycles"] = [
        r["cycles"] for r in report["milestones"] if r["label"] in ("save-cut", "final")
    ]
    proof["boot_frames"] = [r["frame"] for r in report["batteries"]]
    proof["sram_sha256"] = [r["sha256"] for r in report["batteries"]]
    assert proof["milestones"] == len(report["milestones"]) == len(checks)
    proof.update(pyboy=report["pyboy"], rom_sha256=report["rom_sha256"])
    summary = dict(
        fps=FPS,
        units=(
            "One-based PyBoy ticks across both boots, seconds at 59.7275 fps."
            " A power cycle costs no ticks. The LCD can shorten a tick."
        ),
        goal=(
            "Fastest observed guided completion. Finish 16 ticks after the "
            "Hall script resets, matching Phase 2. last_sram_change is the "
            "final checksum write. last_input is the last non-neutral mask in"
            " this movie."
        ),
        phase1=dict(
            reloaded_bedroom=5165, saved_to_bedroom=5165 - t["reloaded_bedroom"]
        ),
        **comparison(t, phase2),
        shortest_save_cut=read("save_cut")[0]["total"],
        final_button_mask=next(
            r["mask"] for r in report["milestones"] if r["label"] == "last-input"
        ),
        verification=proof,
        route=observed,
        unguided=highlights,
        matched_budget=qd["matched_budget"],
        search=dict(
            lanes=LANES,
            guided=guided,
            work_by_stage=by_stage,
            stats_by_stage={k: row["stats"] for k, row in checkpoints.items()},
            including_unguided=all_work,
            total_ticks_with_setup=all_work["frames"] + all_work["setup_frames"],
            accounting=(
                "One completed evaluation per checkpoint. Counts all its "
                "proposals, including unsuccessful branches. Setup lane replays "
                "counted separately per boot. Excludes retries, interrupted "
                "commands, tests and verification."
            ),
        ),
    )
    save(ROUTE, load(PROOF / "movie.json"))
    assert digest(ROUTE) == proof["movie_sha256"]
    save(REPORT, report)
    SUMMARY.write_text(json.dumps(summary, indent=2) + "\n")
    print(
        json.dumps(
            {k: summary[k] for k in ("saved_frames", "segments", "search")}, indent=2
        )
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("step", choices=("prepare", "recheck", "parity", "publish"))
    args = parser.parse_args()
    if not __debug__:
        raise RuntimeError("Run with assertions enabled")
    if args.step == "recheck":
        prepare(True)
    else:
        globals()[args.step]()


if __name__ == "__main__":
    main()
