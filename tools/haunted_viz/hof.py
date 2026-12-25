"""Join the release ledger to observer-side SM83 telemetry. No policy execution."""

from __future__ import annotations

import hashlib
import json
import subprocess
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from tools.haunted_viz.traces import Track

HOF = Path("target/haunted_hof")
LEDGER = Path("tools/haunted_arch/measurements_hof.jsonl")
WAVE = Path("tools/haunted_wave1")
W2 = Path("tools/haunted_arch/measurements.jsonl")
BADGES = (
    "Boulder",
    "Cascade",
    "Thunder",
    "Rainbow",
    "Soul",
    "Marsh",
    "Volcano",
    "Earth",
)
GYMS = (2, 3, 5, 6, 7, 10, 8, 1)
PERIODIC = "blood_sm83-periodic-00"
EVENTS = {
    "pickup": "Oak’s Parcel",
    "delivery": "Parcel delivered",
    "lift_key": "Lift Key",
    "silph_scope": "Silph Scope",
    "poke_flute": "Poké Flute",
    "gold_teeth": "Gold Teeth",
    "hm03": "HM03",
    "hm04": "HM04",
    "kangaskhan": "Kangaskhan",
    "strength_and_surf": "Strength & Surf",
    "card_key": "Card Key",
    "secret_key": "Secret Key",
    "victory_road": "Victory Road",
    "indigo_center": "Indigo Center",
    "restored_pp": "PP restored",
    "full_restore": "Full Restore",
}


def run_id(row: dict) -> str:
    return f"{row['backend']}-{row['mode']}-{row['sram']}"


def release() -> tuple[dict, list[dict], dict]:
    rows = [json.loads(line) for line in LEDGER.read_text().splitlines()]
    (manifest,) = [r for r in rows if r["kind"] == "release"]
    (movie,) = [r for r in rows if r["kind"] == "video"]
    boots = [r for r in rows if r["kind"] == "cold"]
    expected = {
        f"{cpu}-{mode}-{fill}"
        for cpu in ("pyboy", "blood_sm83")
        for mode in ("clean", "fixed", "periodic")
        for fill in ("00", "ff")
    } | {f"blood_sm83-{extra}-00" for extra in ("erika", "sabrina", "road")}
    if len(boots) != len(expected) or {run_id(r) for r in boots} != expected:
        raise ValueError("Incomplete or duplicate release matrix")
    if any(r["rom_sha256"] != manifest["rom_sha256"] for r in [*boots, movie]):
        raise ValueError("Mixed ROM hashes in release evidence")
    for r in boots:
        if not (
            r["parity"]
            and r["success"]
            and r["banks"] == manifest["banks"]
            and r["decisions"] == sum(r["routes"])
            and len(r["routes"]) == manifest["experts"]
            and len(r["holds"]) == r["hijacks"]
            and r["teams"] == 1
            and r["final_mask"] == 255
            and r["final_map"] == 118
            and len(r["badge_frames"]) == len(BADGES)
            and len(r["league"]) == 5
        ):
            raise ValueError(f"Invalid release result {run_id(r)}")
    return manifest, boots, movie


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def layout(root: Path, manifest: dict) -> dict:
    """Read the real bank occupancy and the goal jump table in driver bank $40."""
    path = root / "haunted_hof_red.gb"
    red = Path("red.gb")
    if digest(path) != manifest["rom_sha256"] or digest(red) != manifest["red_sha256"]:
        raise ValueError("Expected the release image and clean US Red")
    rom = np.fromfile(path, np.uint8).reshape(512, 16384)
    base = np.fromfile(red, np.uint8).reshape(64, 16384)
    entries = rom[64, 0x3000:0x3400].view("<u2").reshape(256, 2)
    goals = {str(b): i for i, (b, addr) in enumerate(entries) if addr == 0x4000}
    used = manifest["banks"]
    if (
        len(goals) != manifest["pages"]
        or sorted(map(int, goals)) != list(range(64 + used - len(goals), 64 + used))
        or np.flatnonzero(rom[64:].any(axis=1)).tolist() != list(range(used))
    ):
        raise ValueError("Release jump table or bank allocation mismatch")
    return dict(
        used=used,
        goals=goals,
        nonzero=np.count_nonzero(rom, axis=1).tolist(),
        changed=np.count_nonzero(rom[:64] != base, axis=1).tolist(),
    )


@dataclass
class Campaign:
    manifest: dict
    run: dict
    track: Track
    marks: dict[str, int]
    decisions: np.ndarray
    expert: np.ndarray
    level: np.ndarray
    active: np.ndarray
    windows: list[list[list[int]]]
    observations: list[str]


def campaign(root: Path) -> Campaign:
    """Recover all physical polls and commits, including the counter wraps.

    The campaign writes a line at each commit or intercepted poll, with score
    bytes in bench.SCORE order, followed by the driver's private SRAM snapshot.
    Only the observer uses WRAM. Check both exact flag events and interval sums.
    """
    manifest, boots, _ = release()
    run = next(b for b in boots if run_id(b) == PERIODIC)
    path = root / "evidence/blood-periodic-00.out.zst"
    command = (
        ["zstd", "-dc", str(path)]
        if path.exists()
        else ["cat", str(root / "blood-periodic-00.out")]
    )
    if digest(root / "haunted_hof_red.gb") != manifest["rom_sha256"]:
        raise ValueError("Wrong release ROM")
    points = []
    windows = []
    observations = []
    events = []
    parcel = {}
    previous = None
    held = commits = full_sum = 0
    with subprocess.Popen(command, stdout=subprocess.PIPE) as proc:
        assert proc.stdout
        for line in proc.stdout:
            if line.startswith(b"!"):
                events.append(tuple(map(int, line.split()[1:])))
                continue
            *numbers, score_hex, data_hex = line.split()
            f, mask, joy, active, full = map(int, numbers)
            score = bytes.fromhex(score_hex.decode())
            data = bytes.fromhex(data_hex.decode())
            area, x, y = score[:3]
            if not mask:
                commits += 1
                full_sum += full
                items = score[11 : 11 + min(score[10], 20)]
                if area == 42 and score[5] == 2 and 70 in items:
                    parcel.setdefault("pickup", f)
                if area == 40 and score[5] == 3 and 70 not in items:
                    parcel.setdefault("delivery", f)
            elif joy != mask & ~4:
                raise ValueError(f"Incorrect SELECT pass-through at frame {f}")
            if int.from_bytes(data[6:8], "little") != commits & 65535:
                raise ValueError(f"Decision discontinuity at frame {f}")
            # A window includes its two bounding commits, even if the game
            # skips a display frame between the final poll and publication.
            sample = [f, mask, joy, active, full, commits, data[4], data[391]]
            if mask and not held:
                if previous is None:
                    raise ValueError("Missing decision before takeover")
                windows.append([previous])
            if held and not mask:
                observations.append(data[256:394].hex())
            if mask or held:
                windows[-1].append(sample)
            held = mask
            previous = sample
            points.append((f, area, x, y, mask, commits, data[4], score[8], active))
        if proc.wait():
            raise ValueError("Could not read Blood periodic transcript")
    time, maps, x, y, masks, decisions, experts, level, cycles = np.array(points).T
    auto = masks == 0
    flags = [(f, (2 << i) - 1, 0) for i, f in enumerate(run["badge_frames"].values())]
    if (
        events != [*flags, (run["hall_frame"], 255, 1)]
        or len(parcel) != 2
        or commits != run["decisions"]
        or cycles[auto].sum() != run["active_m"]["total"]
        or full_sum != run["full_m"]["total"]
        or np.bincount(experts[auto], minlength=manifest["experts"]).tolist()
        != run["routes"]
        or len(windows) != run["hijacks"]
        or np.any(np.diff(time) < 0)
    ):
        raise ValueError("Transcript disagrees with the release row")
    for window, hold in zip(windows, run["holds"], strict=True):
        if (
            window[-1][0] != hold["resumed"]
            or not window[-1][-1]
            or len(window) - 2 != hold["polls"]
            or sorted({p[1] for p in window[1:-1]}) != hold["buttons"]
        ):
            raise ValueError("Hold or release mismatch")
    first = {}
    for i in np.flatnonzero(np.diff(maps)) + 1:
        first.setdefault(int(maps[i]), int(time[i]))
    # Before the bedroom the uninitialized map byte is zero (Pallet).
    maps[: np.searchsorted(time, first[38])] = -1
    track = Track("Blood SM83", 0, time, maps, x, y, np.where(masks & 4, 2, masks != 0))
    marks = {
        **{EVENTS[k]: f for k, f in {**parcel, **run["milestones"]}.items()},
        **run["badge_frames"],
        **run["league"],
        "Hall of Fame": run["hall_frame"],
        "Viridian Forest": first[51],
        "Mt. Moon": first[59],
        "Route 25": first[36],
        "S.S. Anne": first[95],
        "Rock Tunnel": first[82],
        "Rocket Hideout": first[199],
        "Pokémon Tower": first[142],
        "Safari Zone": first[220],
        "Silph Co.": first[181],
        "Pokémon Mansion": first[165],
        "Indigo Plateau": first[9],
    }
    marks = dict(sorted(marks.items(), key=lambda p: p[1]))
    return Campaign(
        manifest,
        run,
        track,
        marks,
        decisions,
        experts,
        level,
        cycles,
        windows,
        observations,
    )


def totals(boots: list[dict]) -> dict:
    decisions = sum(r["decisions"] for r in boots)
    return dict(
        decisions=decisions,
        parity=sum(r["decisions"] for r in boots if r["parity"]),
        passed=sum(r["success"] for r in boots),
        guarded=Counter(r["backend"] for r in boots)["blood_sm83"],
        active=sum(r["active_m"]["total"] for r in boots) / decisions,
        full=sum(r["full_m"]["total"] for r in boots) / decisions,
        holds=sum(r["hijacks"] for r in boots),
        resumed=sum(len(r["holds"]) for r in boots),
    )
