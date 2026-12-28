"""Build and independently audit uninterrupted CPU runs of the Hall of Fame ROM."""

from __future__ import annotations

import argparse
import hashlib
import json
import struct
import subprocess
from bisect import bisect_right
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import BinaryIO

from gbxcule.rl import haunted_sm83 as hw
from gbxcule.rl.haunted_verify import Cartridge, Probe, apply_bps, apply_ips, boot

from .anchors import GYMS
from .bench import SCORE, Trace, challenge, change
from .blood import instrument
from .campaign import inputs
from .hof import upgrade
from .link import compile_policy, verify_policy
from .policy import Policy, train

OUT = Path("target/haunted_hof")
ROM = OUT / "haunted_hof_red.gb"
RUNNER = OUT / "blood_sm83"
LIMIT = 4_400_000
MODES = ("clean", "fixed", "periodic")
# Extra single-window challenges added to the fixed schedule for Blood.
EXTRA = {"erika": 830000, "sabrina": 1350000, "road": 1641000}
FIXED = (
    635000,
    905000,
    1390000,
    1485000,
    1575000,
    1675000,
    1760000,
    1845000,
    1915000,
    1975000,
    2090000,
    2240000,
    2500000,
    2750000,
)
LEAGUE = ("Lorelei", "Bruno", "Agatha", "Lance", "Champion")
ROOMS = (245, 246, 247, 113, 120)
# Read by the *observer*, identical to runner.blood's detailed score row.
DETAIL = (
    *SCORE,
    0xD163,
    0xD197,
    *range(0xD19F, 0xD1A3),
    0xD7D8,
    0xD838,
    *range(0xD863, 0xD868),
    0xD728,
    0xD869,
    0xD7EE,
    0xD813,
    0xD530,
    0xD16B,
    *range(0xD188, 0xD18C),
    0xD16C,
)
# Source frame, decision, active M, key mask, expert, goal, badges, map, level,
# teams, followed by a 160 x 144 8-bit monochrome hardware frame.
SHOT = struct.Struct("<IIIBBBBBBB")


def pad(mode: str, frames: int = LIMIT) -> bytes:
    if mode not in MODES and mode not in EXTRA:
        raise ValueError(mode)
    keys = bytearray(inputs("cold", frames, mode != "clean", mode == "periodic"))
    if mode == "fixed" or mode in EXTRA:
        windows = FIXED + ((EXTRA[mode],) if mode in EXTRA else ())
        for frame in windows:
            if frame + 600 <= frames:
                keys[frame : frame + 600] = challenge(600)
    return bytes(keys)


def validate_rom(rom: bytes) -> None:
    assert len(rom) == 8 * 1024 * 1024
    assert rom[0x147:0x14A] == bytes([0x1B, 8, 4])
    assert rom[0x14D] == (-sum(rom[0x134:0x14D]) - 25) & 255
    total = sum(rom) - sum(rom[0x14E:0x150])
    assert int.from_bytes(rom[0x14E:0x150], "big") == total & 65535


def digest(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def release(policy: Policy, cart: Cartridge) -> dict:
    red, rom = Path("red.gb").read_bytes(), cart.build.rom
    validate_rom(rom)
    patches = {}
    for ext, make, apply in (
        ("bps", hw.bps_patch, apply_bps),
        ("ips", hw.ips_patch, apply_ips),
    ):
        path = cart.path.with_suffix("." + ext)
        path.write_bytes(make(red, cart.build))
        data = path.read_bytes()
        assert apply(red, data) == rom
        patches[ext] = dict(size=len(data), sha256=digest(data), identical=True)
    return dict(
        kind="release",
        rom_sha256=digest(rom),
        red_sha256=digest(red),
        banks=cart.build.banks_used,
        experts=len(policy.experts),
        pages=len(policy.pages),
        header=rom[0x14D],
        checksum=rom[0x14E:0x150].hex(),
        patch=patches,
        expert_names=list(policy.experts),
    )


class CampaignProbe(Probe):
    """Use the conformance probe's PCs. Copy telemetry only at decision/abort."""

    def __init__(self, game, cart: Cartridge, trace: Trace):
        super().__init__(game, cart, audit_memory=False)
        self.trace = trace
        self.frame = self.phase = self.expert = self.last_cost = 0
        self.scoring = True

    def check(self, event: str) -> None:
        g = self.g
        if event in ("joy", "idle"):
            self.entry = g._cycles()
            self.hook = event
            if event == "joy":
                self.physical = g.register_file.A | g.register_file.B
                if self.physical:
                    self.elapsed = 0
        elif event in ("capture", "work"):
            self.start = g._cycles()
        elif event == "leave" and self.start is not None:
            self.elapsed += (g._cycles() - self.start) // 4
            self.start = None
        elif event == "restore":
            joy = self.hook == "joy"
            self.outer += (g._cycles() - self.entry) // 4 + (20 if joy else 25)
            m = g.memory
            if not joy or (
                not self.physical and m[4, hw.DECISIONS] == self.count & 255
            ):
                return
            data = bytes(m[4, hw.MAGIC : hw.OBS + 138])
            if self.scoring:
                self.trace.add(
                    self.frame,
                    data,
                    m[0xFFF8],
                    self.physical,
                    bytes(m[i] for i in DETAIL),
                )
                if not self.physical:
                    self.trace.active.append(self.elapsed)
                    self.trace.full.append(self.outer)
            if not self.physical:
                self.count += 1
                self.last_cost = self.elapsed
                self.phase, self.expert = data[32], data[4]
            self.outer = self.elapsed = 0

    def shot(self, out: BinaryIO, buttons: int) -> None:
        m = self.g.memory
        out.write(
            SHOT.pack(
                self.frame,
                self.count,
                self.last_cost,
                buttons,
                self.expert,
                self.phase,
                m[0xD356],
                m[0xD35E],
                m[0xD18C],
                m[0xD5A2],
            )
        )
        out.write(self.g.screen.ndarray[:, :, 0].tobytes())


def pyboy(cart: Cartridge, keys: bytes, fill: str, film: BinaryIO | None = None):
    game = boot(cart.build.rom, fill)
    trace = Trace("pyboy")
    events = []
    try:
        probe = CampaignProbe(game, cart, trace)
        m = game.memory
        old = flags = teams = 0
        close = 600
        ceremony_end = None
        wins = 0
        for frame, mask in enumerate(keys):
            if old != mask:
                change(game, old, mask)
                old = mask
                close = max(close, frame + 90)
            probe.frame = frame
            if flags == 255 and film is not None and m[0xD35E] in ROOMS:
                j = ROOMS.index(m[0xD35E])
                if m[0xD863 + j] & 2 and wins <= j:
                    close = frame + 180
                    wins = j + 1
                elif j == 0 and not m[0xD863] & 2:
                    wins = 0
            render = film is not None and (
                frame % 180 == 0
                or (frame <= close and frame % 4 == 0)
                or (bool(mask) and frame % 2 == 0)
                or (flags == 255 and m[0xD35E] == 118 and not teams)
                or (bool(teams) and frame % 3 == 0)
            )
            if not game.tick(1, render, False):
                raise RuntimeError(f"PyBoy stopped at frame {frame}")
            if probe.error:
                raise probe.error
            if probe.scoring and (m[0xD356] != flags or m[0xD5A2] != teams):
                flags, teams = m[0xD356], m[0xD5A2]
                events.append((frame, flags, teams))
                close = frame + 300
                print("PyBoy", fill, frame, flags, teams, flush=True)
            if render and film is not None:
                probe.shot(film, mask)
            if flags == 255 and teams == 1:
                if film is None:
                    break
                if ceremony_end is None:
                    # Film the induction screens after the first save. Exclude
                    # this epilogue from the measured campaign on both CPUs.
                    probe.scoring = False
                    ceremony_end = frame + 1800
                if frame == ceremony_end:
                    break
    finally:
        game.stop(save=False)
    return trace, events


def blood(cart: Cartridge, keys: bytes, fill: str, base: Path):
    keys_path, transcript = base.with_suffix(".keys"), base.with_suffix(".out")
    keys_path.write_bytes(keys)
    with transcript.open("wb") as out:
        subprocess.run(
            [RUNNER, cart.path, keys_path, "cold", fill], stdout=out, check=True
        )
    return parse_blood(transcript)


def parse_blood(transcript: Path):
    trace = Trace("blood_sm83")
    events = []
    with transcript.open() as src:
        for line in src:
            if line.startswith("!"):
                events.append(tuple(map(int, line.split()[1:])))
                continue
            frame, mask, joy, active, full, score, data = line.split()
            trace.add(
                int(frame),
                bytes.fromhex(data),
                int(joy),
                int(mask),
                bytes.fromhex(score),
            )
            if int(mask) == 0:
                trace.active.append(int(active))
                trace.full.append(int(full))
    return trace, events


def progression(trace: Trace, events: list[tuple[int, int, int]]) -> dict:
    """Exact badge and Hall frames. Other milestones sample decisions."""
    badges = {}
    milestones = {}
    league = {}
    attempts = 0
    stages = {}
    prev = -1
    hall = None
    for frame, flags, teams in events:
        if flags == 255 and teams == 1:
            hall = frame
        for i, name in enumerate(GYMS):
            if flags & (1 << i):
                badges.setdefault(name, frame)
    for name, frame in badges.items():
        n = bisect_right(trace.frames, frame)
        stages[name] = dict(
            decisions=n, mean_active_m=round(sum(trace.active[:n]) / n, 2)
        )
    items = {
        74: "lift_key",
        72: "silph_scope",
        73: "poke_flute",
        64: "gold_teeth",
        198: "hm03",
        199: "hm04",
        48: "card_key",
        43: "secret_key",
        16: "full_restore",
    }
    for frame, row in zip(trace.frames, trace.scores, strict=True):
        area = row[0]
        for item in row[11 : 11 + min(row[10], 20)]:
            if item in items:
                milestones.setdefault(items[item], frame)
        if row[35] >= 2 and row[36] == 2:
            milestones.setdefault("kangaskhan", frame)
            if {57, 70}.issubset(row[37:41]):
                milestones.setdefault("strength_and_surf", frame)
        if row[3] == 255:
            if area in (108, 194, 198):
                milestones.setdefault("victory_road", frame)
            if area == 174:
                milestones.setdefault("indigo_center", frame)
                if row[54:58] == bytes((30, 25, 10, 10)) and row[9] + 256 * row[58] > 0:
                    milestones.setdefault("restored_pp", frame)
            if area == ROOMS[0] and area != prev:
                attempts += 1
                league = {}
            if area in ROOMS:
                j = ROOMS.index(area)
                if row[43 + j] & 2:
                    league.setdefault(LEAGUE[j], frame)
        prev = area
    last = trace.scores[-1]
    return dict(
        badge_frames=badges,
        through_badge=stages,
        hall_frame=hall,
        milestones=milestones,
        league=league,
        league_attempts=attempts,
        final_map=last[0],
        final_level=last[8],
        final_mask=last[3],
        teams=events[-1][2] if events else 0,
    )


def takeovers(trace: Trace) -> list[dict]:
    """Report the first live decision following each uninterrupted human hold."""
    holds = []
    masks = iter(trace.physical)
    run = []
    j = 0
    for data, _ in trace.records:
        if data[2] == hw.HUMAN:
            run.append(next(masks))
            continue
        if run:
            assert data[256 + 135] == 1
            holds.append(
                dict(
                    resumed=trace.frames[j],
                    map=trace.scores[j][0],
                    phase=data[32],
                    polls=len(run),
                    buttons=sorted(set(run)),
                )
            )
            run = []
        j += 1
    assert not run and next(masks, None) is None
    return holds


def report(
    policy: Policy, cart: Cartridge, mode: str, fill: str, trace: Trace, events
) -> dict:
    verify_policy(policy, trace.records)
    info = trace.report(cart)
    info.update(progression(trace, events))
    keys = pad(mode)
    holds = takeovers(trace)
    assert len(holds) == info["hijacks"]
    if mode != "clean":
        assert info["select_polls"] > 0 and info["chord_polls"] > 0
    else:
        assert not holds
    info.update(
        kind="cold",
        mode=mode,
        sram=fill,
        holds=holds,
        input_sha256=digest(keys),
        limit=len(keys),
        parity=True,
    )
    info["success"] = (
        info["hall_frame"] is not None
        and info["teams"] == 1
        and info["final_mask"] == 255
        and info["final_map"] == 118
        and list(info["badge_frames"]) == list(GYMS)
        and list(info["league"]) == list(LEAGUE)
        and info["active_m"]["mean"] < 100_000
        and {
            "lift_key",
            "silph_scope",
            "poke_flute",
            "gold_teeth",
            "hm03",
            "hm04",
            "kangaskhan",
            "strength_and_surf",
            "card_key",
            "secret_key",
            "victory_road",
            "indigo_center",
            "restored_pp",
            "full_restore",
        }
        <= info["milestones"].keys()
    )
    return info


def trial(policy: Policy, cart: Cartridge, backend: str, mode: str, fill: str) -> dict:
    base = OUT / f"{backend}-{mode}-{fill}"
    keys = pad(mode)
    if backend == "blood":
        trace, events = blood(cart, keys, fill, base)
    elif mode == "periodic" and fill == "00":
        with base.with_suffix(".frames").open("wb") as film:
            trace, events = pyboy(cart, keys, fill, film)
    else:
        trace, events = pyboy(cart, keys, fill)
    return report(policy, cart, mode, fill, trace, events)


def save(row: dict) -> None:
    name = (
        "release"
        if row["kind"] == "release"
        else (f"{row['backend']}-{row['mode']}-{row['sram']}")
    )
    (OUT / (name + ".json")).write_text(json.dumps(row, indent=2) + "\n")
    print(name, row.get("badge_frames"), row.get("hall_frame"), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--backend", choices=("all", "build", "pyboy", "blood"), default="all"
    )
    parser.add_argument("--mode", choices=(*MODES, *EXTRA), action="append")
    parser.add_argument("--fill", choices=("00", "ff"), action="append")
    parser.add_argument("--jobs", type=int, default=4)
    args = parser.parse_args()
    policy = upgrade(train())
    cart = compile_policy(policy, ROM)
    save(release(policy, cart))
    if args.backend == "build":
        return
    if args.backend in ("all", "blood"):
        instrument(cart.build.symbols, RUNNER)
    results = []
    with ProcessPoolExecutor(args.jobs) as pool:
        tasks = [
            pool.submit(trial, policy, cart, backend, mode, fill)
            for backend in (
                ("pyboy", "blood") if args.backend == "all" else (args.backend,)
            )
            for mode in (args.mode or MODES)
            for fill in (args.fill or ("00", "ff"))
        ]
        for task in as_completed(tasks):
            row = task.result()
            save(row)
            results.append(row["success"])
    if not all(results):
        raise SystemExit("One or more campaigns failed. Inspect the saved reports.")


if __name__ == "__main__":
    main()
