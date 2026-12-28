"""Re-run the compiled cartridge with fixed physical inputs and no saved data.

No host inference during emulation. Check the post-run decision records against
the independent reference, including the complete recurrent state on each poll.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
from collections.abc import Iterator, Sequence
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
from pyboy import PyBoy

from gbxcule.core.cartridge import parse_cartridge_header
from gbxcule.rl import haunted_sm83 as hw
from gbxcule.rl.haunted_spec import ACTION_MASKS, load_checkpoint
from gbxcule.rl.haunted_verify import (
    Cartridge,
    Probe,
    apply_bps,
    apply_ips,
    boot,
    verify,
    word,
)

from . import BUTTONS, DOWN, LEFT, RIGHT, ROOT, START, UP, A

ROM = Path("target/haunted_coldboot_red.gb")
PROOF = ROOT / "proof"
LIMIT = 38000
FILLS = ("00", "ff", "random")

# Frame, physical button, duration. The original timings of these runs differ
# after encountering wild Pokémon. No conditions or assistance at playback.
INTRO = (
    (740, DOWN, 10),
    (750, A, 47),  # enter Options
    (3815, LEFT, 37),
    (3852, START, 45),  # bedroom
    (4685, LEFT, 48),
    (4733, START, 41),  # Pallet
    (8028, DOWN, 48),
    (8076, START, 44),  # step away from the starters
)
TAKEOVERS = {
    "pyboy": INTRO
    + (
        (15893, UP, 60),  # walk back inside Oak's Lab
        (16630, RIGHT, 48),
        (16678, START, 47),  # Route 1
        (24432, UP, 24),
        (24456, START, 51),  # Viridian Mart
        (25720, UP, 38),
        (25758, START, 43),  # southbound
    ),
    "blood": tuple((f - 64, k, d) for f, k, d in INTRO)
    + (
        (15411, UP, 60),
        (16150, RIGHT, 48),
        (16198, START, 47),
        (22294, UP, 25),
        (22319, START, 42),
        (23720, UP, 38),
        (23758, START, 43),
    ),
}


def load_cart(checkpoint: Path = Path("tests/fixtures/haunted_coldboot")) -> Cartridge:
    cfg, t = load_checkpoint(checkpoint)
    red = Path("red.gb").read_bytes()
    build = hw.compile_rom(red, cfg, t, sampling_scale=0.17, seed=2, capture_frame=20)
    rom = ROM.read_bytes()
    assert build.rom == rom
    assert parse_cartridge_header(rom).ram_byte_length == hw.SRAM_SIZE
    assert rom[0x147:0x14A] == bytes([27, 8, 4])
    assert (sum(rom[0x134:0x14E]) + 25) % 256 == 0
    assert sum(rom[:0x14E] + rom[0x150:]) % 65536 == int.from_bytes(
        rom[0x14E:0x150], "big"
    )
    assert apply_bps(red, ROM.with_suffix(".bps").read_bytes()) == rom
    assert apply_ips(red, ROM.with_suffix(".ips").read_bytes()) == rom
    return Cartridge(cfg, t, build, ROM, 0.17, 2)


def inputs(backend: str, sabotage: bool) -> bytes:
    keys = bytearray(LIMIT)
    if sabotage:
        for f, k, d in TAKEOVERS[backend]:
            assert not any(keys[f : f + d])
            keys[f : f + d] = bytes([k]) * d
    return bytes(keys)


@dataclass
class Progress:
    """External score only. WRAM never participates in choosing a button."""

    milestones: dict[str, int] = field(default_factory=dict)
    maps: list[int] = field(default_factory=list)
    wild: int = 0
    last_battle: int = 0
    level: int = 0
    last_map: int = -1

    def update(self, f: int, w: Sequence[int]) -> bool:
        # w is D057:D74F. A blank game already reports map zero in the intro.
        k = w[0xD35E - 0xD057]
        battle = w[0]
        oak = w[-4]
        parcel = w[-1]
        bag = w[0xD31D - 0xD057 : 0xD346 - 0xD057]
        held = 0x46 in bag[1 : 1 + 2 * min(20, bag[0]) : 2]
        marks = self.milestones
        if k != self.last_map and (self.maps or k == 38):
            self.maps.append(k)
            self.last_map = k
        if k == 37:
            marks.setdefault("house", f)
        if k == 0 and "house" in marks:
            marks.setdefault("pallet", f)
        if k == 40 and oak & 128:
            marks.setdefault("lab", f)
        if k == 40 and w[0xD163 - 0xD057] == 1:
            marks.setdefault("starter", f)
        if k == 40 and battle == 2:
            marks.setdefault("rival", f)
        if k == 40 and oak & 8 and "rival" in marks and "rival_end" not in marks:
            self.level = w[0xD18C - 0xD057]
            marks["rival_end"] = f
        if battle == 1 and self.last_battle != 1:
            self.wild += 1
        self.last_battle = battle
        if k == 12:
            marks.setdefault("return" if "pickup" in marks else "route", f)
        if k == 1:
            marks.setdefault("city", f)
        if k == 42:
            marks.setdefault("mart", f)
        if k == 42 and parcel == 2 and held:
            marks.setdefault("pickup", f)
        if k == 40 and "return" in marks:
            marks.setdefault("back_in_lab", f)
            if parcel == 3 and not held and oak & 32:
                marks["delivered"] = f
                return True
        return False


def summarize(
    cart: Cartridge,
    rows: list[tuple[bytes, int]],
    progress: Progress,
    actions: bytes,
    path: Path,
) -> dict[str, Any]:
    marks = progress.milestones
    order = (
        "house",
        "pallet",
        "lab",
        "starter",
        "rival",
        "rival_end",
        "route",
        "city",
        "mart",
        "pickup",
        "return",
        "back_in_lab",
        "delivered",
    )
    assert all(k in marks for k in order), marks
    assert all(marks[a] < marks[b] for a, b in zip(order[:-1], order[1:], strict=True))
    assert progress.level >= 6, "Rival battle did not award a level"
    assert progress.maps[0] == 38
    n = verify(cart, iter(rows), minimum=800)
    commits = []
    last = 0
    for data, _ in rows:
        d = word(data, hw.DECISIONS)
        if d != last:
            commits.append(data)
            last = d
    assert last == len(commits) == n
    bursts = word(commits[-1], hw.SABOTAGES)
    clean = not any(actions)
    assert bursts == (0 if clean else 8)
    assert sum(d[0x100 + 135] for d in commits) == bursts
    assert any(
        d[0x101:0x105] == bytes.fromhex("84939284") and d[3] == 2 for d in commits
    ) == (not clean)
    if not clean:
        assert progress.maps.count(40) >= 3
    # Keep all polls for independent offline integer replay. Exclude padding
    # and scratch (which retain the original SRAM fill) from the decision hash.
    telemetry = np.frombuffer(b"".join(row for row, _ in rows), np.uint8).reshape(
        -1, hw.TELEMETRY_SIZE
    )
    np.savez_compressed(
        path.with_suffix(".npz"),
        telemetry=telemetry,
        buttons=np.array([key for _, key in rows], np.uint8),
    )
    digest = hashlib.sha256()
    for d in commits:
        digest.update(d[:15] + d[32 : 32 + cart.cfg.d_model] + d[160:178] + d[256:])
    return dict(
        frames=marks["delivered"] + 1,
        milestones=marks,
        maps=progress.maps,
        rival_level=progress.level,
        wild_battles=progress.wild,
        parcel_flags=3,
        bag_contains_parcel=False,
        decisions=n,
        exact_decisions=n,
        bursts=bursts,
        human_frames=sum(map(bool, actions)),
        expert_counts=np.bincount([d[4] for d in commits]).tolist(),
        mean_div_estimate=float(np.mean([word(d, hw.TICKS) * 64 for d in commits])),
        decisions_sha256=digest.hexdigest(),
        pokedex=True,
    )


def blood(cart: Cartridge, actions: bytes, fill: str, path: Path):
    cmd = [
        "target/gbxcule",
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
        str(len(actions)),
        "--frames-per-step",
        "1",
        "--inputs",
        str(path),
        "--cart-region",
        "8000:818a",
        "--mem-region",
        "c000:c001",
        "--wram-region",
        "d057:d74f",
    ]
    trace = json.loads(subprocess.check_output(cmd))
    rows = []
    progress = Progress()
    for f, (row,) in enumerate(trace["steps"]):
        assert not row["trap"]
        data = bytes.fromhex(row["cart_hex"])
        if data[:2] == b"H1":
            button = row["joy_input"]
            if actions[f]:
                assert data[2] == hw.HUMAN and button == ACTION_MASKS[actions[f]]
            rows.append((data, button))
        if progress.update(f, bytes.fromhex(row["wram_hex"])):
            break
    return summarize(cart, rows, progress, actions, path)


def play(g: PyBoy, actions: bytes, record: bool = False) -> Iterator[tuple[int, int]]:
    """The complete host input loop. No access to game state or telemetry."""
    last = 0
    for f, key in enumerate(actions):
        if key != last:
            if last:
                g.button_release(BUTTONS[last])
            if key:
                g.button_press(BUTTONS[key])
            last = key
        if not g.tick(1, record, False):
            raise RuntimeError("PyBoy stopped")
        yield f, key


def pyboy(cart: Cartridge, actions: bytes, fill: str, record: bool, path: Path):
    g = boot(cart.path.read_bytes(), fill)
    probe = Probe(g, cart)
    progress = Progress()
    frames = []
    pixels = (PROOF / "screen.gray").open("wb") if record else None
    try:
        for f, key in play(g, actions, record):
            if probe.error is not None:
                raise probe.error
            done = progress.update(f, g.memory[0xD057:0xD74F])
            if pixels and (f % 2 == 0 or done):
                pixels.write(g.screen.ndarray[:, :, 0].tobytes())
                data = (
                    probe.records[-1][0] if probe.records else bytes(hw.TELEMETRY_SIZE)
                )
                frames.append(
                    (
                        f,
                        key,
                        probe.count,
                        data[3],
                        data[4],
                        word(data, hw.SABOTAGES),
                        probe.full_costs[-1] if probe.full_costs else 0,
                        g.memory[0xD35E],
                        g.memory[0xD057],
                    )
                )
            if done:
                break
    finally:
        if pixels:
            pixels.close()
        g.stop(save=False)
    result = summarize(cart, probe.records, progress, actions, path)
    assert probe.captures >= probe.count
    assert len(probe.releases) == result["bursts"]
    assert max(probe.full_costs) < 120000
    result.update(
        memory_and_register_checks=probe.slices,
        exact_ppu_captures=probe.captures,
        active_mean_mcycles=float(np.mean(probe.costs)),
        full_mean_mcycles=float(np.mean(probe.full_costs)),
        full_min_mcycles=min(probe.full_costs),
        full_max_mcycles=max(probe.full_costs),
        release_polls=probe.releases,
    )
    if record:
        np.save(PROOF / "frames.npy", np.array(frames, dtype=np.int32))
        result["screen_frames"] = len(frames)
        with (PROOF / "screen.gray").open("rb") as stream:
            result["screen_sha256"] = hashlib.file_digest(stream, "sha256").hexdigest()
        result["frames_sha256"] = hashlib.sha256(
            (PROOF / "frames.npy").read_bytes()
        ).hexdigest()
    return result


def run_case(case: tuple[Path, str, str, bool, bool]) -> dict[str, Any]:
    checkpoint, backend, fill, sabotage, record = case
    cart = load_cart(checkpoint)
    name = f"{backend}-{fill}-{'sabotage' if sabotage else 'clean'}"
    path = PROOF / f"{name}.bin"
    actions = inputs(backend, sabotage)
    path.write_bytes(actions)
    report = (
        blood(cart, actions, fill, path)
        if backend == "blood"
        else pyboy(cart, actions, fill, record, path)
    )
    report.update(
        backend=backend,
        fill=fill,
        rom_sha256=hashlib.sha256(cart.build.rom).hexdigest(),
        inputs_sha256=hashlib.sha256(actions).hexdigest(),
        takeovers=TAKEOVERS[backend] if sabotage else (),
    )
    (PROOF / f"{name}.json").write_text(json.dumps(report, indent=2) + "\n")
    print(
        name, report["frames"], report["exact_decisions"], "exact decisions", flush=True
    )
    return report


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--checkpoint", type=Path, default=Path("tests/fixtures/haunted_coldboot")
    )
    mode = p.add_mutually_exclusive_group(required=True)
    mode.add_argument(
        "--matrix",
        action="store_true",
        help="run all 12 cases, recording PyBoy ff sabotage",
    )
    mode.add_argument("--backend", choices=("pyboy", "blood"))
    p.add_argument("--jobs", type=int, default=3)
    p.add_argument("--fill", choices=FILLS)
    p.add_argument("--sabotage", action="store_true")
    p.add_argument("--record", action="store_true")
    a = p.parse_args()
    if not __debug__:
        p.error("assertions required")
    PROOF.mkdir(exist_ok=True, parents=True)
    if not a.matrix:
        if not a.fill:
            p.error("select --fill for an individual case")
        if a.record and (a.backend != "pyboy" or a.fill != "ff" or not a.sabotage):
            p.error("record the PyBoy ff sabotage case")
        run_case((a.checkpoint, a.backend, a.fill, a.sabotage, a.record))
        return
    if a.fill or a.sabotage or a.record:
        p.error("--matrix already includes all fills, overrides and recording")
    cases = [
        (
            a.checkpoint,
            backend,
            fill,
            sabotage,
            backend == "pyboy" and fill == "ff" and sabotage,
        )
        for backend in ("pyboy", "blood")
        for sabotage in (True, False)
        for fill in FILLS
    ]
    with ProcessPoolExecutor(a.jobs) as pool:
        reports = list(pool.map(run_case, cases))
    for i in range(0, len(reports), len(FILLS)):
        assert len({r["decisions_sha256"] for r in reports[i : i + len(FILLS)]}) == 1
    summary = dict(
        rom_sha256=reports[0]["rom_sha256"],
        cases=len(reports),
        exact_decisions=sum(r["exact_decisions"] for r in reports),
        reports=reports,
    )
    (ROOT / "metrics.json").write_text(json.dumps(summary, indent=2) + "\n")


if __name__ == "__main__":
    main()
