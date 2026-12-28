"""Record independent cold boots. Controller schedules are fixed before boot."""

from __future__ import annotations

import base64
import hashlib
import io
import json
import random
import time
from collections.abc import Iterator
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image
from pyboy import PyBoy

from gbxcule.rl import haunted_sm83 as hw
from gbxcule.rl.haunted_spec import ACTION_MASKS, extract_obs, load_checkpoint
from gbxcule.rl.haunted_verify import Cartridge, Probe, boot, verify, word
from tools.haunted_coldboot.verify import TAKEOVERS, Progress
from tools.haunted_viz import CHECKPOINT, OUT

KEYS = ("a", "b", "select", "start", "right", "left", "up", "down")
SELECT = hw.SELECT_MASK


def compile_cart(
    checkpoint: Path = CHECKPOINT,
    *,
    seed: int = 2,
    sampling_scale: float | None = 0.17,
    capture_frame: int = 20,
    rom: Path | None = None,
) -> Cartridge:
    """Reproduce the symbols for the supplied binary before installing probes."""
    cfg, weights = load_checkpoint(checkpoint)
    build = hw.compile_rom(
        Path("red.gb").read_bytes(),
        cfg,
        weights,
        sampling_scale=sampling_scale,
        seed=seed,
        capture_frame=capture_frame,
    )
    if rom and rom.read_bytes() != build.rom:
        raise ValueError("ROM differs from checkpoint and compiler options")
    return Cartridge(cfg, weights, build, OUT / "haunted.gb", sampling_scale, seed)


def schedule(seed: int, frames: int) -> bytes:
    """Jitter eight bursts as units. Add SELECT, including a neutral hold."""
    rng = random.Random(seed)
    keys = bytearray(frames)
    end = -1
    burst = -1
    offset = 0
    for start, action, duration in TAKEOVERS["pyboy"]:
        if start != end:
            offset = rng.randint(-12, 12)
            burst += 1
        end = start + duration
        mask = ACTION_MASKS[action]
        # Each cartridge faces a different manual route and button pattern.
        if burst in (1, 2, 3) and action in (5, 6):
            mask = (0x10, 0x20, 0x80, 0x40)[(seed + burst) % 4]
        if burst == 5 and seed % 4 == 1 and action == 7:
            mask = 0x20
        if (burst + seed) % 3 == 0 or burst == 2 and seed % 2:
            mask |= SELECT
        for f in range(start + offset, min(frames, end + offset)):
            if action == 3 and seed % 3 == 1:
                keys[f] = (8, 2, 1, 2)[((f - start - offset) // 10) % 4] | (
                    mask & SELECT
                )
            else:
                keys[f] = mask
        if mask & SELECT and action == 3:
            for f in range(end + offset, min(frames, end + offset + 12 + seed % 37)):
                keys[f] = SELECT
    return bytes(keys)


def play(game: PyBoy, keys: bytes) -> Iterator[tuple[int, int]]:
    last = 0
    for f, mask in enumerate(keys):
        if last != mask:
            for i, key in enumerate(KEYS):
                if (last ^ mask) & (1 << i):
                    (game.button_press if mask & (1 << i) else game.button_release)(key)
            last = mask
        if not game.tick(1, True, False):
            raise RuntimeError(f"PyBoy stopped at frame {f}")
        yield f, mask


# The film is a curated demonstration, selected after a timing pilot on seeds
# 0..31. Use the independent 32-schedule stress test to discuss robustness.
SEEDS = (3, 1, 2, 6, 7, 8, 9, 10, 11, 13, 15, 18, 20, 21, 23, 24)


class Recorder(Probe):
    """Collect per-frame slices alongside the verifier's register and bus checks."""

    def __init__(self, game: PyBoy, cart: Cartridge, illustrate: bool):
        super().__init__(game, cart)
        self.illustrate = illustrate
        self.samples: list[dict[str, Any]] = []
        self.snapshot: dict[str, Any] = {}
        self.frame = self.joy = self.idle = self.select_polls = 0
        self.did_capture = False
        self.total_cost = 0

    def check(self, event: str):
        g = self.g
        old = self.count
        super().check(event)
        if event == "capture":
            self.did_capture = True
            if self.illustrate:
                m = g.memory
                oam = m[0xFE00:0xFEA0]
                sprites = [
                    oam[i : i + 3]
                    for i in range(0, 160, 4)
                    if 8 <= oam[i] < 152 and 8 <= oam[i + 1] < 168
                ][:8]
                obs = extract_obs(
                    m[0x8000:0xA000],
                    oam,
                    m[0xFF00:0xFF4C],
                    m[4, hw.ACTION],
                    m[4, hw.SABOTAGE],
                    compact=self.cart.cfg.compact,
                )
                self.snapshot = dict(
                    frame=self.frame, sprites=sprites, obs=obs.tolist()
                )
        if event == "restore":
            # Same entry and restoration costs as haunted_verify.Probe.
            delta = (g._cycles() - self.entry) // 4
            if self.hook == "joy":
                self.joy += delta + 20
                if self.physical & SELECT:
                    self.select_polls += 1
            else:
                self.idle += delta + 25
            if self.count != old:
                self.total_cost += self.full_costs[-1]
                if self.snapshot and "png" in self.snapshot:
                    data = self.records[-1][0]
                    self.samples.append(
                        dict(
                            self.snapshot,
                            expert=data[4],
                            action=data[3],
                            commit=self.frame,
                        )
                    )
                self.snapshot = {}

    def picture(self):
        if self.snapshot and "png" not in self.snapshot:
            png = io.BytesIO()
            Image.fromarray(self.g.screen.ndarray[:, :, 0]).save(png, "PNG")
            self.snapshot["png"] = base64.b64encode(png.getvalue()).decode()


def record(
    cart: Cartridge,
    path: Path,
    seed: int,
    frames: int,
    stride: int,
    goal: int = 0,
    illustrate: bool = False,
) -> dict[str, Any]:
    """Goal 0 is delivery, 1..8 a badge count, 9 the Hall of Fame."""
    keys = schedule(seed, frames)
    game = boot(cart.build.rom, "ff")
    progress = Progress()
    probe = Recorder(game, cart, illustrate)
    rows = []
    badges = 0
    finished = False
    start = time.monotonic()
    try:
        with path.with_suffix(".gray").open("wb") as screens:
            for f, mask in play(game, keys):
                if probe.error:
                    raise probe.error
                if illustrate:
                    probe.picture()
                wram = game.memory[0xD057:0xD74F]
                marks = progress.milestones
                # Keep the route log up to date beyond delivery. Its first
                # occurrence remains latched even if the player revisits Oak.
                delivered = marks.get("delivered")
                progress.update(f, wram)
                if delivered is not None:
                    marks["delivered"] = delivered
                if "delivered" in marks:
                    badges = wram[0xD356 - 0xD057].bit_count()
                    for n in range(1, badges + 1):
                        marks.setdefault(f"badge_{n}", f)
                    if badges == 8 and wram[0xD5A2 - 0xD057]:
                        marks.setdefault("hall", f)
                    finished = "hall" in marks if goal == 9 else badges >= goal
                data = (
                    probe.records[-1][0] if probe.records else bytes(hw.TELEMETRY_SIZE)
                )
                if f % stride == 0 or finished or f == frames - 1:
                    screens.write(game.screen.ndarray[:, :, 0].tobytes())
                rows.append(
                    (
                        f,
                        mask,
                        probe.count,
                        data[4],
                        probe.total_cost,
                        probe.full_costs[-1] if probe.count else 0,
                        word(data, hw.SABOTAGES),
                        data[2],
                        data[3],
                        probe.joy,
                        probe.idle,
                        int(probe.did_capture),
                        wram[0xD35E - 0xD057] if progress.maps else -1,
                        wram[0xD362 - 0xD057],
                        wram[0xD361 - 0xD057],
                        badges,
                        time.monotonic() - start,
                    )
                )
                if finished:
                    break
                probe.frame += 1
                probe.joy = probe.idle = 0
                probe.did_capture = False
    finally:
        game.stop(save=False)
    decisions = verify(cart, iter(probe.records), minimum=0)
    names = (
        "frame",
        "mask",
        "decisions",
        "expert",
        "total_cost",
        "cost",
        "bursts",
        "status",
        "action",
        "joy",
        "idle",
        "capture",
        "map_id",
        "x",
        "y",
        "badges",
        "elapsed",
    )
    arrays = {
        name: np.asarray(values, np.float64 if name == "elapsed" else np.int64)
        for name, values in zip(names, zip(*rows, strict=True), strict=True)
    }
    np.savez_compressed(path.with_suffix(".npz"), **arrays)
    if illustrate:
        path.with_suffix(".json").write_text(json.dumps(probe.samples))
    info = dict(
        seed=seed,
        frames=len(rows),
        milestones=progress.milestones,
        level=progress.level,
        maps=progress.maps,
        decisions=decisions,
        bursts=int(arrays["bursts"][-1]),
        select_polls=probe.select_polls,
        releases=probe.releases,
        finished=finished,
        start=start,
        mean_mcycles=probe.total_cost / decisions if decisions else None,
    )
    print(
        f"{path.name}   seed {seed:02}   {len(rows)} frames   {decisions} checked"
        f"   SELECT × {probe.select_polls}   {progress.milestones}",
        flush=True,
    )
    return info


def capture(
    out: Path = OUT,
    checkpoint: Path = CHECKPOINT,
    frames: int = 44000,
    stride: int = 8,
    goal: int = 0,
    jobs: int = 16,
    seeds: tuple[int, ...] = SEEDS,
    *,
    rom: Path | None = None,
    policy_seed: int = 2,
    sampling_scale: float | None = 0.17,
    capture_frame: int = 20,
) -> dict[str, Any]:
    if not __debug__:
        raise RuntimeError("Enable assertions for the read-only verifier")
    if frames <= 0 or stride <= 0 or not 0 <= goal <= 9:
        raise ValueError("Require positive frames and stride, goal in 0..9")
    out.mkdir(exist_ok=True, parents=True)
    cart = compile_cart(
        checkpoint,
        rom=rom,
        seed=policy_seed,
        sampling_scale=sampling_scale,
        capture_frame=capture_frame,
    )
    cart.path = out / "haunted.gb"
    cart.path.write_bytes(cart.build.rom)
    with ProcessPoolExecutor(jobs) as pool:
        runs = [
            pool.submit(
                record, cart, out / f"lane{i:02}", seed, frames, stride, goal, i == 0
            )
            for i, seed in enumerate(seeds)
        ]
        lanes = [run.result() for run in runs]
    info = dict(
        rom_sha256=hashlib.sha256(cart.build.rom).hexdigest(),
        checkpoint=str(checkpoint),
        policy_seed=policy_seed,
        sampling_scale=sampling_scale,
        capture_frame=capture_frame,
        stride=stride,
        goal=goal,
        lanes=lanes,
    )
    (out / "capture.json").write_text(json.dumps(info, indent=2) + "\n")
    return info
