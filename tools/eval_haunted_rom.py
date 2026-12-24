#!/usr/bin/env python3
"""Measure the compiled SM83 actor in PyBoy with and without physical overrides.

Requires the Haunted Cartridge compiler. Every seed starts in a separate ROM
with its own private SRAM. The host only supplies buttons and records outcomes.
"""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import random
import tempfile
from concurrent.futures import ProcessPoolExecutor
from importlib import import_module
from itertools import repeat
from pathlib import Path

from gbxcule.rl.haunted_spec import load_checkpoint

BUTTONS = ("", "a", "b", "start", "up", "down", "left", "right")
ROM = Path("red.gb")
STATE = Path("states/rl_oak_parcel/start.state")
REGIONS = {13: "route_2", 51: "forest", 2: "pewter"}


def overrides(seed: int, frames: int) -> bytearray:
    """A human holds buttons and may change them every six frames."""
    commands = bytearray(frames)
    rng = random.Random(seed)
    frame = 0
    while True:
        frame += 24 * rng.randint(100, 300)
        if frame >= frames:
            return commands
        length = 24 * rng.randint(10, 40)
        pattern = rng.randrange(4)
        direction = rng.randrange(4)
        for j in range(0, min(length, frames - frame), 6):
            if pattern == 0:
                a = 4 + direction
            elif pattern == 1:
                a = 4 + (direction ^ (((j // 144) & 1) * 2))
            elif pattern == 2:
                a = 3 if (j // 6) % 7 == 0 else 1 + rng.randrange(2)
            else:
                if j % 120 == 0:
                    direction = rng.randrange(4)
                a = 1 if j % 120 >= 96 else 4 + direction
            start = frame + j
            commands[start : start + 6] = bytes([a]) * min(6, frames - start)
        frame += length


def trial(args: argparse.Namespace, job: tuple[int, str]):
    from pyboy import PyBoy

    compiler = import_module("gbxcule.rl.haunted_sm83")
    seed, profile = job
    cfg, tensors = load_checkpoint(args.checkpoint)
    build = compiler.compile_rom(
        ROM.read_bytes(),
        cfg,
        tensors,
        capture_frame=args.capture_frame,
        sampling_scale=args.sampling_scale,
        seed=seed,
    )
    commands = (
        overrides(seed, args.frames) if profile == "human" else bytearray(args.frames)
    )
    with tempfile.TemporaryDirectory() as temp:
        path = Path(temp) / "game.gb"
        path.write_bytes(build.rom)
        game = PyBoy(str(path), window="null", sound_emulated=False)
        try:
            game.set_emulation_speed(0)
            game.load_state(io.BytesIO(compiler.expand_pyboy_state(STATE.read_bytes())))
            old = bursts = human = 0
            pickup = delivery = None
            reached: dict[str, int] = {}
            for frame, cmd in enumerate(commands):
                if cmd != old:
                    if old:
                        game.button_release(BUTTONS[old])
                    if cmd:
                        game.button_press(BUTTONS[cmd])
                    bursts += int(not old and bool(cmd))
                    old = cmd
                human += int(bool(cmd))
                if not game.tick(render=False):
                    raise RuntimeError("PyBoy stopped")
                # External scoring after execution. No game data goes back
                # to the patched cartridge or the physical input schedule.
                if delivery is not None:
                    region = REGIONS.get(game.memory[0xD35E])
                    if region:
                        reached.setdefault(region, frame)
                    if game.memory[0xD356] & 1:
                        reached["badge"] = frame
                        break
                    continue
                flags = game.memory[0xD74E]
                if not flags & 2 or (pickup is not None and not flags & 1):
                    continue
                used = min(20, game.memory[0xD31D])
                parcel = 0x46 in game.memory[0xD31E:0xD346][: 2 * used : 2]
                if pickup is None:
                    if parcel:
                        pickup = frame
                elif not parcel:
                    delivery = frame
                    if args.goal == "parcel":
                        break
            return dict(
                seed=seed,
                profile=profile,
                pickup=pickup,
                delivery=delivery,
                bursts=bursts,
                human_frames=human,
                **reached,
            )
        finally:
            game.stop(save=False)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("--seed", type=int, default=49361)
    parser.add_argument("--seeds", type=int, default=64)
    parser.add_argument("--frames", type=int, default=73728)
    parser.add_argument("--goal", choices=("parcel", "badge"), default="parcel")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--capture-frame", type=int, default=20, choices=range(1, 25))
    parser.add_argument("--sampling-scale", type=float, default=0.032)
    parser.add_argument(
        "--output", type=Path, required=True, help="Per-trial JSON lines"
    )
    args = parser.parse_args()
    if (
        min(args.seeds, args.frames, args.workers) < 1
        or not 1 <= args.seed <= 65536 - args.seeds
    ):
        parser.error("Choose positive counts and nonzero 16-bit seeds")
    if not 0.001 <= args.sampling_scale <= 10:
        parser.error("Expected a sampling scale in [0.001,10]")
    try:
        import_module("gbxcule.rl.haunted_sm83")
    except ModuleNotFoundError as exc:
        parser.error(f"Install the Haunted Cartridge SM83 compiler first ({exc})")
    profiles = ("clean", "human")
    jobs = [(s, p) for s in range(args.seed, args.seed + args.seeds) for p in profiles]
    names = ["pickup", "delivery"]
    if args.goal == "badge":
        names += [*REGIONS.values(), "badge"]
    totals: dict[str, dict[str, int]] = {
        profile: {name: 0 for name in names} for profile in profiles
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with (
        ProcessPoolExecutor(max_workers=args.workers) as pool,
        args.output.open("w") as out,
    ):
        for (_, profile), row in zip(
            jobs, pool.map(trial, repeat(args), jobs), strict=True
        ):
            out.write(json.dumps(row) + "\n")
            out.flush()
            for name in names:
                totals[profile][name] += int(row.get(name) is not None)
    print(
        json.dumps(
            dict(
                counts=totals,
                goal=args.goal,
                seeds=args.seeds,
                first_seed=args.seed,
                capture_frame=args.capture_frame,
                sampling_scale=args.sampling_scale,
                frames=args.frames,
                manifest_sha256=hashlib.sha256(
                    (args.checkpoint / "manifest.json").read_bytes()
                ).hexdigest(),
            )
        )
    )


if __name__ == "__main__":
    main()
