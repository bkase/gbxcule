"""Unassisted SM83 trials with scheduled physical input and offline scoring."""

import argparse
import hashlib
import random
import time
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np

from gbxcule.rl import haunted_sm83 as hw
from gbxcule.rl.haunted_spec import load_checkpoint
from gbxcule.rl.haunted_verify import Cartridge, boot
from tools.haunted_coldboot import BUTTONS
from tools.haunted_coldboot.verify import TAKEOVERS

from . import BASE, ROOT, log

PROGRESS_MAPS = (13, 50, 51, 47, 2, 58, 54, 14, 15, 59, 60, 61, 3, 64, 65, 35, 36, 88)


def compile_cart(checkpoint: Path, path: Path, seed=2, scale=0.17, capture=20):
    cfg, t = load_checkpoint(checkpoint)
    build = hw.compile_rom(
        Path("red.gb").read_bytes(),
        cfg,
        t,
        seed=seed,
        sampling_scale=scale,
        capture_frame=capture,
    )
    path.write_bytes(build.rom)
    return Cartridge(cfg, t, build, path, scale, seed)


def inputs(profile, backend, frames):
    keys = bytearray(frames)
    if profile == "clean":
        return bytes(keys)
    shifted = profile.removeprefix("hold")
    rng = random.Random(int(shifted) if shifted.isdecimal() else 0)
    offset = end = 0
    for start, key, duration in TAKEOVERS[backend]:
        if start != end and shifted.isdecimal():
            offset = rng.randint(-12, 12)
        end = start + duration
        if end + offset <= frames:
            keys[start + offset : end + offset] = bytes([key]) * duration
    if profile == "select" or profile.startswith("hold"):
        first = 27000 if profile == "select" else 45000
        for i in range(first, frames - 240, 10700):
            keys[i : i + 120] = bytes([8]) * 120
            keys[i + 120 : i + 240] = bytes([9]) * 120
    return bytes(keys)


def play(game, keys, *, render_stride=0):
    old = 0
    for step, key in enumerate(keys):
        if key != old:
            if old:
                game.button_release((*BUTTONS, "select", "right")[old])
            if old == 9:
                game.button_release("select")
            if key:
                game.button_press((*BUTTONS, "select", "right")[key])
            if key == 9:
                game.button_press("select")
            old = key
        render = bool(render_stride and step % render_stride == 0)
        if not game.tick(1, render, False):
            raise RuntimeError("emulator stopped")
        yield step, key


def trial(item) -> dict[str, Any]:
    rom, profile, frames, record = item
    game = boot(rom.read_bytes(), "ff")
    keys = inputs(profile, "pyboy", frames)
    m = game.memory
    rows = []
    counts = Counter()
    locs = Counter()
    marks = {}
    prev = level = ticks = 0
    k = x = y = b = party_level = e = -1
    try:
        for i, _ in play(game, keys):
            if i % 4 or m[4, hw.MAGIC] != 72:
                continue
            d = m[4, hw.DECISIONS] + 256 * m[4, hw.DECISIONS + 1]
            if d == prev:
                continue
            prev = d
            k, x, y, b, party_level = (
                m[a] for a in (0xD35E, 0xD362, 0xD361, 0xD057, 0xD18C)
            )
            e = m[4, hw.MAGIC + 4]
            counts[e] += 1
            ticks += m[4, hw.TICKS] + 256 * m[4, hw.TICKS + 1]
            locs[k, x, y, b, e] += 1
            if record:
                rows.append(
                    [
                        i,
                        k,
                        x,
                        y,
                        b,
                        party_level,
                        m[4, hw.MAGIC + 3],
                        e,
                        *m[4, hw.OBS : hw.OBS + 138],
                    ]
                )
            if (
                k == 42
                and m[0xD74E] == 2
                and m[0xD31D]
                and 70 in m[0xD31E:0xD346][0 : 2 * min(m[0xD31D], 20) : 2]
            ):
                marks.setdefault("pickup", i)
            if (
                k == 40
                and "pickup" in marks
                and m[0xD74E] == 3
                and m[0xD74B] & 32
                and 70 not in m[0xD31E:0xD346][0 : 2 * min(m[0xD31D], 20) : 2]
            ):
                marks.setdefault("delivery", i)
            if "delivery" in marks:
                level = max(party_level, level)
                if k in PROGRESS_MAPS:
                    marks.setdefault(str(k), i)
                if m[0xD356] & 1:
                    marks.setdefault("brock", i)
                if m[0xD356] & 2:
                    marks.setdefault("misty", i)
        if record:
            np.save(ROOT / f"{rom.stem}_{profile}.npy", np.array(rows, np.int32))
        return dict(
            profile=profile,
            marks=marks,
            level=level,
            # The cartridge's 16-bit counter can wrap in a long run.
            # Every commit is sampled at least once at four-frame cadence.
            decisions=counts.total(),
            mcycles=ticks * 64,
            experts=dict(counts),
            frequent=locs.most_common(4),
            last=[k, x, y, b, party_level, e],
        )
    finally:
        game.stop(save=False)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("checkpoint", type=Path, nargs="?", default=BASE)
    p.add_argument("--name", required=True)
    p.add_argument("--seed", type=int, default=2)
    p.add_argument("--scale", type=float, default=0.17)
    p.add_argument("--capture", type=int, default=20)
    p.add_argument(
        "--profiles", nargs="+", default=["clean", "select", "11", "18", "30"]
    )
    p.add_argument("--frames", type=int, default=100000)
    p.add_argument("--jobs", type=int, default=5)
    p.add_argument("--record", action="store_true")
    args = p.parse_args()
    ROOT.mkdir(exist_ok=True, parents=True)
    path = ROOT / f"{args.name}.gb"
    cart = compile_cart(args.checkpoint, path, args.seed, args.scale, args.capture)
    start = time.monotonic()
    with ProcessPoolExecutor(args.jobs) as pool:
        rows = list(
            pool.map(
                trial, [(path, key, args.frames, args.record) for key in args.profiles]
            )
        )
    elapsed = time.monotonic() - start
    counts = Counter()
    for row in rows:
        counts.update(row["experts"])
    log(
        name=args.name,
        hypothesis="Recover from shifts and continue beyond delivery",
        rom=hashlib.sha256(cart.build.rom).hexdigest(),
        config=vars(args) | {"checkpoint": str(args.checkpoint)},
        sps=round(counts.total() / elapsed),
        expert_share={k: v / counts.total() for k, v in counts.items()},
        mcycles={"mean_div_estimate": sum(r["mcycles"] for r in rows) / counts.total()},
        rates=dict(Counter(k for row in rows for k in row["marks"])),
        native=rows,
    )


if __name__ == "__main__":
    main()
