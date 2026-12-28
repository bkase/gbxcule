"""Paired MBC5 scaling measurements with raw, precommitted pad events."""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import os
import subprocess
from collections.abc import Iterable
from dataclasses import dataclass, field
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np
from pyboy import PyBoy

from gbxcule.rl import haunted_sm83 as hw
from gbxcule.rl.haunted_spec import MT4_SLOW_RAWS, HauntedConfig, dummy_checkpoint
from gbxcule.rl.haunted_verify import Cartridge, Probe, verify, word

from .blood import LAB, OUT, RUNNER, instrument

LOG = Path("target/haunted_experiments/wave1_arch.jsonl")
BUTTONS = ("a", "b", "select", "start", "right", "left", "up", "down")
SCORE = (
    0xD35E,
    0xD362,
    0xD361,
    0xD356,
    0xD5A2,
    0xD74E,
    0xD057,
    0xD031,
    0xD18C,
    0xD16D,
    0xD31D,
    *range(0xD31E, 0xD346, 2),
    *range(0xD173, 0xD177),
)


def log(**record) -> None:
    LOG.parent.mkdir(parents=True, exist_ok=True)
    with LOG.open("a") as f:
        f.write(json.dumps(record, separators=(",", ":")) + "\n")
        f.flush()
        os.fsync(f.fileno())
    print(
        {
            k: v
            for k, v in record.items()
            if k
            not in {
                "routes",
                "rom_sha256",
                "expert_names",
                "map_frames",
                "input_sha256",
            }
        },
        flush=True,
    )


def change(game: PyBoy, old: int, mask: int) -> None:
    for bit, key in enumerate(BUTTONS):
        if (old ^ mask) & (1 << bit):
            (game.button_press if mask & (1 << bit) else game.button_release)(key)


def challenge(frames: int) -> bytes:
    """SELECT alone, a SELECT chord, menu/cancel and bare D-pad."""
    masks = bytearray(frames)
    for base in range(0, frames, 600):
        for start, length, mask in [
            (99, 48, 4),
            (147, 14, 20),
            (161, 5, 4),
            (255, 7, 8),
            (327, 6, 2),
            (456, 20, 32),
        ]:
            i = base + start
            if i + length <= frames:
                masks[i : i + length] = bytes([mask]) * length
    return bytes(masks)


def stats(values: list[int]) -> dict:
    return dict(
        min=min(values),
        mean=sum(values) / len(values),
        max=max(values),
        total=sum(values),
    )


@dataclass
class Trace:
    backend: str
    records: list[tuple[bytes, int]] = field(default_factory=list)
    active: list[int] = field(default_factory=list)
    full: list[int] = field(default_factory=list)
    scores: list[bytes] = field(default_factory=list)
    frames: list[int] = field(default_factory=list)
    physical: list[int] = field(default_factory=list)

    def add(
        self, frame: int, data: bytes, button: int, mask: int, score: bytes
    ) -> None:
        if mask:
            assert button == mask & ~hw.SELECT_MASK and data[2] == hw.HUMAN
            self.physical.append(mask)
        else:
            assert word(data, hw.DECISIONS) == (len(self.frames) + 1) & 65535
            self.scores.append(score)
            self.frames.append(frame)
        self.records.append((data, button))

    def report(self, cart: Cartridge) -> dict:
        assert len(self.frames) == len(self.active) == len(self.full)
        routes = [d[4] for d, _ in self.records if d[2] != hw.HUMAN]
        count = np.bincount(routes, minlength=cart.cfg.n_experts)
        return dict(
            backend=self.backend,
            banks=cart.build.banks_used,
            rom_sha256=hashlib.sha256(cart.build.rom).hexdigest(),
            decisions=len(self.frames),
            active_m=stats(self.active),
            full_m=stats(self.full),
            experts=len(count),
            used=int((count > 0).sum()),
            routes=count.tolist(),
            select_polls=self.physical.count(4),
            chord_polls=self.physical.count(20),
            hijacks=word(self.records[-1][0], hw.SABOTAGES),
        )


def native(
    cart: Cartridge, masks: bytes, state: Path | None = LAB, *, runner: Path = RUNNER
) -> Trace:
    trace = Trace("blood_sm83")
    with NamedTemporaryFile(dir=cart.path.parent) as inputs:
        inputs.write(masks)
        inputs.flush()
        cmd = [runner, cart.path, Path(inputs.name)]
        if state:
            cmd.append(state)
        result = subprocess.check_output(cmd)
    for line in result.decode().splitlines():
        frame, mask, joy, active, full, score, data = line.split()
        trace.add(
            int(frame), bytes.fromhex(data), int(joy), int(mask), bytes.fromhex(score)
        )
        if not int(mask):
            trace.active.append(int(active))
            trace.full.append(int(full))
    return trace


def pyboy(
    cart: Cartridge, masks: bytes, state: Path | None = LAB, *, audit: bool = True
) -> Trace:
    game = PyBoy(io.BytesIO(cart.build.rom), window="null", sound_emulated=False)
    trace = Trace("pyboy")
    try:
        game.set_emulation_speed(0)
        if state:
            game.load_state(io.BytesIO(hw.expand_pyboy_state(state.read_bytes())))
        probe = Probe(game, cart, audit_memory=audit)
        old = 0
        for frame, mask in enumerate(masks):
            if mask != old:
                change(game, old, mask)
                old = mask
            assert game.tick(1, False, False)
            if probe.error:
                raise probe.error
            for data, button in probe.records:
                if (
                    data[2] == hw.HUMAN
                    or word(data, hw.DECISIONS) != len(trace.frames) & 65535
                ):
                    score = bytes(game.memory[i] for i in SCORE)
                    trace.add(frame, data, button, probe.physical, score)
            probe.records.clear()
        trace.active, trace.full = probe.costs, probe.full_costs
        assert probe.captures >= len(trace.frames)
    finally:
        game.stop(save=False)
    return trace


def benchmark(counts: Iterable[int], frames: int, density: float, baseline: bool):
    masks = challenge(frames)
    OUT.mkdir(parents=True, exist_ok=True)
    built = False
    for n in counts:
        cfg = HauntedConfig(32, 64, n, compact=True, mt4_decay_raws=MT4_SLOW_RAWS)
        t = dummy_checkpoint(cfg, seed=1989, density=density)
        for optimized in [False, True] if baseline else [True]:
            build = hw.compile_rom(
                Path("red.gb").read_bytes(), cfg, t, optimize=optimized
            )
            if not built:
                instrument(build.symbols)
                built = True
            path = OUT / f"scale-{n}-{'packed' if optimized else 'legacy'}.gb"
            cart = Cartridge(cfg, t, build, path)
            path.write_bytes(build.rom)
            for run in (native, pyboy):
                trace = run(cart, masks)
                verify(cart, iter(trace.records), minimum=frames // 40)
                assert (
                    4 in trace.physical
                    and 20 in trace.physical
                    and 32 in trace.physical
                )
                log(
                    kind="scale",
                    variant="balanced" if optimized else "legacy",
                    optimized=optimized,
                    density=density,
                    frames=frames,
                    seed=1989,
                    mt4=cfg.mt4_decay_raws,
                    **trace.report(cart),
                )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--experts", nargs="+", type=int, default=[32, 64, 128])
    parser.add_argument("--frames", type=int, default=2400)
    parser.add_argument("--density", type=float, default=0.6)
    parser.add_argument("--baseline", action="store_true")
    args = parser.parse_args()
    benchmark(args.experts, args.frames, args.density, args.baseline)
