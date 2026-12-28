"""Conformance at power-on, physical control, release and late milestones."""

import argparse
import hashlib
import json
import subprocess
import time
from collections import Counter
from pathlib import Path

import numpy as np

from gbxcule.rl import haunted_sm83 as hw
from gbxcule.rl.haunted_spec import ACTION_MASKS
from gbxcule.rl.haunted_verify import Probe, boot, verify, word
from tools.haunted_coldboot.verify import Progress

from . import ROOT, log
from .native import PROGRESS_MAPS, compile_cart, inputs, play


class Score:
    def __init__(self):
        self.early = Progress()
        self.marks = self.early.milestones
        self.max_level = 0
        self.badges = 0
        self.held = 0

    def record(self, frame, w):
        if "delivered" not in self.marks:
            self.early.update(frame, w)
        if "delivered" in self.marks:
            self.max_level = max(self.max_level, w[0xD18C - 0xD057])
            self.badges |= w[0xD356 - 0xD057]
            k = w[0xD35E - 0xD057]
            if k in PROGRESS_MAPS:
                self.marks.setdefault(str(k), frame)
            if self.badges & 1:
                self.marks.setdefault("brock", frame)
            if self.badges & 2:
                self.marks.setdefault("misty", frame)


class PollProbe(Probe):
    """Check every capture, poll and register restore in long playthroughs.

    The full probe additionally compares the entire VRAM, OAM and WRAM at
    every slice. This mode reads the PPU windows at capture time only.
    """

    def check(self, event: str) -> None:
        if event not in ("joy", "idle", "restore"):
            super().check(event)
            return
        g = self.g
        m, r = g.memory, g.register_file
        regs = r.B, r.C, r.D, r.E, r.HL, r.SP, m[0xFFB8]
        if event != "restore":
            self.entry, self.hook, self.registers = g._cycles(), event, regs
            if event == "joy":
                self.physical = r.A | r.B
                self.inputs.add(self.physical)
                if self.physical:
                    self.elapsed = 0
            return
        assert self.registers == regs
        self.slices += 1
        self.outer += (g._cycles() - self.entry) // 4 + (
            20 if self.hook == "joy" else 25
        )
        if self.hook != "joy":
            return
        data = bytes(m[4, hw.MAGIC : hw.OBS + 138])
        button = m[0xFFF8]
        if self.physical:
            assert data[2] == hw.HUMAN and button == (self.physical & ~hw.SELECT_MASK)
            self.held = self.outer = 0
        elif not m[0xFF40] & 128:
            assert not button
        else:
            count = word(data, hw.DECISIONS)
            if count != self.count:
                self.full_costs.append(self.outer)
                self.costs.append(self.elapsed)
                assert abs(word(data, hw.TICKS) * 64 - self.elapsed) < 2500
                self.outer = self.elapsed = 0
                self.count, self.held = count, 8
            assert button == (ACTION_MASKS[data[3]] if self.held else 0)
            self.held = max(0, self.held - 1)
        self.records.append((data, button))


def pyboy(cart, keys, score, *, polls_only=False):
    game = boot(cart.build.rom, "ff")
    probe = (PollProbe if polls_only else Probe)(game, cart)
    try:
        for frame, key in play(game, keys):
            if probe.error is not None:
                raise probe.error
            if key >= 8:
                score.held += 1
            if frame % 4 == 0:
                score.record(frame, game.memory[0xD057:0xD74F])
            if (frame + 1) % 100000 == 0:
                print(frame + 1, probe.count, score.marks, flush=True)
    finally:
        game.stop(save=False)
    assert probe.captures >= probe.count and probe.count
    if score.held:
        assert {4, 20} <= probe.inputs
    return probe.records, dict(
        full_mean=round(float(np.mean(probe.full_costs)), 2),
        full_max=max(probe.full_costs),
        active_mean=round(float(np.mean(probe.costs)), 2),
        captured=probe.captures,
        register_checks=probe.slices,
    )


def blood_events(cmd, steps, sparse):
    if sparse:
        # Same CPU and physical keys, with one line per decision or takeover.
        with subprocess.Popen([*cmd, "--json"], stdout=subprocess.PIPE) as proc:
            assert proc.stdout is not None
            for line in proc.stdout:
                frame, key, button, cart, wram = json.loads(line)
                yield frame, key, button, bytes.fromhex(cart), bytes.fromhex(wram)
            if proc.wait():
                raise subprocess.CalledProcessError(proc.returncode, cmd)
        return
    result = json.loads(subprocess.check_output(cmd))
    assert len(result["steps"]) == steps
    polls = 0
    for frame, (item,) in enumerate(result["steps"]):
        assert not item["trap"]
        wram = bytes.fromhex(item["wram_hex"]) if frame % 4 == 0 else None
        data = None
        if item["polls"] != polls and item["cart_hex"].startswith("4831"):
            polls = item["polls"]
            data = bytes.fromhex(item["cart_hex"])
        yield frame, item["physical"], item["joy_input"], data, wram


def blood(cart, keys, score, *, sparse=False):
    path = ROOT / f"{cart.path.stem}.inputs"
    path.write_bytes(keys)
    cmd = [
        "target/gbxcule-select",
        "verify-trace",
        "--backend",
        "cpu",
        "--timing",
        "sm83",
        "--rom",
        str(cart.path),
        "--sram-fill",
        "ff",
        "--steps",
        str(len(keys)),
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
    rows = []
    observed = set()
    for frame, key, button, data, wram in blood_events(cmd, len(keys), sparse):
        if data is not None:
            assert data[:2] == b"H1"
            observed.add(key)
            if key:
                assert data[2] == hw.HUMAN and button == (key & ~hw.SELECT_MASK), (
                    frame,
                    key,
                    button,
                    data[:16],
                )
                score.held += int(bool(key & hw.SELECT_MASK))
            rows.append((data, button))
        if wram is not None:
            score.record(frame, wram)
    if 9 in keys:
        assert {4, 20} <= observed
    return rows, {}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("checkpoint", type=Path)
    p.add_argument("--out", type=Path, default=Path("target/haunted_wave1_red.gb"))
    p.add_argument("--frames", type=int, default=42000)
    p.add_argument("--seed", type=int, default=2)
    p.add_argument("--scale", type=float, default=0.17)
    p.add_argument("--capture", type=int, default=20)
    p.add_argument("--backend", choices=["pyboy", "blood"], required=True)
    p.add_argument("--profile", default="select")
    p.add_argument("--polls-only", action="store_true", help=PollProbe.__doc__)
    p.add_argument(
        "--sparse-trace",
        action="store_true",
        help="Blood CPU only. Stream decisions and physical takeover polls.",
    )
    args = p.parse_args()
    if not __debug__:
        p.error("run with assertions enabled")
    if (args.sparse_trace and args.backend != "blood") or (
        args.polls_only and args.backend != "pyboy"
    ):
        p.error("Use --sparse-trace for Blood and --polls-only for PyBoy")
    ROOT.mkdir(exist_ok=True, parents=True)
    cart = compile_cart(args.checkpoint, args.out, args.seed, args.scale, args.capture)
    keys = inputs(args.profile, args.backend, args.frames)
    score = Score()
    start = time.monotonic()
    if args.backend == "pyboy":
        rows, cost = pyboy(cart, keys, score, polls_only=args.polls_only)
    else:
        rows, cost = blood(cart, keys, score, sparse=args.sparse_trace)
    elapsed = time.monotonic() - start
    print(score.marks, "held", score.held, flush=True)
    # Record shortfalls in routing coverage separately. Conformance still
    # checks every decision and abort, including in a stalled trajectory.
    decisions = verify(cart, iter(rows), minimum=1)
    commits = []
    last = 0
    for data, _ in rows:
        d = word(data, hw.DECISIONS)
        if last != d:
            commits.append(data)
            last = d
    counts = Counter(data[4] for data in commits)
    assert decisions == len(commits)
    releases = sum(d[391] for d in commits)
    if args.profile == "select" or args.profile.startswith("hold"):
        assert score.held and releases >= 1
    cycles = [word(data, hw.TICKS) * 64 for data in commits]
    log(
        name=f"{args.checkpoint.name}-{args.backend}-{args.profile}-{args.frames}",
        hypothesis="Recompute every cartridge decision under physical inputs",
        config=vars(args) | {"checkpoint": str(args.checkpoint), "out": str(args.out)},
        native_backend=args.backend,
        rom=hashlib.sha256(cart.build.rom).hexdigest(),
        inputs_sha256=hashlib.sha256(keys).hexdigest(),
        verified=decisions,
        coverage=decisions >= 200 and len(counts) >= 3,
        sps=round(decisions / elapsed),
        rates=score.marks,
        badges=score.badges,
        max_level=score.max_level,
        held_select=score.held,
        releases=releases,
        expert_share={e: n / decisions for e, n in counts.items()},
        mcycles=cost | {"mean_div_estimate": round(float(np.mean(cycles)), 2)},
        banks=cart.build.banks_used,
    )

    assert decisions >= 200 and len(counts) >= 3, (
        "Insufficient decision or routing coverage"
    )


if __name__ == "__main__":
    main()
