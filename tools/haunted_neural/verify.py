"""Independent commit verification and paired cold-boot SM83 measurements."""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import subprocess
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np
from pyboy import PyBoy

from gbxcule.rl import haunted_sm83 as hw
from gbxcule.rl.haunted_spec import ACTION_MASKS
from gbxcule.rl.haunted_verify import Cartridge, Probe, boot, word
from tools.haunted_arch.bench import Trace, challenge, change, stats
from tools.haunted_arch.blood import LAB

from .blood import instrument
from .data import HERE, OUT
from .link import LAST, RING, compile_cart
from .model import Memory, Net, pack, step

RUNNER = OUT / "blood_cpu"


def verify(net: Net, trace: Trace) -> dict:
    """Check all committed fields and freeze on each physical poll."""
    memory = Memory.cold(net)
    count = prev = releases = writes = 0
    human = False
    published: bytes | None = None
    state = bytes(LAST + net.bits // 4 + (18 if net.top == 2 else 0))
    first = set()
    routes = set()
    for data, button in trace.records:
        assert data[:2] == b"H1"
        if data[2] == hw.HUMAN:
            assert word(data, hw.DECISIONS) == count & 65535
            assert data[12:14] == b"\x00\x01" and not (button & hw.SELECT_MASK)
            if published is not None:
                assert data[3:5] + data[160:176] == published
            human = True
        else:
            count += 1
            assert word(data, hw.DECISIONS) == count & 65535
            obs = data[256:]
            assert tuple(obs[-4:-2]) == (prev, int(human))
            releases += int(human)
            human = False
            r = step(net, obs, memory)
            writes += int(r.write)
            if trace.scores[count - 1]:
                valid = pack(memory.ring[: memory.count]).tobytes()
                assert trace.scores[count - 1].startswith(valid), (count, "ring")
            prev = r.action
            routes.add(r.expert)
            first.add(r.index)
            assert (data[3], data[4], data[12]) == (r.action, r.expert, 23)
            assert button == ACTION_MASKS[prev]
            assert data[160:176] == r.logits.tobytes(), (count, "logits")
            published = data[3:5] + data[160:176]
            recent = b"".join(
                pack(memory.ring[memory.cursor - i]).tobytes() for i in (1, 2)
            )
            state = (
                pack(memory.latch).tobytes().ljust(4, b"\0")
                + r.index.to_bytes(2, "little")
                + r.value.tobytes()
                + r.distances.astype(np.uint8).tobytes()
                + bytes((r.context, 1 if r.write else 255, memory.cursor, memory.count))
                + recent
            )
            if net.top == 2:
                scores = net.keys.astype(np.int16) @ r.code
                other = int(np.argsort(-scores, kind="stable")[1])
                state += (
                    net.values[other].tobytes()
                    + other.to_bytes(2, "little")
                    + net.values[r.index].tobytes()
                )
        assert data[32 : 32 + len(state)] == state, (count, "memory")
    assert count == len(trace.active) == len(trace.full) > 0
    return dict(
        commits=count,
        releases=releases,
        writes=writes,
        wraps=writes // net.slots,
        visited_keys=len(first),
        routes=len(routes),
        mismatches=0,
    )


class TimedProbe(Probe):
    """Integrate the retrieval interval over active slices only."""

    def __init__(self, game, cart, audit):
        super().__init__(game, cart, audit_memory=audit)
        self.read_costs: list[int] = []
        self.ring = self.ring_image() if audit else b""
        self.begin: int | None = None
        self.duration: int | None = None
        sym = cart.build.symbols
        for bank, name in (("hop_bank", "hop_start"), ("hop_end_bank", "hop_end")):
            game.hook_register(sym[bank], sym[name], self.observe, name)

    def ring_image(self) -> bytes:
        # Largest supported ring, including any unwritten FF-filled slots.
        return bytes(self.g.memory[4, RING : RING + 64 * 16])

    def check(self, event: str) -> None:
        if event in ("hop_start", "hop_end"):
            assert self.start is not None
            now = self.elapsed + (self.g._cycles() - self.start) // 4
            if event == "hop_start":
                if self.begin is None:
                    self.begin = now
            elif self.duration is None:
                assert self.begin is not None
                self.duration = now - self.begin
            return
        before = len(self.costs)
        super().check(event)
        if self.audit_memory and event == "restore":
            image = self.ring_image()
            if len(self.costs) == before:
                assert image == self.ring, "speculative or paused ring mutation"
            self.ring = image
        if len(self.costs) > before:
            assert self.duration is not None
            self.read_costs.append(self.duration)
            self.duration = self.begin = None
        elif event == "joy" and self.physical:
            self.duration = self.begin = None


def pyboy(
    cart: Cartridge, masks: bytes, state: Path | None = None, *, audit: bool = False
):
    if state is None:
        game = boot(cart.build.rom, "ff")
    else:
        game = PyBoy(io.BytesIO(cart.build.rom), window="null", sound_emulated=False)
        game.set_emulation_speed(0)
        game.load_state(io.BytesIO(hw.expand_pyboy_state(state.read_bytes())))
    trace = Trace("pyboy")
    try:
        probe = TimedProbe(game, cart, audit)
        last = 0
        for frame, key in enumerate(masks):
            if key != last:
                change(game, last, key)
                last = key
            assert game.tick(1, False, False)
            if probe.error:
                raise probe.error
            for data, button in probe.records:
                if data[2] == hw.HUMAN or word(data, hw.DECISIONS) != (
                    len(trace.frames) & 65535
                ):
                    trace.add(frame, data, button, probe.physical, probe.ring)
            probe.records.clear()
        trace.active, trace.full = probe.costs, probe.full_costs
        assert probe.captures >= len(trace.frames) == len(probe.read_costs)
        detail: dict = dict(
            rom_read_m=stats(probe.read_costs),
            captures=probe.captures,
            register_checks=probe.slices,
        )
        return trace, detail
    finally:
        game.stop(save=False)


def blood(
    cart: Cartridge, masks: bytes, state: Path | None = None, *, runner: Path = RUNNER
):
    trace = Trace("blood")
    with NamedTemporaryFile(dir=cart.path.parent) as inputs:
        inputs.write(masks)
        inputs.flush()
        # Two runner arguments request true cold boot and FF-filled SRAM.
        cmd = [runner, cart.path, Path(inputs.name)]
        result = subprocess.check_output(cmd + ([state] if state else []))
    for line in result.decode().splitlines():
        frame, mask, button, active, full, data = line.split()
        trace.add(int(frame), bytes.fromhex(data), int(button), int(mask), b"")
        if not int(mask):
            trace.active.append(int(active))
            trace.full.append(int(full))
    # The instrumented CPU exits on the first guarded read or write.
    return trace, dict(wram_traps=0)


def footprint(net: Net, cart: Cartridge) -> dict:
    width = net.bits // 8
    # Count disjoint allocated spans, including driver's init padding and the
    # deepest stack path (saved BC/DE/HL, row+address CALLs and PUSH HL).
    driver = 32 + cart.cfg.d_model + 18 + 138
    scheduler = 1 + 1 + 1 + 4 + 10 + 9 + 16
    scratch = width + net.bits + net.latches + 4 + 2 * net.latches + 19
    scratch += 19 if net.top == 2 else 0
    ring = net.slots * width
    return dict(
        banks=cart.build.banks_used,
        latch_bytes=net.latches // 8,
        ring_bytes=ring,
        sram_bytes=driver + scheduler + scratch + ring + 12,
        arena_end=hex(RING + ring),
        stack_bytes=12,
        sha256=hashlib.sha256(cart.build.rom).hexdigest(),
    )


def measure(net, cart, masks, *, state=None, runner=RUNNER):
    for backend in ("pyboy", "blood"):
        trace, info = (
            pyboy(cart, masks, state)
            if backend == "pyboy"
            else blood(cart, masks, state, runner=runner)
        )
        checked = verify(net, trace)
        assert {4, 20} <= set(trace.physical)
        yield dict(
            backend=backend,
            start="lab" if state else "poweron_ff",
            frames=len(masks),
            active_m=stats(trace.active),
            full_m=stats(trace.full),
            select=trace.physical.count(4),
            select_right=trace.physical.count(20),
            **checked,
            **info,
            **footprint(net, cart),
        )


def main():
    p = argparse.ArgumentParser()
    p.add_argument(
        "checkpoint",
        nargs="?",
        type=Path,
        default=HERE / "checkpoints" / "transfer.npz",
    )
    p.add_argument("--frames", type=int, default=4800)
    p.add_argument("--lab", action="store_true")
    args = p.parse_args()
    net = Net.load(args.checkpoint)
    cart = compile_cart(net, OUT / f"{args.checkpoint.stem}.gb")
    instrument(cart.build.symbols, RUNNER)
    for record in measure(
        net, cart, challenge(args.frames), state=LAB if args.lab else None
    ):
        print(json.dumps(record))


if __name__ == "__main__":
    main()
