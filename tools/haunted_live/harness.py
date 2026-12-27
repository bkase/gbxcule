"""Retail-ROM fixtures, physical input runners and offline verification."""

import hashlib
import io
import shutil
import subprocess
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from tempfile import TemporaryDirectory

from pyboy import PyBoy

from gbxcule.rl.haunted_sm83 import RED_SHA256
from tools.haunted_arch.blood import _edit
from tools.haunted_live import model
from tools.haunted_live import sm83 as hw

ROOT = Path(__file__).resolve().parents[2]
ROM = ROOT / "red.gb"
MART = ROOT / "states/rl_oak_parcel/after_mart.state"
# Offsets from EOF in PyBoy's v15 DMG state for 32 KiB MBC3.
SRAM = -(38 + 32768)
WRAM = SRAM - 4 - 24 - 8543
HRAM = WRAM + 8364
MAIN = slice(0x2598, 0x3524)
BUTTONS = ("a", "b", "select", "start", "right", "left", "up", "down")


def retail() -> bytes:
    data = ROM.read_bytes()
    if hashlib.sha256(data).hexdigest() != RED_SHA256:
        raise ValueError("expected the original US Red ROM")
    return data


def battery(state: bytes) -> bytes:
    if len(state) < 100000 or state[0] != 15 or state[4]:
        raise ValueError("expected a PyBoy v15 DMG state")
    return state[SRAM:-38]


def valid_save(sram: bytes) -> bool:
    return len(sram) == 32768 and sum(sram[MAIN]) % 256 == 255


def install(state: bytes, image: hw.Image) -> bytes:
    """Phase 2A only. Never write a ROM or an on-disk save."""
    battery(state)
    if state[HRAM : HRAM + 10] != hw.STOCK_DMA:
        raise ValueError("expected stock DMA")
    data = bytearray(state)
    for segment in image.sram:
        at = SRAM + segment.offset
        data[at : at + len(segment.data)] = segment.data
    at = WRAM + hw.RELAY - 0xC000
    data[at : at + len(image.relay)] = image.relay
    data[HRAM : HRAM + 10] = image.dma
    return bytes(data)


@contextmanager
def emulator(state: bytes) -> Iterator[PyBoy]:
    p = PyBoy(
        io.BytesIO(retail()), window="null", sound_emulated=False, log_level="ERROR"
    )
    try:
        p.set_emulation_speed(0)
        p.load_state(io.BytesIO(state))
        yield p
    finally:
        p.stop(save=False)
        retail()


def with_retail_save(state: bytes) -> bytes:
    """Back the unsaved Mart fixture with a real in-game save from a separate run."""
    if any(battery(state)[MAIN]):
        raise ValueError("refusing to replace an existing save")
    with emulator(state) as p:
        p.tick(60, False, False)
        for key in ("start", "down", "down", "down", "a", "a", "a", "a", "a"):
            p.button_press(key)
            p.tick(6, False, False)
            p.button_release(key)
            p.tick(45, False, False)
        data = bytearray(state)
        data[SRAM + MAIN.start : SRAM + MAIN.stop] = bytes(p.memory[1, 0xA598:0xB524])
    if not valid_save(battery(data)):
        raise ValueError("Red did not produce a checksummed save")
    return bytes(data)


def build_blood(directory: Path, source: str = "runner.blood") -> Path:
    """Build the project CPU in isolation. Expose all eight physical input bits."""
    directory.mkdir(parents=True, exist_ok=True)
    shutil.copy(ROOT / "workspace.blood", directory)
    core = directory / "blood/gbxcule_core"
    shutil.copytree(ROOT / "blood/gbxcule_core", core, dirs_exist_ok=True)
    live = directory / "blood/live"
    (live / "src").mkdir(parents=True, exist_ok=True)
    (live / "package.blood").write_text(
        'Package { name: "live", entry: "live.main", '
        'deps: [Dep { name: "gbxcule_core" }] }\n'
    )
    shutil.copy(Path(__file__).with_name(source), live / "src/runner.blood")
    # The runner tags raw masks with bit 8. Keep the ordinary eight-action
    # codec available for the core's own callers and hardware tests.
    _edit(
        core / "src/core.blood",
        "let mask: u64 = match select & 48 {",
        """if action & 256 != 0 {
        return 0xcf ^ match select & 48 {
            16 => action & 15, 32 => (action >> 4) & 15, _ => 0,
        }
    }
    let mask: u64 = match select & 48 {""",
    )
    shutil.copy(Path(__file__).with_name("monitor.blood"), core / "src")
    # The ROM instruction batcher can absorb CALL $ff80 and the first
    # instruction at its destination into one step. Probe each PC instead.
    _edit(
        core / "src/cpu.blood",
        "if budget > 8 && cycles == 0",
        "if budget > CYCLES_PER_FRAME && cycles == 0",
    )
    _edit(
        core / "src/core.blood",
        "pub struct Env {",
        "pub struct Env {\n    monitor: Monitor = Monitor {},",
    )
    _edit(
        core / "src/cpu.blood",
        "let was_on = m.ppu.lcdc & 128",
        """if m.cpu.pc is 0x40 | 0xff80 | 0x2054 | 0x20ae |
            0xd163 | 0xd322 | 0xbd80 | 0x20af | 0x20b9 | 0xb5 | 0xd345 {
            if !env.monitor.observe(m, env.memory) {
                m.cpu.trap = true
                break
            }
        }
        let was_on = m.ppu.lcdc & 128""",
    )
    if source != "runner.blood":
        # Observe every attempted runtime SRAM store, including transient
        # writes that would disappear in a before/after comparison.
        _edit(
            core / "src/bus.blood",
            "} else { mem.cart_ram[m.banks.ram_off + (a & 8191)] = v.to_u8() }",
            """} else {
            let pc = m.cpu.pc
            if (pc >= 0xa000 && pc <= 0xbfff) || (pc >= 0xd322 && pc <= 0xd345) {
                let valid = match m.banks.ram {
                    0 => a >= 0xb880,
                    1 => a < 0xa3a0 || (a >= 0xb524 && a < 0xbe45) ||
                        (a >= 0xbe80 && a < 0xbea7) || a >= 0xbf00,
                    _ => a >= 0xbaf0,
                }
                if !valid { m.cpu.trap = true }
            }
            mem.cart_ram[m.banks.ram_off + (a & 8191)] = v.to_u8()
        }""",
        )
    subprocess.run(["blood", "load", "."], cwd=directory, check=True)
    subprocess.run(
        ["blood", "build", "live.main", "--opt", "3", "--lto", "thin", "-o", "runner"],
        cwd=directory,
        check=True,
    )
    return directory / "runner"


@dataclass(frozen=True)
class Frame:
    mask: int
    area: int
    x: int
    y: int
    battle: int
    oak: int
    lab_script: int
    parcel: int
    joy: int
    gate: int
    dma: bytes
    private: bytes
    display: bytes  # LCDC, SCX, SCY, WX, WY, then $9800..$9fff before capture

    @property
    def delivered(self) -> bool:
        return (
            self.area == 40
            and bool(self.oak & 32)
            and self.lab_script == 3
            and not self.parcel
        )

    def read(self, address: int) -> int:
        return self.private[address - hw.QUERY]

    @property
    def commits(self) -> int:
        return self.read(hw.COMMITS) + 256 * self.read(hw.COMMITS + 1)

    def decision(self) -> model.Decision:
        start = hw.LOGITS - hw.QUERY
        return model.Decision(
            self.private[: model.WIDTH],
            self.read(hw.WINNER),
            self.read(hw.BEST) - 1,
            self.private[start : start + model.ACTIONS],
            self.read(hw.ACTION),
        )


@dataclass(frozen=True)
class Timing:
    callbacks: int
    mapper_states: int
    max_callback_m: int
    max_irq_m: int
    uploads: int
    copied: int
    max_receiver_m: int


@dataclass(frozen=True)
class Trace:
    frames: list[Frame]
    sram: bytes
    wram: bytes
    mapper: bytes  # final SRAM bank and enable bit
    elapsed_m: int  # whole replay, including the game's own instructions and waits
    timing: Timing | None = None


def pyboy(state: bytes, masks: bytes) -> Trace:
    """Replay an immutable physical tape. No host inference or CPU hooks."""
    frames = []
    with emulator(state) as p:
        start = p._cycles()
        m = p.memory
        previous = 0
        for mask in masks:
            if mask != previous:
                for i, key in enumerate(BUTTONS):
                    if (mask ^ previous) & (1 << i):
                        (p.button_press if mask & (1 << i) else p.button_release)(key)
                previous = mask
            display = b""
            if not (mask or m[1, hw.PHASE] or m[1, hw.DELAY]) and m[hw.DMA] == 0xF5:
                display = bytes(m[r] for r in (0xFF40, 0xFF43, 0xFF42, 0xFF4B, 0xFF4A))
                display += bytes(m[0x9800:0xA000])
            p.tick(1, False, False)
            bag = m[0xD31E:0xD346][: 2 * min(m[0xD31D], 20) : 2]
            frame = Frame(
                mask,
                m[0xD35E],
                m[0xD362],
                m[0xD361],
                m[0xD057],
                m[0xD74B],
                m[0xD74E],
                int(0x46 in bag),
                m[0xFFF8],
                m[0xFFF9],
                bytes(m[hw.DMA : hw.DMA + 10]),
                bytes(m[1, hw.QUERY : hw.STATE_END]),
                display,
            )
            frames.append(frame)
            if frame.delivered:
                break
        elapsed = (p._cycles() - start) // 4
        snapshot = io.BytesIO()
        p.save_state(snapshot)
    end = snapshot.getvalue()
    return Trace(
        frames, battery(end), end[WRAM : WRAM + 8192], end[SRAM - 3 : SRAM - 1], elapsed
    )


def blood(state: bytes, masks: bytes, runner: Path) -> Trace:
    retail()
    try:
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "state").write_bytes(state)
            (root / "masks").write_bytes(masks)
            result = subprocess.run(
                [
                    runner,
                    ROM,
                    root / "state",
                    root / "masks",
                    root / "sram",
                    root / "wram",
                ],
                stdout=subprocess.PIPE,
                check=True,
            )
            sram = (root / "sram").read_bytes()
            wram = (root / "wram").read_bytes()
    finally:
        retail()
    frames = []
    lines = result.stdout.decode("ascii").splitlines()
    *timings, bank, enabled, elapsed = map(int, lines.pop().removeprefix("! ").split())
    timing = Timing(*timings)
    for i, line in enumerate(lines):
        row, display = line.split(" ")
        data = bytes.fromhex(row)
        if len(data) != 19 + hw.STATE_END - hw.QUERY:
            raise ValueError("malformed Blood telemetry")
        frames.append(
            Frame(
                masks[i],
                *data[:9],
                dma=data[9:19],
                private=data[19:],
                display=bytes.fromhex(display),
            )
        )
    if not frames or (len(frames) != len(masks) and not frames[-1].delivered):
        raise ValueError("truncated Blood run")
    return Trace(frames, sram, wram, bytes((bank, enabled)), elapsed, timing)


def check_integrity(before: bytes, after: bytes) -> None:
    """Permit only Red's volatile sprite buffers and our declared scratch."""
    if len(before) != 32768 or len(after) != len(before):
        raise ValueError("expected four MBC3 SRAM banks")
    if any(before[MAIN]) and not (valid_save(before) and valid_save(after)):
        raise ValueError("invalid main save checksum")
    allowed = bytearray(before)
    for start, end in (
        (0, 0x498),
        (hw.QUERY - 0x8000, hw.STATE_END - 0x8000),
        (hw.GAME_SP - 0x8000, hw.WIN + 1 - 0x8000),
        (hw.STACK - 0x8000, hw.SWITCH - 0x8000),
    ):
        allowed[start:end] = after[start:end]
    if allowed != after:
        i = next(
            i for i, (a, b) in enumerate(zip(allowed, after, strict=True)) if a != b
        )
        raise ValueError(
            f"unexpected SRAM change at {i // 8192}:${0xA000 + i % 8192:04x}"
        )


@dataclass(frozen=True)
class Report:
    frames: int
    polls: int
    captures: int
    commits: int
    overrides: int
    encounters: int
    maps: tuple[int, ...]
    delivered: bool


def verify(net: model.Model, state: bytes, trace: Trace) -> Report:
    """Replay observations *after* emulation. Check every poll and commitment."""
    check_integrity(battery(state), trace.sram)
    report = verify_frames(net, trace.frames, state[HRAM : HRAM + 10])
    if trace.timing is not None and trace.timing.callbacks != report.polls:
        raise AssertionError("Blood callback count differs from observed polls")
    return report


def verify_frames(net: model.Model, frames: list[Frame], dma: bytes) -> Report:
    """Verify one policy's lifetime starting at its first eligible VBlank."""
    if not frames:
        raise ValueError("empty trace")
    polls = captures = commits = overrides = encounters = phase = 0
    wait = hw.WARMUP
    maps = []
    pending = None
    wild = False
    chord = 0
    for i, frame in enumerate(frames, 1):
        if not maps or maps[-1] != frame.area:
            maps.append(frame.area)
        if frame.battle == 1 and not wild:
            encounters += 1
        wild = frame.battle == 1
        if frame.read(hw.POLLS) == polls % 256:
            if frame.commits != commits or frame.dma != dma:
                raise AssertionError(f"commit or DMA change without poll at frame {i}")
            continue
        if dma == hw.STOCK_DMA:
            raise AssertionError(f"autonomous poll after disarm at frame {i}")
        polls += 1
        if frame.read(hw.POLLS) != polls % 256 or frame.read(hw.PHYSICAL) != frame.mask:
            raise AssertionError(f"lost poll or physical input at frame {i}")
        output = 0
        if frame.mask:
            overrides += 1
            chord = chord + 1 if frame.mask == hw.DISARM else 0
            wait = phase = 0
            pending = None
            output = frame.mask & ~hw.SELECT
            if any(frame.read(a) for a in (hw.BEST, hw.NEXT, hw.ACTION)):
                raise AssertionError(f"live speculative state during override at {i}")
        elif chord >= hw.DISARM_POLLS:
            dma = hw.STOCK_DMA
        elif wait:
            wait -= 1
        else:
            if phase == 0:
                captures += 1
                regs = frame.display[:5]
                pending = model.step(net, frame.display[5:], *regs)
                if frame.private[: model.WIDTH] != pending.query:
                    raise AssertionError(f"capture mismatch at frame {i}")
            if phase == hw.COMMIT:
                commits += 1
                if pending is None or frame.decision() != pending:
                    raise AssertionError(f"decision {commits} mismatch at frame {i}")
            if hw.COMMIT <= phase < hw.COMMIT + hw.HOLD:
                assert pending is not None
                output = hw.ACTION_MASKS[pending.action]
            phase = (phase + 1) % hw.PERIOD
        if not frame.mask:
            chord = 0
        if frame.dma != dma or frame.gate != (0 if dma == hw.STOCK_DMA else 0x80):
            raise AssertionError(f"DMA or joypad gate mismatch at frame {i}")
        if (frame.commits, frame.read(hw.PHASE), frame.read(hw.DELAY)) != (
            commits,
            phase,
            wait,
        ):
            raise AssertionError(f"unexpected scheduler transition at frame {i}")
        if frame.joy != output or frame.read(hw.OUTPUT) != output:
            raise AssertionError(f"hJoyInput mismatch at frame {i}")
    return Report(
        len(frames),
        polls,
        captures,
        commits,
        overrides,
        encounters,
        tuple(maps),
        frames[-1].delivered,
    )
