"""Build a temporary CPU-only Blood workspace with external timing probes."""

import shutil
import subprocess
from collections.abc import Callable
from pathlib import Path
from tempfile import TemporaryDirectory

from gbxcule.rl import haunted_sm83 as hw

OUT = Path("target/haunted_arch")
RUNNER = OUT / "blood_cpu"
LAB = Path("states/rl_oak_parcel/start.state")


def _edit(path: Path, old: str, new: str) -> None:
    text = path.read_text()
    if text.count(old) != 1:
        raise RuntimeError(f"Review Blood instrumentation at {path}: {old}")
    path.write_text(text.replace(old, new))


def instrument(
    symbols: dict[str, int],
    runner: Path = RUNNER,
    *,
    configure: Callable[[Path], None] | None = None,
) -> None:
    """Count T-cycles at the very same entry/exit PCs as haunted_verify.Probe.

    No writes to emulated memory. Disable instruction folding for timing
    hooks so a register run can't skip their PCs. The stock 8-action codec
    doesn't expose SELECT or chords, so sample raw active-high mask bytes.
    """
    runner.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=runner.parent) as build:
        root = Path(build)
        shutil.copy("workspace.blood", root)
        core = root / "blood/gbxcule_core"
        shutil.copytree("blood/gbxcule_core", core)
        package = root / "blood/arch"
        (package / "src").mkdir(parents=True)
        (package / "package.blood").write_text(
            'Package { name: "arch", entry: "arch.main", '
            'deps: [Dep { name: "gbxcule_core" }] }\n'
        )
        shutil.copy(Path(__file__).with_name("runner.blood"), package / "src")
        source = core / "src/core.blood"
        _edit(
            source,
            "pub struct Env {",
            """pub struct Env {
    sampled_active: u64 = 0, sampled_full: u64 = 0,
    start: u64 = 0, outer: u64 = 0, active: u64 = 0, full: u64 = 0,
    polls: u64 = 0, physical: u64 = 0, button: u8 = 0, joy: bool = false,""",
        )
        _edit(
            source,
            """16 => match action { 1 => 1, 2 => 2, 3 => 8, _ => 0 },
        32 => match action { 4 => 4, 5 => 8, 6 => 2, 7 => 1, _ => 0 },""",
            """16 => action & 15,
        32 => action >> 4,""",
        )
        # Abort if *any* expansion bank reads or writes WRAM, including
        # the echo region. The hooks are in the emulator's CPU data bus.
        bus = core / "src/bus.blood"
        for access in (
            "return mem.ram[WRAM + (a & 8191)].to_u64()",
            "mem.ram[WRAM + (a & 8191)] = value.to_u8()",
        ):
            _edit(
                bus,
                access,
                f"""if m.banks.rom1_off >= 1048576 {{
            m.cpu.trap = true
        }}
        {access}""",
            )
        cpu = core / "src/cpu.blood"
        marker = "let was_on = m.ppu.lcdc & 128"
        _edit(
            cpu,
            marker,
            f"""
        let pc = m.cpu.pc
        let driver = m.banks.rom1_off == {hw.DRIVER * hw.BANK}
        let fixed = pc >= {hw.JOY_ENTRY} && pc < 16384
        let watch = fixed || (driver && pc >= 16384 && pc < 32768)
        let entering = pc == {symbols["capture"]} || pc == {symbols["work"]}
        if watch {{
            if pc == {symbols["joy"]} || pc == {symbols["idle"]} {{
                env.outer = m.cpu.cycle_count
                env.joy = pc == {symbols["joy"]}
                if env.joy {{ env.physical = m.cpu.a | m.cpu.b }}
            }} else if pc == {symbols["restore"]} {{
                let fixed_cost = if env.joy {{ 20u64 }} else {{ 25u64 }}
                env.full += (m.cpu.cycle_count - env.outer) / 4 + fixed_cost
                if env.joy {{
                    env.polls += 1
                    env.sampled_active = env.active
                    env.sampled_full = env.full
                    env.button = env.memory.ram[IO+248]
                }}
            }} else if driver && entering {{
                env.start = m.cpu.cycle_count
            }} else if driver && pc == {hw.LEAVE} && env.start != 0 {{
                env.active += (m.cpu.cycle_count - env.start) / 4
                env.start = 0
            }}
        }}
        {marker}""",
        )
        _edit(cpu, "if budget > 8 && cycles == 0", "if budget > 70224 && cycles == 0")
        if configure is not None:
            configure(root)
        subprocess.run(["blood", "load", "."], cwd=root, check=True)
        subprocess.run(
            [
                "blood",
                "build",
                "arch.main",
                "--opt",
                "3",
                "--lto",
                "thin",
                "-o",
                "runner",
            ],
            cwd=root,
            check=True,
        )
        (root / "runner").replace(runner)
