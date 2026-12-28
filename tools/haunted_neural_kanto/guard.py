"""CPU-only Blood timing runner. Never link a CUDA package or modify the core."""

from pathlib import Path

from tools.haunted_arch import blood
from tools.haunted_neural.blood import _events

from . import OUT

RUNNER = OUT / "guarded_cpu"


def _configure(root: Path) -> None:
    _events(root)
    core = root / "blood/gbxcule_core/src"
    bus = core / "bus.blood"

    # Includes the fixed trampoline before mapping and after unmapping.
    watch = "m.banks.rom1_off >= 1048576 || (m.cpu.pc >= 0x3fa6 && m.cpu.pc < 0x4000)"
    text = bus.read_text()
    assert text.count("if m.banks.rom1_off >= 1048576 {") == 2
    bus.write_text(text.replace("if m.banks.rom1_off >= 1048576 {", f"if {watch} {{"))
    blood._edit(
        bus,
        "mem.ram[IO+70] = v.to_u8()",
        f"""if v >= 192 && v < 254 && ({watch}) {{ m.cpu.trap = true }}
            mem.ram[IO+70] = v.to_u8()""",
    )
    # register_run is disabled by the timing hooks. Include the entire
    # private ring in every event, before any subsequent speculative work.
    cpu = core / "cpu.blood"
    blood._edit(core / "core.blood", "Vec.filled(52736, 0u8)", "Vec.filled(85504, 0u8)")
    blood._edit(cpu, "412 * env.pending", "668 * env.pending")
    blood._edit(
        cpu,
        "env.pending += 1",
        """env.events.copy_from_slice(
                            at+412, env.memory.cart_ram, 36352, 256
                        )
                        env.pending += 1""",
    )
    # Sample just the external evaluator labels at frame end. None are
    # written to cartridge memory or used by the inference routine.
    runner = root / "blood/arch/src/runner.blood"
    blood._edit(runner, "412*j", "668*j")
    blood._edit(runner, "p+18..p+412", "p+18..p+668")
    blood._edit(
        runner,
        '            std.sys.Stdio.write_out("$i ',
        """            let ram = e.memory.ram
            let a = gbxcule_core.WRAM
            let score = std.enc.hex_str(ram[a+0x1356..a+0x1363])
            let moves = std.enc.hex_str(ram[a+0x1173..a+0x1177])
            std.sys.Stdio.write_out("$i $score$moves """,
    )


def instrument(symbols: dict[str, int], runner: Path = RUNNER):
    blood.instrument(symbols, runner, configure=_configure)


if __name__ == "__main__":
    from .repack import compile_cart

    instrument(compile_cart().build.symbols)
