"""Build only Blood's CPU core. Snapshot at restore, not at frame end."""

from pathlib import Path

from tools.haunted_arch import blood


def _events(root: Path) -> None:
    core = root / "blood/gbxcule_core/src"
    source = core / "core.blood"
    blood._edit(
        source,
        "pub struct Env {",
        """pub struct Env {
    events: Vec<u8>, pending: u64 = 0, last_commit: u64 = 0,""",
    )
    blood._edit(
        source,
        "state: Machine {}, memory: move m,",
        "state: Machine {}, memory: move m, events: Vec.filled(52736, 0u8),",
    )
    # A frame can contain a commit and a second poll. Preserve each physical
    # poll and each commit separately, before any subsequent active slice.
    blood._edit(
        core / "cpu.blood",
        "env.button = env.memory.ram[IO+248]",
        """env.button = env.memory.ram[IO+248]
                    let count = std.bytes.load_u16_le(
                        env.memory.cart_ram, 32774
                    ).to_u64()
                    if count != env.last_commit || env.physical != 0 {
                        if env.pending >= 128 {
                            m.cpu.trap = true
                            break
                        }
                        let at = 412 * env.pending
                        env.events[at] = env.physical.to_u8()
                        env.events[at+1] = env.button
                        for j in 0..8 {
                            env.events[at+2+j] = (env.active >> (8*j)).to_u8()
                            env.events[at+10+j] = (env.full >> (8*j)).to_u8()
                        }
                        env.events.copy_from_slice(
                            at+18, env.memory.cart_ram, 32768, 394
                        )
                        env.pending += 1
                        env.active = 0
                        env.full = 0
                        env.last_commit = count
                    }""",
    )
    (root / "blood/arch/src/runner.blood").write_bytes(
        Path(__file__).with_name("runner.blood").read_bytes()
    )


def instrument(symbols: dict[str, int], runner: Path):
    blood.instrument(symbols, runner, configure=_events)
