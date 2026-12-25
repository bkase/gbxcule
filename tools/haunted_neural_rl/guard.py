"""Trap on policy access to game WRAM or its echo in the scratch Blood build."""

from pathlib import Path

from tools.haunted_wave1.instrument import main, replace

if __name__ == "__main__":
    main()
    bus = Path("blood/gbxcule_core/src/bus.blood")
    for op in (
        "return mem.ram[WRAM + (a & 8191)].to_u64()",
        "mem.ram[WRAM + (a & 8191)] = value.to_u8()",
    ):
        replace(
            bus,
            op,
            f"""if m.banks.rom1_off >= 1048576 ||
           (m.cpu.pc >= 0x3fa6 && m.cpu.pc < 0x4000) {{
            m.cpu.trap = true
        }}
        {op}""",
        )
    # register_run bypasses read8/write8 on direct accesses (including
    # stack, LD [HL], CB and echo). Force scalar bus transactions throughout
    # the policy and ROM0 trampoline, leaving normal game code accelerated.
    cpu = bus.with_name("cpu.blood")
    replace(
        cpu,
        "if r.pc == 0x3fa6 || r.pc == 0x195 { break }",
        """if banks.rom1_off >= 1048576 || (r.pc >= 0x3fa6 && r.pc < 0x4000)
            || r.pc == 0x195 { break }""",
    )
    replace(
        bus,
        "mem.ram[IO+70] = v.to_u8()",
        """if v >= 192 && v < 254 && (m.banks.rom1_off >= 1048576 ||
                (m.cpu.pc >= 0x3fa6 && m.cpu.pc < 0x4000)) {
                m.cpu.trap = true
            }
            mem.ram[IO+70] = v.to_u8()""",
    )
