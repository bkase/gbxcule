"""Instrument only the scratch Blood build, observing Red's Joypad return.

A frame boundary can fall partway through the SM83 commit or miss the poll
entirely. Copy telemetry on return to ROM0, outside the emulated address space.
"""

from pathlib import Path


def replace(path, old, new):
    data = path.read_text()
    if data.count(old) != 1:
        raise RuntimeError(f"Unexpected Blood source in {path}")
    path.write_text(data.replace(old, new))


def main():
    if not Path.cwd().name.startswith("select."):
        raise RuntimeError("Run build_cpu.sh in its temporary directory")
    core = Path("blood/gbxcule_core/src")
    cli = Path("blood/gbxcule_cli/src/main.blood")
    replace(core / "core.blood", "3 => 8, _ => 0", "3 => 8, 8 => 4, 9 => 4, _ => 0")
    replace(core / "core.blood", "7 => 1, _ => 0", "7 => 1, 9 => 1, _ => 0")
    replace(
        cli,
        'a > 7 { fail Invalid { arg: "action exceeds 7"',
        'a > 9 { fail Invalid { arg: "action exceeds 9"',
    )
    replace(
        core / "core.blood",
        "pub struct Env {",
        """pub struct Env {
    raw: u64 = 0, physical: u64 = 0, joy: u8 = 0, polls: u64 = 0,
    telemetry: Vec<u8>,""",
    )
    replace(
        core / "core.blood",
        "state: Machine {}, memory: move m,",
        """state: Machine {}, memory: move m,
        telemetry: Vec.filled(394, 0u8),""",
    )
    replace(
        core / "cpu.blood",
        "    while r.pc - lo < size {",
        """    while r.pc - lo < size {
        if r.pc == 0x3fa6 || r.pc == 0x195 { break }""",
    )
    replace(
        core / "cpu.blood",
        "            let delayed = m.cpu.ime_delay",
        """            if m.cpu.pc == 0x3fa6 { env.raw = m.cpu.a | m.cpu.b }
            if m.cpu.pc == 0x195 && env.memory.cart_ram.len() >= 33162 {
                env.polls += 1
                env.physical = env.raw
                env.joy = env.memory.ram[IO+248]
                env.telemetry.copy_from_slice(0, env.memory.cart_ram, 32768, 394)
            }
            let delayed = m.cpu.ime_delay""",
    )
    # In the test executable only, use --json for a sparse JSONL stream.
    # This avoids several gigabytes of CPU snapshots per long experiment.
    replace(
        cli,
        "    let timing = match o.schedule.timing {",
        r"""    if o.json && !o.cuda && o.count == 1 {
        let polls = 0u64
        let last = 0u64
        for i in 0..o.steps {
            v.actions[0] = rows[i]
            v.step(o.schedule)
            let e = v.envs[0]
            if e.state.cpu.trap { fail Invalid { arg: "CPU trap" } }
            if e.polls == polls || e.telemetry[0] != 72 { continue }
            polls = e.polls
            let d = e.telemetry[6].to_u64() + 256 * e.telemetry[7].to_u64()
            if d == last && e.physical == 0 { continue }
            last = d
            let data = std.enc.hex_str(e.telemetry)
            let w = std.enc.hex_str(e.memory.ram[o.wram_lo..o.wram_hi])
            std.sys.Stdio.write_out("[$i,${e.physical},${e.joy},\"$data\",\"$w\"]\n")?
        }
        return
    }
    let timing = match o.schedule.timing {""",
    )
    replace(
        cli,
        "std.enc.hex_str(e.memory.cart_ram[o.cart_lo..o.cart_hi])",
        "std.enc.hex_str(e.telemetry)",
    )
    replace(
        cli,
        r"\"joy_input\":${e.memory.ram[gbxcule_core.IO+248]}",
        r"\"joy_input\":${e.joy},\"polls\":${e.polls},\"physical\":${e.physical}",
    )


if __name__ == "__main__":
    main()
