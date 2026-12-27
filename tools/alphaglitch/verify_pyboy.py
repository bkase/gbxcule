"""Standalone Pokémon Red input replay from boot, without a save state or edits.

A JSON script is a list of [mask, frames], {"mask": n, "frames": n}, and
{"power_cycle": true} events. An object with "events" can also specify
"milestones" mapping absolute frame numbers to screenshot/log labels.
"""

import argparse
import json
from collections.abc import Callable
from hashlib import sha256
from importlib.metadata import version
from io import BytesIO
from pathlib import Path
from typing import Any

from pyboy import PyBoy

ROM = Path(__file__).resolve().parents[2] / "red.gb"
ROM_SHA256 = "5ca7ba01642a3b27b0cc0b5349b52792795b62d3ed977e98a09390659af96b7b"
BUTTONS = ["a", "b", "select", "start", "right", "left", "up", "down"]
FIELDS = {
    "cur_map": 0xD35E,
    "x": 0xD362,
    "y": 0xD361,
    "party_count": 0xD163,
    "bag_count": 0xD31D,
    "badges": 0xD356,
    "hof_flag": 0xD5A2,
    "text_box_id": 0xD125,
    "menu_cursor": 0xCC26,
    "menu_swap": 0xCC35,
    "save_status": 0xD088,
    "credits_mons": 0xCD3E,
}


def control_script() -> dict:
    """The audited cold-boot movie. Times include abbreviated LCD ticks."""
    mash = [[1, 4], [0, 6]]
    return {
        "events": (
            [[0x46, 700], [0, 15], [128, 5], [0, 15], [1, 5], [0, 70]]
            + mash * 310
            + [[0, 60], [8, 5], [0, 31]]
            + [[128, 5], [0, 7]] * 3
            + [[1, 5], [0, 195], [1, 5], [0, 18], {"power_cycle": True}]
            + mash * 90
        ),
        "milestones": {
            "5": "lcd-on",
            "66": "lcd-off",
            "78": "cartridge",
            "600": "title",
            "700": "clear-sram",
            "720": "clear-yes",
            "1300": "new-game-title",
            "1700": "oak-intro",
            "2500": "name",
            "3970": "bedroom",
            "4006": "start-menu",
            "4042": "save-selected",
            "4242": "save-yes",
            "4265": "save-interrupt",
            "4965": "continue",
            "5165": "expanded-party",
        },
    }


def parse_script(script) -> tuple[list[tuple[int, int] | None], dict[int, str]]:
    if isinstance(script, list):
        script = {"events": script}
    if not isinstance(script, dict) or set(script) - {"events", "milestones"}:
        raise ValueError("Expected a script list or an events/milestones object")
    raw = script.get("events")
    if not isinstance(raw, list) or not raw:
        raise ValueError("Expected a nonempty list of events")
    events: list[tuple[int, int] | None] = []
    marks: dict[int, str] = {}
    total = 0
    for i, event in enumerate(raw):
        if isinstance(event, dict) and set(event) == {"power_cycle"}:
            if event["power_cycle"] is not True:
                raise ValueError(f"Invalid power_cycle at event {i}")
            marks.setdefault(total, "power-cycle")
            events.append(None)
            continue
        if isinstance(event, dict) and set(event) == {"mask", "frames"}:
            mask, frames = event["mask"], event["frames"]
        elif isinstance(event, (tuple, list)) and len(event) == 2:
            mask, frames = event
        else:
            raise ValueError(f"Invalid event {i}")
        if type(mask) is not int or not 0 <= mask <= 255:
            raise ValueError(f"Invalid 8-bit mask at event {i}")
        if type(frames) is not int or frames < 1:
            raise ValueError(f"Expected positive frame count at event {i}")
        events.append((mask, frames))
        total += frames
        if "milestones" not in script:
            marks[total] = f"event-{i}"
    marks[total] = "final"
    milestones = script.get("milestones", {})
    if not isinstance(milestones, dict):
        raise ValueError("Expected a milestone object")
    for frame, label in milestones.items():
        if not 0 < int(frame) <= total or not isinstance(label, str) or not label:
            raise ValueError(f"Invalid milestone {frame!r}")
        marks[int(frame)] = label
    return events, marks


def registers(p: PyBoy) -> dict[str, int]:
    r = p.register_file
    return {
        "cycles": p._cycles(),
        "pc": r.PC,
        "sp": r.SP,
        "af": (r.A << 8) | r.F,
        "bc": (r.B << 8) | r.C,
        "de": (r.D << 8) | r.E,
        "hl": r.HL,
        **{key: p.memory[addr] for key, addr in FIELDS.items()},
    }


def _boot(image: bytes, sram: bytes | None):
    # BytesIO prevents PyBoy from reading or writing a neighbouring .ram file.
    p = PyBoy(
        BytesIO(image),
        window="null",
        cgb=False,
        sound_emulated=False,
        ram_file=None if sram is None else BytesIO(sram),
    )
    p.set_emulation_speed(0)
    return p


def _battery(p: Any) -> bytes:
    out = BytesIO()
    p.stop(save=True, ram_file=out)
    data = out.getvalue()
    if len(data) != 32768:
        raise RuntimeError(f"Unexpected SRAM length {len(data)}")
    return data


def replay(
    script,
    rom: Path = ROM,
    screenshots_dir: Path | None = None,
    *,
    on_frame: Callable | None = None,
    on_battery: Callable | None = None,
    render_frame: Callable[[int], bool] | None = None,
) -> dict:
    """Run an input movie using only buttons, ticks, and battery-backed resets."""
    events, marks = parse_script(script)
    image = rom.read_bytes()
    if version("pyboy") != "2.6.1" or sha256(image).hexdigest() != ROM_SHA256:
        raise ValueError("Expected PyBoy 2.6.1 and the audited red.gb image")
    if screenshots_dir:
        screenshots_dir.mkdir(parents=True, exist_ok=True)
    milestones, batteries = [], []
    total = frame = epoch = previous = 0
    p = _boot(image, None)

    def sample(label: str | None):
        if on_frame:
            on_frame(p, epoch, frame, previous, label)
        if label is None:
            return
        mem = p.memory
        record = {
            "label": label,
            "total_frame": total,
            "boot": epoch,
            "frame": frame,
            "mask": previous,
            **registers(p),
            "event_bits_set": sum(x.bit_count() for x in mem[0xD747:0xD887]),
            "lcdc": mem[0xFF40],
            "ly": mem[0xFF44],
            "div": mem[0xFF04],
            "tima": mem[0xFF05],
            "joyp": mem[0xFF00],
            "wram_sha256": sha256(bytes(mem[0xC000:0xE000])).hexdigest(),
            "vram_sha256": sha256(bytes(mem[0x8000:0xA000])).hexdigest(),
        }
        if screenshots_dir and frame:
            path = screenshots_dir / f"{total:08d}.png"
            p.screen.image.save(path)
            record["screenshot"] = str(path)
        milestones.append(record)

    def stop() -> bytes:
        data = _battery(p)
        batteries.append(
            {
                "boot": epoch,
                "frame": frame,
                "total_frame": total,
                "sha256": sha256(data).hexdigest(),
                "party_count": data[0x2F2C],
                "stored_checksum": data[0x3523],
                "expected_checksum": ~sum(data[0x2598:0x3523]) & 255,
            }
        )
        if on_battery:
            on_battery(epoch, data)
        return data

    try:
        sample("cold-boot")
        for event in events:
            if event is None:
                p = _boot(image, stop())
                epoch += 1
                previous = frame = 0
                sample("reboot")
                continue
            mask, duration = event
            for changed, send in (
                (previous & ~mask, p.button_release),
                (mask & ~previous, p.button_press),
            ):
                for bit, button in enumerate(BUTTONS):
                    if changed & (1 << bit):
                        send(button)
            previous = mask
            for _ in range(duration):
                frame += 1
                total += 1
                label = marks.get(total)
                render = bool(label and screenshots_dir) or bool(
                    render_frame and render_frame(total)
                )
                if not p.tick(1, render, False):
                    raise RuntimeError(f"PyBoy stopped unexpectedly at frame {total}")
                sample(label)
        final = stop()
    finally:
        p.stop(save=False)
    return {
        "pyboy": version("pyboy"),
        "rom_sha256": ROM_SHA256,
        "frames": total,
        "milestones": milestones,
        "batteries": batteries,
        "final_sram_sha256": sha256(final).hexdigest(),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("script", nargs="?", type=Path, help="default: audited movie")
    parser.add_argument("--rom", type=Path, default=ROM)
    parser.add_argument("--screenshots-dir", type=Path)
    parser.add_argument("--write-script", type=Path)
    parser.add_argument("--output", type=Path, help="write JSON here instead of stdout")
    args = parser.parse_args()
    script = json.loads(args.script.read_text()) if args.script else control_script()
    result = replay(script, args.rom, args.screenshots_dir)
    if args.write_script:
        args.write_script.write_text(json.dumps(script) + "\n")
    report = json.dumps(result, indent=2)
    if args.output:
        args.output.write_text(report + "\n")
    else:
        print(report)


if __name__ == "__main__":
    main()
