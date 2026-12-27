"""Controller-only retail replay. All policy verification is post hoc."""

import io
import subprocess
from binascii import crc_hqx
from collections.abc import Iterator
from dataclasses import dataclass, field
from pathlib import Path
from tempfile import TemporaryDirectory

from gbxcule.rl.haunted_spec import ACTION_MASKS, extract_obs
from tools.haunted_live import harness as h
from tools.haunted_live import kanto_model as km
from tools.haunted_live import kanto_sm83 as k
from tools.haunted_live import sm83 as hw
from tools.haunted_live import tas_load as tas

BADGES = ("brock", "misty", "surge", "erika", "koga", "sabrina", "blaine", "giovanni")
LEAGUE = {245: "lorelei", 246: "bruno", 247: "agatha", 113: "lance", 120: "champion"}
ITEMS = (
    "lift_key",
    "silph_scope",
    "flute",
    "teeth",
    "hm03",
    "hm04",
    "card_key",
    "secret_key",
)
AREAS = {
    199: "hideout",
    142: "tower",
    148: "tower_7f",
    149: "fuji_house",
    23: "route12",
    24: "route13",
    25: "route14",
    26: "route15",
    7: "fuchsia",
    220: "safari_zone",
    222: "secret_house",
    155: "warden",
    181: "silph",
    212: "silph_7f",
    235: "silph_11f",
    0: "pallet_return",
    8: "cinnabar",
    165: "mansion",
    108: "victory_1f",
    194: "victory_2f",
    198: "victory_3f",
    9: "indigo",
    174: "indigo_center",
    118: "hall_room",
}


@dataclass
class Replay:
    raw: bytes
    sram: bytes
    wram: bytes
    elapsed_m: int
    timing: h.Timing | None = None
    mapper: bytes = b""
    reload_peak_m: int = 0
    release_wram: bytes = b""

    def frames(
        self, *, include_events: bool = False
    ) -> Iterator[tuple[bytes, bytes, bytes, bytes]]:
        f = io.BytesIO(self.raw)
        while tag := f.read(1):
            screen = f.read(2213) if tag == b"\1" else b""
            # Blood appends 16 bytes of spectator data after the DMA hook.
            status = f.read(37 if self.timing else 21)
            private = f.read(53)
            ring = f.read(256) if f.read(1) == b"\1" else b""
            yield status if include_events else status[:21], private, screen, ring


def blood(
    state: bytes,
    tape: bytes,
    runner: Path,
    *,
    release: int = 0,
    lcd: Path | None = None,
) -> Replay:
    """Optionally export scanlines for the frames marked in lcd/sample."""
    h.retail()
    with TemporaryDirectory() as tmp:
        p = Path(tmp)
        (p / "state").write_bytes(state)
        (p / "tape").write_bytes(tape)
        raw = subprocess.check_output(
            [
                runner,
                h.ROM,
                p / "state",
                p / "tape",
                p / "sram",
                p / "wram",
                str(release),
                p / "release",
                *([lcd / "sample", lcd] if lcd is not None else []),
            ]
        )
        h.retail()
        frames, _, line = raw.rpartition(b"! ")
        *counts, bank, enabled, reload_peak, elapsed = map(int, line.split())
        return Replay(
            frames,
            (p / "sram").read_bytes(),
            (p / "wram").read_bytes(),
            elapsed,
            h.Timing(*counts),
            bytes((bank, enabled)),
            reload_peak,
            (p / "release").read_bytes() if release else b"",
        )


def pyboy(state: bytes, tape: bytes) -> Replay:
    raw = bytearray()
    with h.emulator(state) as p:
        start = p._cycles()
        m = p.memory
        last = 0
        for mask in tape:
            if mask != last:
                for j, key in enumerate(h.BUTTONS):
                    if (mask ^ last) & (1 << j):
                        (p.button_press if mask & (1 << j) else p.button_release)(key)
                last = mask
            prior = m[1, k.COMMITS]
            capture = m[hw.DMA] == 0xF5 and not (
                mask or m[1, k.PHASE] or m[1, k.MODE] or m[1, k.DELAY]
            )
            raw.append(int(capture))
            if capture:
                raw.extend(m[r] for r in (0xFF40, 0xFF43, 0xFF42, 0xFF4B, 0xFF4A))
                raw.extend(m[0x9800:0xA000])
                raw.extend(m[0xFE00:0xFEA0])
            p.tick(1, False, False)
            items = m[0xD31E:0xD346][: 2 * min(20, m[0xD31D]) : 2]
            flags = sum(1 << j for j, item in enumerate((70, 63, 196)) if item in items)
            raw.extend(
                m[i]
                for i in (
                    0xD35E,
                    0xD362,
                    0xD361,
                    0xD057,
                    0xD74B,
                    0xD74E,
                    0xD356,
                    0xD18C,
                )
            )
            raw.extend([flags + 8 * (15 in m[0xD173:0xD177]), m[0xFFF8], m[0xFFF9]])
            raw.extend(m[hw.DMA : hw.DMA + 10])
            raw.extend(m[1, k.STATE : k.STATE + 53])
            commit = prior != m[1, k.COMMITS] and m[hw.DMA] == 0xF5
            raw.append(int(commit))
            if commit:
                raw.extend(m[1, k.RING : k.RING + 256])
        elapsed = (p._cycles() - start) // 4
        out = io.BytesIO()
        p.save_state(out)
        end = out.getvalue()
    return Replay(
        bytes(raw),
        h.battery(end),
        end[h.WRAM : h.WRAM + 8192],
        elapsed,
        mapper=end[h.SRAM - 3 : h.SRAM - 1],
    )


@dataclass
class Report:
    frames: int
    commits: int = 0
    polls: int = 0
    captures: int = 0
    swaps: int = 0
    rejections: int = 0
    overrides: int = 0
    battles: int = 0
    released_overrides: int = 0
    sampled_non_argmax: int = 0
    complete_irq_m: int = 0
    milestones: dict[str, int] = field(default_factory=dict)
    confirmations: list[int] = field(default_factory=list, repr=False)
    decision_frames: list[int] = field(default_factory=list, repr=False)


def _events(events: dict[str, int], i: int, status: bytes, previous: bytes) -> None:
    """Observe Red after the frame. These bytes never enter the NumPy policy."""
    area, _, _, battle, oak, script, badges, _, flags = status[:9]
    if area == 40 and oak & 32 and script == 3 and not flags & 1:
        events.setdefault("parcel", i)
    for bit, name in enumerate(BADGES):
        if badges & (1 << bit):
            events.setdefault(name, i)
    for bit, name in ((2, "ticket"), (4, "hm01"), (8, "cut")):
        if flags & bit:
            events.setdefault(name, i)
    if len(status) == 21 or "erika" not in events:
        return
    items, party, movement, field_flags, snorlax, boss, teams, hi, lo = status[22:31]
    for bits, names in (
        (items, ITEMS),
        (party, ("rhyhorn", "lapras", "surf", "strength")),
    ):
        for bit, name in enumerate(names):
            if bits & (1 << bit):
                events.setdefault(name, i)
    if area in AREAS:
        events.setdefault(AREAS[area], i)
    if previous and previous[3] == 2 and not battle and (hi or lo):
        if area == 212:
            events.setdefault("silph_rival", i)
        if area == 33 and badges == 255:
            events.setdefault("route22_rival", i)
    if area == 235 and boss & 128:
        events.setdefault("silph_giovanni", i)
    if area == 23 and snorlax & 128:
        events.setdefault("snorlax", i)
    if area == 32 and movement == 2:
        events.setdefault("surf_crossing", i)
    if (
        area in (108, 194, 198)
        and field_flags & 1
        and previous
        and previous[0] == area
        and not previous[25] & 1
    ):
        events.setdefault(AREAS[area] + "_strength", i)
    if area in LEAGUE and badges == 255:
        j = tuple(LEAGUE).index(area)
        if battle == 2:
            events.setdefault(LEAGUE[area] + "_battle", i)
        if status[31 + j] & 2:
            events.setdefault(LEAGUE[area], i)
    if area == 118 and teams == 1 and badges == 255:
        events.setdefault("hall_of_fame", i)
        if status[36]:
            events.setdefault("hall_record", i)


@dataclass(frozen=True)
class Example:
    observation: bytes
    state: km.State
    decision: km.Decision
    number: int
    frame: int


def observation(screen: bytes, previous: int) -> bytes:
    regs = bytearray(76)
    for r, b in zip((64, 67, 66, 75, 74), screen[:5], strict=True):
        regs[r] = b
    return extract_obs(
        bytes(6144) + screen[5:2053], screen[2053:], regs, previous, compact=True
    ).tobytes()


HALL = slice(0x598, 0x1858)


def hall_record(wram: bytes) -> bytes:
    """Reconstruct Red's first 96-byte team solely from the final party."""
    count = wram[0x1163]
    if not 1 <= count <= 6 or wram[0x1164 + count] != 255:
        raise AssertionError("invalid Hall of Fame party")
    record = bytearray(6 * 16)
    for j in range(count):
        mon = 0x116B + 44 * j
        nickname = 0x12B5 + 11 * j
        species = wram[0x1164 + j]
        if wram[mon] != species:
            raise AssertionError("party species mismatch")
        record[16 * j : 16 * j + 13] = (
            bytes((species, wram[mon + 33])) + wram[nickname : nickname + 11]
        )
    if count < 6:
        record[16 * count] = 255
    return bytes(record)


def _integrity(
    before: bytes,
    after: bytes,
    net: km.Section,
    image: hw.Image,
    partial: bool,
    installed: bool,
    inducted: bytes = b"",
) -> None:
    expected = bytearray(before)
    if inducted:
        # Only the first team in a previously empty Hall. Do not exempt
        # unused bytes in its record, other teams, the save or any PC box.
        if any(before[HALL]) or len(inducted) != 96:
            raise AssertionError("expected a first Hall of Fame entry")
        expected[HALL.start : HALL.start + 96] = inducted
    # Red itself redraws its sprites in bank 0. The Blood bus probe traps
    # even temporary writes by the model to these buffers.
    allowed = [(0, 0xA000, 0x498), (1, k.STATE, 64 + 256 + 256)]
    allowed.extend((b, k.LOCAL, 19) for b in (0, 2, 3))
    if partial:
        allowed.extend(k.WEIGHTS)
    loader = hw.Segment(1, tas.ERROR, b"\0\1" + k.LOADER[2:])
    records = image.sram if installed else (*tas._records(image), loader)
    for s in records:
        expected[s.offset : s.offset + len(s.data)] = s.data
    data = net.serialize()
    for b, p, n in k.WEIGHTS:
        start = 8192 * b + p - 0xA000
        expected[start : start + n] = data[:n]
        data = data[n:]
    for b, p, n in allowed:
        start = 8192 * b + p - 0xA000
        expected[start : start + n] = after[start : start + n]
    if after != expected:
        at = next(
            i for i, (x, y) in enumerate(zip(after, expected, strict=True)) if x != y
        )
        raise AssertionError(
            f"unexpected SRAM write {at // 8192}:{0xA000 + at % 8192:#x}"
        )
    if any(before[h.MAIN]) and not h.valid_save(after):
        raise AssertionError("invalid battery checksum")


def verify(
    state: bytes,
    tape: bytes,
    trace: Replay,
    net: km.Section,
    *,
    examples: list[Example] | None = None,
    release: int = 0,
) -> Report:
    """Independently simulate the scheduler and audit all observed commits."""
    image = k.build(net)
    report = Report(len(tape))
    recurrent = km.State(net.contexts[0].code)
    installed = state[h.HRAM : h.HRAM + 10] == image.dma
    before = h.battery(state)
    offset = 8192 + k.STATE - 0xA000
    prev = before[offset : offset + 53]
    initial = next(s.data[:53] for s in image.sram if s.address == k.STATE)
    if installed and prev != initial:
        raise AssertionError("bad initial state")
    pending = None
    current = b""
    rx = bytearray()
    mode = phase = chord = disarm = last_battle = 0
    delay = hw.WARMUP
    active = activated = installed
    partial = False
    last_status = b""
    for i, (mask, (status, s, screen, ring)) in enumerate(
        zip(tape, trace.frames(include_events=True), strict=True), 1
    ):
        battle, joy, gate = status[3], status[9], status[10]
        dma = status[11:21]
        if i <= release and (battle or report.commits):
            raise AssertionError(f"early battle or autonomous decision at {i}")
        if i > release and (
            status[:9] != last_status[:9] or status[21:] != last_status[21:]
        ):
            _events(report.milestones, i, status, last_status)
        last_status = status
        report.battles += int(bool(battle) and not last_battle)
        last_battle = battle
        if not active:
            if trace.timing and status[21]:
                report.milestones.setdefault("8f", i)
            if dma == image.dma:
                active = activated = True
                report.milestones.setdefault("activation", i)
                if s != initial or gate:
                    raise AssertionError(f"unexpected activation at {i}")
                if tape[: i - 1] != k.upload(net)[: -len(tas.CLOSE)]:
                    raise AssertionError("unexpected initial upload")
            elif dma != hw.STOCK_DMA or (not activated and (joy != mask or gate)):
                raise AssertionError(f"invalid DMA or boot input at {i}")
            prev = s
            continue
        if prev[12] == s[12]:
            if s != prev:
                raise AssertionError(f"changed state without poll at {i}")
            continue
        if s[12] != (prev[12] + 1) % 256 or s[13] != mask:
            raise AssertionError(f"missed physical poll at {i}")
        report.polls += 1
        output = 0
        if mode == k.RECEIVE:
            rx.append(mask)
            if len(rx) == km.SIZE + 2:
                mode = k.CONFIRM
        elif mode == k.CONFIRM:
            try:
                incoming = km.Section.parse(bytes(rx[:-2]))
                accepted = (
                    mask == 0
                    and crc_hqx(rx, 65535) == 0
                    and incoming.number == (net.number + 1) % 65536
                    and incoming.lookup(recurrent.code) is not None
                )
            except ValueError:
                incoming = None
                accepted = False
            if accepted and incoming is not None:
                mode = k.ACTIVE
                net = incoming
                report.swaps += 1
                report.confirmations.append(i)
                partial = False
            else:
                mode = k.WAITING
                report.rejections += 1
        elif mask == km.CHORD:
            phase = disarm = delay = 0
            pending = None
            if mode == k.WAITING:
                chord += 1
                if chord == 8:
                    chord = 0
                    rx.clear()
                    mode = k.RECEIVE
                    partial = True
        elif mask:
            chord = phase = delay = 0
            pending = None
            disarm = disarm + 1 if mask == hw.DISARM else 0
            report.overrides += 1
            report.released_overrides += int(i > release)
            output = mask & ~hw.SELECT
        elif disarm >= hw.DISARM_POLLS:
            active = False
        elif delay:
            delay -= 1
        elif mode == k.ACTIVE or phase:
            if phase == 0:
                report.captures += 1
                current = screen
                pending = km.forward(net, km.capture(screen[:2053]), recurrent)
                if pending.query != s[16:32]:
                    raise AssertionError(
                        f"frame {i} capture {pending.query.hex()} != {s[16:32].hex()}"
                    )
            if phase == 20:
                if pending is None:
                    raise AssertionError("commit without capture")
                if examples is not None:
                    obs = observation(current, recurrent.history()[0])
                    examples.append(Example(obs, recurrent, pending, net.number, i))
                recurrent = pending.state
                report.commits += 1
                report.decision_frames.append(i)
                scores = memoryview(pending.logits).cast("b")
                report.sampled_non_argmax += int(scores[pending.action] < max(scores))
                if i <= release or int.from_bytes(s[46:48], "little") != recurrent.code:
                    raise AssertionError(f"early or incorrect latch at {i}")
                if (
                    s[32] != pending.matches + 1
                    or s[33] != pending.row
                    or s[38:46] != pending.logits
                    or s[15] != pending.action
                    or ring != recurrent.ring
                ):
                    raise AssertionError(
                        f"decision mismatch at {i}, row {s[33]} vs {pending.row}"
                    )
                if net.lookup(recurrent.code) is None:
                    mode = k.WAITING
            if phase >= 20:
                assert pending is not None
                output = ACTION_MASKS[pending.action]
            phase = (phase + 1) % k.PERIOD
        if not mask:
            disarm = chord = 0
        words = tuple(int.from_bytes(s[j : j + 2], "little") for j in range(0, 8, 2))
        if words != (recurrent.code, recurrent.seed, recurrent.commits, net.number):
            raise AssertionError(f"recurrent mismatch at {i}, {words}")
        if (s[8], s[9], s[11], s[14], joy, gate) != (
            8 * (recurrent.commits % 32),
            phase,
            mode,
            output,
            output,
            128 * int(active),
        ):
            raise AssertionError(
                f"frame {i} scheduler {s.hex()}, wanted {phase} {mode} {output}"
            )
        if dma != (image.dma if active else hw.STOCK_DMA):
            raise AssertionError(f"DMA mismatch at {i}")
        prev = s
    if trace.timing:
        t = trace.timing
        # The CPU monitor times vector entry through RETI. SM83 interrupt
        # dispatch before the first vector instruction costs another 5 M.
        report.complete_irq_m = t.max_irq_m + 5
        if (
            report.complete_irq_m >= 17556
            or t.max_callback_m >= 17556
            or t.callbacks < report.polls
        ):
            raise AssertionError(f"invalid Blood timing {t}")
    if not activated:
        raise AssertionError("missing activation")
    if report.polls and trace.sram[offset + 64 : offset + 320] != recurrent.ring:
        raise AssertionError("corrupt final history ring")
    inducted = b""
    if "hall_record" in report.milestones:
        if not all(name in report.milestones for name in LEAGUE.values()):
            raise AssertionError("Hall of Fame without all five League victories")
        inducted = hall_record(trace.wram)
    _integrity(before, trace.sram, net, image, partial, installed, inducted)
    return report
