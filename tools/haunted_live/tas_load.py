"""Prepared Red 8F fixture and deterministic, one-mask-per-frame upload."""

from binascii import crc_hqx

from gbxcule.rl.haunted_sm83 import _Asm, _jp, _ld, _st, _word
from tools.haunted_live import harness as h
from tools.haunted_live import model
from tools.haunted_live import sm83 as hw

PARTY, BAG, SLOT3 = 0xD163, 0xD31D, 0xD322
READER, STAGING = 0xBD80, 0xBE80
ERROR, BANK = READER - 2, READER - 1
DELAY_FRAME = 0x20AF
COPY_DATA = 0x00B5
BANK_WRITE = SLOT3 + 28
RETURN = BANK_WRITE + 5
POLL = b"\xcd" + _word(DELAY_FRAME) + b"\xf0\xf8"

# Fixed destinations and sizes. The last two records stay in bank 1 until
# the checks pass. Corrupted headers cannot redirect writes or change when
# the receiver returns control to Red.
LAYOUT = (
    (1, hw.KEYS, 1280),
    (1, hw.COLUMNS, 16),
    (1, hw.QUERY, 37),
    (1, hw.SCORES, 640),
    (1, hw.KERNEL, 277),
    (1, hw.FRAME, 367),
    *((bank, hw.SWITCH, 64) for bank in range(4)),
    (1, STAGING, 29),
    (1, STAGING + 29, 10),
)


def _reader(layout: tuple[tuple[int, int, int], ...] = LAYOUT) -> bytes:
    a = _Asm(READER)
    a.emit(0x11, _word(0xFFFF))  # DE = CRC-16/CCITT-FALSE
    a.jump("layout", 0x21)
    a.label("record")
    a.emit(0x7E, 0xFE, 0xFF)
    a.jump("check", 0x28)
    a.emit(_st(BANK), 0x06, 5)  # bank and header size
    a.label("header")
    a.jump("read", 0xCD)
    a.emit(0xAE)  # XOR [HL]
    a.jump("same", 0x28)
    a.emit(_st(ERROR))  # sticky header error
    a.label("same")
    a.emit(0x23, 0x05)
    a.jump("header", 0x20)
    # Walk backwards from the next table entry. BC = length, HL = target.
    a.emit(0xE5, 0x2B, 0x3A, 0x47, 0x3A, 0x4F, 0x3A, 0x6E, 0x67)
    a.label("data")
    a.jump("read", 0xCD)
    # BC = $40xx, C = data. Only switch banks while executing from the Bag.
    a.emit(0xC5, 0x4F, 0x06, 0x40, _ld(BANK), 0xCD, _word(BANK_WRITE), 0xC1)
    a.emit(0x23, 0x0B, 0x78, 0xB1)
    a.jump("data", 0x20)
    a.emit(0xE1)
    a.jump("record", 0x18)

    a.label("check")
    a.jump("read", 0xCD)
    a.jump("read", 0xCD)
    # Flush the last pad value with a neutral frame before returning to Red.
    a.emit(0xCD, _word(DELAY_FRAME), 0xF3, _ld(ERROR), 0xB2, 0xB3)
    a.jump("done", 0x20)
    a.emit(0x21, _word(STAGING))
    for dest, size in ((hw.RELAY, 29), (hw.DMA, 10)):
        a.emit(0x11, _word(dest), 0x01, _word(size), 0xCD, _word(COPY_DATA))
    a.label("done")
    a.emit(0xAF, 0x06, 0x40, _jp(RETURN))  # back to enabled bank 0, EI, RET

    a.label("read")
    a.emit(POLL, 0xC5, 0xF5, 0xAA, 0x57, 0x06, 8)
    a.label("bit")
    a.emit(0xCB, 0x23, 0xCB, 0x12)  # SLA E, RL D
    a.jump("next", 0x30)
    a.emit(0x7A, 0xEE, 0x10, 0x57, 0x7B, 0xEE, 0x21, 0x5F)
    a.label("next")
    a.emit(0x05)
    a.jump("bit", 0x20)
    a.emit(0xF1, 0xC1, 0xC9)

    a.label("layout")
    for bank, addr, size in layout:
        a.emit(bank, _word(addr), _word(size))
    a.emit(0xFF)
    return a.finish()


# First two bytes initialize the error and bank cells on every upload.
LOADER = b"\0\0" + _reader()


def _bootstrap() -> bytes:
    a = _Asm(SLOT3)
    # Avoid a zero item ID or quantity. B = 10, HL = 0, then H = $40.
    a.emit(0x3E, 10, 0x47, 0xAF, 0x67, 0x6F, 0x70, 0x26, 0x40, 0x3C, 0x77)
    a.emit(0x21, _word(ERROR), 0x06, len(LOADER))
    a.label("load")
    a.emit(POLL, 0x22, 0x05)
    a.jump("load", 0x20)
    a.emit(_jp(READER))
    assert a.here == BANK_WRITE
    a.emit(0xF3, 0x02, 0x71, 0x3E, 1)  # DI, [BC] = bank, [HL] = C, A = 1
    assert a.here == RETURN
    a.emit(0x02, 0xFB, 0xC9)  # [BC] = A, EI, RET
    return a.finish()


BOOT = _bootstrap()


def _party(rom: bytes, trainer: bytes, trainer_id: bytes) -> bytes:
    """Five 44-byte party records with normal names, moves and level-100 stats."""
    order = bytes.fromhex("24 2E 22 18 02")
    party = bytearray(b"\x05" + order + b"\xff\0")
    names = bytearray()
    for species, dex, name, pp in zip(
        order,
        (16, 47, 95, 72, 115),
        ("PIDGEY", "PARASECT", "ONIX", "TENTACOOL", "KANGASKHAN"),
        (35, 35, 35, 30, 15),
        strict=True,
    ):
        pos = 0x383DE + 28 * (dex - 1)
        base = rom[pos : pos + 28]
        assert base[0] == dex
        exp = {0: 1000000, 3: 1059860, 5: 1250000}[base[19]]
        # DVs all 15. 52^2 HP stat experience adds 13 HP at level 100.
        hp = (2 * (base[1] + 15) + 13 + 110).to_bytes(2, "big")
        mon = bytearray([species]) + hp + bytes(2) + base[6:9]
        mon += bytes([base[15], 0, 0, 0]) + trainer_id + exp.to_bytes(3, "big")
        mon += (52**2).to_bytes(2, "big") + bytes(8) + bytes([255, 255])
        mon += bytes([pp, 0, 0, 0, 100]) + hp
        for stat in base[2:6]:
            mon += (2 * (stat + 15) + 5).to_bytes(2, "big")
        assert len(mon) == 44
        party += mon
        names += bytes(ord(c) - ord("A") + 0x80 for c in name).ljust(11, b"\x50")
    return bytes(party + bytes(44) + trainer * 5 + bytes(11) + names + bytes(11))


def prepare(state: bytes, *, save: bytes | None = None) -> bytes:
    """Prepare the Mart party and Bag, optionally with an intact Red battery."""
    rom = h.retail()
    ram = h.battery(state)
    if save is not None:
        ram = save
    if (save is not None or any(ram[h.MAIN])) and not h.valid_save(ram):
        raise ValueError("invalid save checksum")
    for bank, addr, size in (*LAYOUT, (1, ERROR, len(LOADER))):
        offset = bank * 8192 + addr - 0xA000
        if ram[offset : offset + size] not in (bytes(size), b"\xff" * size):
            raise ValueError("expected empty upload regions")
    w = h.WRAM - 0xC000
    if state[h.HRAM : h.HRAM + 10] != hw.STOCK_DMA or any(
        state[w + hw.RELAY : w + 0xDF00]
    ):
        raise ValueError("expected stock DMA and empty relay")
    if state[w + BAG : w + BAG + 4] != b"\x01\x46\x01\xff":
        raise ValueError("expected Oak's Parcel in the Mart fixture")
    data = bytearray(state)
    if save is not None:
        data[h.SRAM : -38] = save
    party = _party(rom, state[w + 0xD158 : w + 0xD163], state[w + 0xD359 : w + 0xD35B])
    data[w + PARTY : w + PARTY + len(party)] = party
    bag = bytes([2 + len(BOOT) // 2, 0x5D, 1, 0x46, 1]) + BOOT + b"\xff"
    data[w + BAG : w + BAG + len(bag)] = bag
    return bytes(data)


def _records(image: hw.Image) -> tuple[hw.Segment, ...]:
    return (
        *image.sram,
        hw.Segment(1, STAGING, image.relay),
        hw.Segment(1, STAGING + 29, image.dma),
    )


def stream(image: hw.Image) -> bytes:
    """Receiver, records with little-endian addresses and counts, big-endian CRC."""
    body = bytearray()
    for seg, expected in zip(_records(image), LAYOUT, strict=True):
        if (seg.bank, seg.address, len(seg.data)) != expected:
            raise ValueError("unexpected live image layout")
        body += bytes([seg.bank]) + _word(seg.address) + _word(len(seg.data)) + seg.data
    return LOADER + body + crc_hqx(body, 0xFFFF).to_bytes(2, "big")


def _tap(mask: int, rest: int) -> bytes:
    return bytes([mask]) * 3 + bytes(rest)


# Start remembers ITEM after the first use. The third A selects USE and
# the following frame is already data. Keep the two B presses closer than
# the scheduler's 10-poll capture-to-commit delay.
START = bytes(27) + _tap(8, 22)
USE = _tap(1, 31) + _tap(1, 19) + b"\x01"
MENU = START + _tap(128, 13) + USE
CLOSE = bytes(18) + _tap(2, 8) + _tap(2, 1)


def build_tas_tape(image: hw.Image, *, repeat: bool = False) -> bytes:
    """Open ITEM, use 8F, upload, close both menus and release all buttons."""
    return (START + USE if repeat else MENU) + stream(image) + CLOSE


def verify(
    state: bytes, trace: h.Trace, net: model.Model, *updates: model.Model
) -> tuple[h.Report, ...]:
    """Audit the continuous run offline, including disarms between uploads."""
    frames = trace.frames
    reports = []
    cursor = 0
    policies = (net, *updates)
    images = tuple(map(hw.build, policies))
    for policy, image in zip(policies, images, strict=True):
        start = cursor
        while cursor < len(frames) and frames[cursor].dma == hw.STOCK_DMA:
            if frames[cursor].gate or frames[cursor].joy != frames[cursor].mask:
                raise AssertionError(f"unexpected input before activation at {cursor}")
            cursor += 1
        if cursor == len(frames) or frames[cursor].dma != image.dma:
            raise AssertionError("missing or invalid activation")
        raw = bytes(f.joy for f in frames[start:cursor])
        if not raw.endswith(stream(image)):
            raise AssertionError("uploaded bytes differ from the requested image")
        initial = next(s.data for s in image.sram if s.address == hw.QUERY)
        if frames[cursor].private != initial or frames[cursor].gate:
            raise AssertionError("incorrect initial scheduler state")
        cursor += 1
        begin = cursor
        while cursor < len(frames):
            cursor += 1
            if frames[cursor - 1].dma == hw.STOCK_DMA:  # include the disarming poll
                break
        reports.append(h.verify_frames(policy, frames[begin:cursor], image.dma))
    if cursor != len(frames):
        raise AssertionError("unverified frames after disarm")
    if trace.timing:
        if trace.timing.callbacks != sum(r.polls for r in reports):
            raise AssertionError("Blood callback count differs from observed polls")
        if (trace.timing.uploads, trace.timing.copied) != (
            len(images),
            39 * len(images),
        ):
            raise AssertionError("incomplete 8F transfer or activation")

    # Compare the final battery to the original plus only the declared writes.
    # The last two records targeted bank 1, so the scratch bank byte holds 1.
    image = images[-1]
    expected = bytearray(h.battery(state))
    loader = hw.Segment(1, ERROR, b"\0\x01" + LOADER[2:])
    for seg in (*_records(image), loader):
        expected[seg.offset : seg.offset + len(seg.data)] = seg.data
    h.check_integrity(expected, trace.sram)
    relay = hw.RELAY - 0xC000
    if trace.wram[relay : relay + len(image.relay)] != image.relay:
        raise AssertionError("incorrect relay")
    return tuple(reports)
