"""Retail power-on input and the prepared 8F / active Box 1 handoff."""

import io
from itertools import groupby

from pyboy import PyBoy

from tools.haunted_live import harness as h
from tools.haunted_live import kanto_sm83 as k
from tools.haunted_live import tas_load as tas


def _masks(script: str) -> bytes:
    def expand(token: str) -> bytes:
        if "*" in token:
            count, pattern = token.split("*")
            return _masks(pattern.replace(",", " ")) * int(count)
        mask = dict(a=1, b=2, z=4, s=8, r=16, l=32, u=64, d=128, _=0)[token[0]]
        return bytes([mask]) * int(token[1:])

    return b"".join(map(expand, script.split()))


# From PyBoy DMG power-on, with its built-in boot ROM and no battery file.
# Pick the right ball, decline the nickname, Scratch once then use Growl.
# Losing to Squirtle keeps the genuine starter at level five.
POWER_ON = _masks("""
_400 165*a5,_20 r72 _15 u100 _80 9*b5,_25 r82 _15 u105 _85
r36 _95 d90 _24 l68 _12 d60 _80 r78 _16 u145 _40 85*a5,_20
12*b5,_20 r23 _12 u4 _16 24*a5,_20 b5 _37 r6 _18 20*a5,_20
52*b5,_20 d78 _30 67*a5,_20 a5 _45 d5 _25 440*a5,_20 d122 _90
l123 _17 u95 _12 r92 _20 u345 _16 r13 _20 u170 _20 l29 _20 u23 _20
r61 _20 u86 _20 l44 _20 u48 _20 r61 _20 u13 _20 r29 _20 u110 _20
l13 _20 u109 _20 l43 _20 u120 _20 l13 _20 u65 _20 l13 _20 u99 _20
u16 _20 r160 _20 u48 _90 36*a5,_20 6*b5,_20
""")

# SELECT is neutral to Red and inhibits autonomous decisions during PC use.
# The last 30 polls hold SELECT. Release *after* this tape.
CLEANUP = _masks("""
z30 d50 r22 d115 z25 d62 z20 l97 z22 u25 z120 u26 z50 r240 z20 u25 z30 a8
z145 a7 z85 a7 z85 a7 z85 a7 z85 a7 z85 a7 z85 a7 z85 a7 z205 a7 z85 a7
z85 d6 z30 a7 z85 a7 z85 a7 z205 a7 z100 a7 z85 a7 z85 a7 z205 a7 z100 a7
z85 a7 z85 a7 z205 a7 z100 a7 z85 a7 z85 a7 z205 a7 z100 a7 z85 a7 z85 a7
z205 a7 z100 b7 z50 d6 z25 a7 z165 a7 z130 a7 z120 d6 z25 a7 z110 a7 z175
a7 z115 b7 z100 u6 z30 a7 z125 d6 z30 a7 z190 a7 z125 b7 z60 b7 z60 b7
z60 l171 z30 d100 z30
""")


def charmander() -> bytes:
    """Generate a stock Mart snapshot solely by replaying the physical pad."""
    p = PyBoy(
        io.BytesIO(h.retail()), window="null", sound_emulated=False, log_level="ERROR"
    )
    try:
        p.set_emulation_speed(0)
        rival = False
        for mask, group in groupby(POWER_ON):
            if mask:
                key = h.BUTTONS[mask.bit_length() - 1]
                p.button_press(key)
            p.tick(len(list(group)), False, False)
            rival |= p.memory[0xD057] == 2
            if mask:
                p.button_release(h.BUTTONS[mask.bit_length() - 1])
        snapshot = io.BytesIO()
        p.save_state(snapshot)
        m = p.memory
        if not (
            rival
            and m[0xD057] == 0
            and m[0xD35E] == 42
            and bytes(m[0xD163:0xD166]) == b"\x01\xb0\xff"
            and m[0xD18C] == 5
            and m[0xD16D] == 19
            and bytes(m[0xD173:0xD177]) == b"\x0a\x2d\0\0"
            and m[0xD177:0xD179] == m[0xD359:0xD35B]
            and bytes(m[0xD31D:0xD321]) == b"\x01\x46\x01\xff"
        ):
            raise AssertionError("unexpected retail Charmander trajectory")
        return snapshot.getvalue()
    finally:
        p.stop(save=False)
        h.retail()


def prepare(mart: bytes) -> bytes:
    """Move the starter and Parcel to the PC before arranging the setup party."""
    ram = h.battery(mart)
    for bank, addr, size in k.RESERVED:
        at = bank * 8192 + addr - 0xA000
        if ram[at : at + size] not in (bytes(size), b"\xff" * size):
            raise ValueError("expected empty Kanto upload regions")
    data = bytearray(tas.prepare(mart))
    base = h.WRAM - 0xC000

    def take(address: int, size: int) -> bytes:
        return mart[base + address : base + address + size]

    def put(address: int, value: bytes) -> None:
        data[base + address : base + address + len(value)] = value

    if (
        take(0xD163, 1) != b"\1"
        or take(0xDA80, 1) != b"\0"
        or take(0xD53A, 4) != b"\x01\x14\x01\xff"
        or take(0xD18C, 1) != b"\5"
    ):
        raise ValueError("expected one level-5 starter, empty box and PC Potion")
    put(0xDA80, b"\1" + take(0xD16B, 1) + b"\xff")
    put(0xDA96, take(0xD16B, 33))
    put(0xDA99, take(0xD18C, 1))  # boxed level
    put(0xDD2A, take(0xD273, 11))
    put(0xDE06, take(0xD2B5, 11))
    # Keep the bootstrap in unused Bag storage, past the list terminator.
    put(0xD31D, b"\x01\x5d\x01\xff\0")
    put(0xD53A, b"\x02\x14\x01\x46\x01\xff")
    return bytes(data)


def verify(mart: bytes, wram: bytes) -> None:
    """Check party data, OT, nickname and both inventories after PC cleanup."""
    original = mart[h.WRAM : h.WRAM + 8192]
    species = original[0x1164]
    if not (
        wram[0x1163:0x1166] == bytes([1, species, 255])
        and wram[0x1A80:0x1A87] == bytes.fromhex("05 24 2e 22 18 02 ff")
        and wram[0x131D:0x1321] == bytes.fromhex("01 46 01 ff")
        and wram[0x153A:0x1540] == bytes.fromhex("02 14 01 5d 01 ff")
        and wram[0x1356] == 0
        and wram[0x135E] == 1
        and wram[0x1361:0x1363] == bytes([26, 23])
        and wram[0x118C] == 5
        and wram[0x1057] == 0
    ):
        raise AssertionError("incorrect release state")
    for start, size in (
        (0x116B, 3),
        (0x116F, 40),
        (0x1273, 11),
        (0x12B5, 11),
        (0x1359, 2),
    ):
        if wram[start : start + size] != original[start : start + size]:
            raise AssertionError(f"starter differs at {start:#x}")

    # Deposit writes the active level into the boxed-level byte.
    party = tas._party(h.retail(), original[0x1158:0x1163], original[0x1359:0x135B])
    for i in range(5):
        start = 8 + 44 * i
        record = bytearray(party[start : start + 33])
        record[3] = party[start + 33]
        at = 0x1A96 + 33 * i
        if record != wram[at : at + 33]:
            raise AssertionError(f"incorrect Box 1 record {i}")
    for start, at in ((8 + 44 * 6, 0x1D2A), (8 + 44 * 6 + 66, 0x1E06)):
        if party[start : start + 55] != wram[at : at + 55]:
            raise AssertionError("incorrect Box 1 names")
