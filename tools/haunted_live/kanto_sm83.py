"""SM83 resident inference and fixed-address 4 KiB weight transport.

The only WRAM code is the shared Phase 2 DMA relay. The scheduler, including
the incremental receiver, runs with IME clear on a private bank 1 stack.
"""

from binascii import crc_hqx

from gbxcule.rl.haunted_sm83 import _Asm, _jp, _ld, _set, _st, _word
from gbxcule.rl.haunted_spec import ACTION_MASKS, gumbel_table
from tools.haunted_live import kanto_model as km
from tools.haunted_live import sm83 as hw
from tools.haunted_live import tas_load as tas

BASE, DIRECTORY, STATE, RING, SCRATCH, STACK = (
    0xA000,
    0xA020,
    0xA160,
    0xA1A0,
    0xA2A0,
    0xA3A0,
)
CODE, SEED, COMMITS, NUMBER = range(STATE, STATE + 8, 2)
HEAD, PHASE, CHORD, MODE, POLLS, PHYSICAL, OUTPUT, ACTION = range(STATE + 8, STATE + 16)
QUERY = STATE + 16
BEST, WINNER, NEXT, LIMIT, END, BANK = range(STATE + 32, STATE + 38)
LOGITS = STATE + 38
NEW_CODE, NEW_ACTION = STATE + 46, STATE + 50
ERROR, DELAY = STATE + 51, STATE + 52
GAME_SP = SCRATCH
SY, SX, WY, WX, BG, WIN = range(SCRATCH + 2, SCRATCH + 8)
CRC, POS, TARGET, COUNT, POINTER = range(SCRATCH + 8, SCRATCH + 18, 2)
SEGMENT = SCRATCH + 18
FRAME, NOISE = 0xB524, 0xBC00
LOCAL, WRITE, READ, RETURN, KERNEL = 0xBF00, 0xBF13, 0xBF19, 0xBF1D, 0xBF23
ACTIVE, WAITING, RECEIVE, CONFIRM = range(4)
PERIOD, HOLD = 28, 8
WEIGHTS = ((1, BASE, km.DIRECTORY), *((b, p, n * 26) for b, p, n in km.BANKS))
LAYOUT = (
    *WEIGHTS,
    (1, STATE, 64),
    (1, FRAME, tas.ERROR - FRAME),
    *((i, LOCAL, 256) for i in range(4)),
    (1, tas.STAGING, 29),
    (1, tas.STAGING + 29, 10),
)
LOADER = b"\0\0" + tas._reader(LAYOUT)
RESERVED = (*LAYOUT, (1, RING, 256), (1, SCRATCH, 256), (1, tas.ERROR, len(LOADER)))
assert sum(n for _, _, n in RESERVED) == 8072 and len(LOADER) == len(tas.LOADER)


def _kernel() -> _Asm:
    """A=bank, HL=key pointer, C=global row. Inclusive ties keep the old row."""
    a = _Asm(KERNEL)
    a.emit(_st(0x4000), 0x16, LOCAL >> 8)
    a.label("row")
    a.emit(6, 1, 0x1E, 0)
    # A miss takes a taken JR. A match takes JR (untaken) + INC B.
    a.emit(bytes([0x1A, 0x1C, 0xBE, 0x23, 0x20, 1, 0x04]) * 16)
    a.emit(_ld(LOCAL + 16), 0xB8)
    a.jump("keep", 0x30)
    a.emit(0x78, _st(LOCAL + 16), 0x79, _st(LOCAL + 17))
    a.jump("tail", 0x18)
    a.label("keep")
    a.emit(bytes([0x1A]) * 6)  # balance the winner update
    a.label("tail")
    a.emit(0x0C, _ld(LOCAL + 18), 0xB9)
    a.jump("row", 0xC2)
    a.emit(_jp(RETURN))
    assert len(a.finish()) == 154
    return a


def _tail(bank: int) -> bytes:
    # The stack is live only in bank 1. Never push/pop between the two
    # mapper writes. All four tails are identical except for the final ID.
    a = _Asm(WRITE)
    a.emit(_st(0x4000), 0x71)  # [HL] = C
    a.jump("return", 0x18)
    assert a.here == READ
    a.emit(_st(0x4000), 0x46)  # B = [HL]
    a.label("return")
    assert a.here == RETURN
    a.emit(_set(0x4000, 1), 0xC9)
    assert a.here == KERNEL
    a.emit(_kernel().finish())
    body = a.finish().rjust(a.here - LOCAL, b"\0").ljust(hw.SWITCH - LOCAL, b"\0")
    body += hw._switcher(FRAME, STACK, GAME_SP)
    return body.ljust(255, b"\0") + bytes([bank])


def _lookup(a: _Asm) -> None:
    """DE=context, return HL at first row index, carry on missing context."""
    a.label("lookup")
    a.emit(_ld(BASE + 5), 0x47, 0x21, _word(DIRECTORY))
    a.label("search")
    a.emit(0x2A, 0xBB)
    a.jump("miss_low", 0x20)
    a.emit(0x7E, 0xBA)
    a.jump("found", 0x28)
    a.label("miss_low")
    a.emit(0x7D, 0xC6, 19, 0x6F, 0x30, 1, 0x24, 0x05)
    a.jump("search", 0x20)
    a.emit(0x37, 0xC9)
    a.label("found")
    a.emit(0x23, 0xC9)  # equal comparison cleared carry


def _capture(a: _Asm) -> None:
    a.label("capture")
    a.emit(_ld(CODE), 0x5F, _ld(CODE + 1), 0x57)
    a.jump("lookup", 0xCD)
    a.jump("wait", 0xDA)
    a.emit(0x2A, _st(NEXT), 0x47, 0x2A, 0x80, _st(END), 0xAF, _st(BEST), _st(WINNER))
    a.emit(0xE5)
    shift = bytes([0x0F] * 3 + [0xE6, 31])
    a.emit(0xF0, 0x42, shift, _st(SY), 0xF0, 0x43, shift, _st(SX))
    a.emit(0xF0, 0x4B, 0xD6, 7, 0x30, 1, 0xAF, shift, _st(WX))
    a.emit(0xF0, 0x40, 0xE6, 32, 0x3E, 255)
    a.jump("store_wy", 0x28)
    a.emit(0xF0, 0x4A, shift)
    a.label("store_wy")
    a.emit(_st(WY))
    for bit, dest in ((8, BG), (64, WIN)):
        a.emit(0xF0, 0x40, 0xE6, bit, 0x3E, 0x98, 0x28, 2, 0x3E, 0x9C, _st(dest))
    a.emit(0xD1, 0x21, _word(QUERY))
    a.label("feature")
    a.emit(0xE5, 0x1A, 0xD6, km.HISTORY)
    a.jump("tile", 0x38)
    # HEAD indexes the next write, in bytes. The 8-bit subtraction wraps.
    a.emit(
        0x3C,
        0x87,
        0x87,
        0x87,
        0x47,
        _ld(HEAD),
        0x90,
        0x6F,
        0x26,
        0,
        0x01,
        _word(RING),
        0x09,
        0x7E,
    )
    a.jump("store", 0x18)
    a.label("tile")
    a.emit(0xC6, km.HISTORY, 0x87, 0x6F, 0x26, 0)
    a.jump("cells", 0x01)
    a.emit(0x09, 0x2A, 0x47, 0x4E)  # B=row C=col
    a.emit(0x21, _word(WY), 0x78, 0x96)
    a.jump("background", 0x38)
    a.emit(0x2C, 0x47, 0x79, 0x96)
    a.jump("window", 0x30)
    a.emit(_ld(WY), 0x80, 0x47)
    a.label("background")
    a.emit(_ld(SX), 0x81, 0xE6, 31, 0x4F, _ld(SY), 0x80, 0xE6, 31, 0x47, _ld(BG))
    a.jump("address", 0x18)
    a.label("window")
    a.emit(0x4F, _ld(WIN))
    a.label("address")
    a.emit(0x68, 0x26, 0, b"\x29" * 5, 0x84, 0x67, 0x7D, 0xB1, 0x6F)
    a.label("accessible")
    a.emit(0xF0, 0x41, 0xE6, 2)
    a.jump("accessible", 0x20)
    a.emit(0x7E)
    a.label("store")
    a.emit(0xE1, 0x22, 0x13, 0x7D, 0xFE, (QUERY + 16) & 255)
    a.jump("feature", 0x20)
    a.jump("neutral")


def _select_bank(a: _Asm, head: bool) -> None:
    """Select the key or output tables by global row, with local index in A."""
    for i, (bank, addr, n) in enumerate(km.BANKS):
        if i < 2:
            a.emit(0xFE, n)
            a.jump(f"later{head}{i}", 0x30)
        a.emit(0x47, _set(BANK, bank), 0x78)
        if head:
            a.emit(0x11, _word(addr + 16 * n), 0x01, _word(addr + 24 * n))
        else:
            a.emit(0x11, _word(addr), 0x0E, sum(v[2] for v in km.BANKS[: i + 1]))
        if i < 2:
            a.jump(f"ready{head}", 0x18)
            a.label(f"later{head}{i}")
            a.emit(0xD6, n)
    a.label(f"ready{head}")


def _compare(a: _Asm) -> None:
    a.label("compare")
    a.emit(_ld(NEXT))
    _select_bank(a, False)
    # HL=key, limit=min(next+8, bank end, context end)
    a.emit(0x6F, 0x26, 0, b"\x29" * 4, 0x19, 0xE5)
    a.emit(
        _ld(END),
        0xB9,
        0x30,
        1,
        0x4F,
        _ld(NEXT),
        0xC6,
        8,
        0xB9,
        0x38,
        1,
        0x79,
        _st(LIMIT),
    )
    a.emit(0x21, _word(LOCAL), 0x11, _word(QUERY))
    a.label("copy_query")
    a.emit(0x1A, 0x4F, _ld(BANK), 0xCD, _word(WRITE), 0x1C, 0x2C, 0x7D, 0xFE, 18)
    a.jump("copy_query", 0x20)
    a.emit(_ld(LIMIT), 0x4F, _ld(BANK), 0xCD, _word(WRITE))
    a.emit(0xE1, _ld(NEXT), 0x4F, _ld(BANK), 0xCD, _word(KERNEL), 0x79, _st(NEXT))
    a.emit(0x21, _word(LOCAL + 16))
    for dest in (BEST, WINNER):
        a.emit(_ld(BANK), 0xCD, _word(READ), 0x78, _st(dest), 0x2C)
    a.jump("neutral")

    a.label("readout")
    a.emit(_ld(WINNER))
    _select_bank(a, True)
    # Row i owns 8 consecutive signed logits and one 16-bit next latch.
    a.emit(0x6F, 0x26, 0, 0x29, 0xE5, 0x29, 0x29, 0x19, 0xC5, 0x11, _word(LOGITS))
    a.emit(0x0E, 8)
    a.jump("read_bytes", 0xCD)
    a.emit(0xC1, 0xE1, 0x09, 0x0E, 2)
    a.jump("read_bytes", 0xCD)
    a.emit(_set(PHASE, 20))
    a.jump("neutral")
    a.label("read_bytes")
    a.emit(_ld(BANK), 0xCD, _word(READ), 0x78, 0x12, 0x23, 0x1C, 0x0D)
    a.jump("read_bytes", 0x20)
    a.emit(0xC9)


def _commit(a: _Asm) -> None:
    """Run all eight xorshift16 draws and update the ring only on commit."""
    a.label("commit")
    # Both addends are biased by 128. Compare their full 9-bit sum.
    a.emit(
        _ld(SEED),
        0x4F,
        _ld(SEED + 1),
        0x47,
        0x11,
        0,
        0,
        0xAF,
        _st(NEW_ACTION),
        _st(POS),
    )
    a.label("draw")
    a.emit(0x60, 0x69, bytes([0x29]) * 7, 0x7C, 0xA8, 0x47, 0x7D, 0xA9, 0x4F)
    a.emit(0x78, 0xCB, 0x3F, 0xA9, 0x4F, 0xA8, 0x47)
    a.emit(
        _ld(POS),
        0xC6,
        LOGITS & 255,
        0x6F,
        0x26,
        LOGITS >> 8,
        0x7E,
        0xEE,
        128,
        0x68,
        0x26,
        NOISE >> 8,
        0x86,
        0x6F,
        0x3E,
        0,
        0xCE,
        0,
        0x67,
    )
    a.emit(0x7B, 0x95, 0x7A, 0x9C)
    a.jump("keep_draw", 0x30)
    a.emit(0x54, 0x5D, _ld(POS), _st(NEW_ACTION))
    a.jump("next_draw", 0x18)
    a.label("keep_draw")
    a.emit(bytes(12))  # 12 M, balanced branch
    a.label("next_draw")
    a.emit(0x21, _word(POS), 0x34, 0x7E, 0xFE, 8)
    a.jump("draw", 0x20)
    a.emit(0x79, _st(SEED), 0x78, _st(SEED + 1))
    a.emit(_ld(NEW_CODE), _st(CODE), 0x5F, _ld(NEW_CODE + 1), _st(CODE + 1), 0x57)
    a.jump("lookup", 0xCD)
    a.emit(0x30, 5, _set(MODE, WAITING))
    a.emit(0x21, _word(COMMITS), 0x34, 0x20, 2, 0x2C, 0x34)
    a.emit(
        _ld(HEAD),
        0x6F,
        0x26,
        0,
        0xC6,
        8,
        _st(HEAD),
        0x11,
        _word(RING),
        0x19,
        _ld(NEW_ACTION),
        _st(ACTION),
        0x22,
        0x11,
        _word(QUERY),
        bytes([0x1A, 0x22, 0x1C]) * 7,
    )
    a.label("held")
    a.emit(_ld(ACTION), 0x6F, 0x26, 0)
    a.jump("masks", 0x11)
    a.emit(0x19, 0x7E)
    a.jump("publish")


def _scheduler(a: _Asm) -> None:
    a.label("frame")
    a.emit(
        0xF0, 0xF9, 0xE6, 127, 0xC0, 0x3E, 128, 0xE0, 0xF9, 0xCD, _word(hw.READ_JOYPAD)
    )
    # Erased SRAM is not necessarily zero. Clear the action ring once.
    a.emit(_ld(DELAY), 0xFE, hw.WARMUP)
    a.jump("poll", 0x20)
    a.emit(0x21, _word(RING), 0x06, 0, 0xAF)
    a.label("clear")
    a.emit(0x22, 0x05)
    a.jump("clear", 0x20)
    a.label("poll")
    a.emit(0xF0, 0xF8, _st(PHYSICAL), 0x47, _ld(MODE), 0xFE, RECEIVE)
    a.jump("receive", 0xCA)
    a.jump("confirm", 0xD2)
    a.emit(0x78, 0xFE, km.CHORD)
    a.jump("chord", 0xCA)
    a.emit(0xA7)
    a.jump("human", 0xC2)
    a.emit(_ld(CHORD), 0xFE, hw.DISARM_POLLS)
    a.jump("disarm", 0xCA)
    a.emit(0xAF, _st(CHORD), 0x21, _word(DELAY), 0x7E, 0xA7)
    a.jump("run", 0x28)
    a.emit(0x35)
    a.jump("neutral", 0x18)
    a.label("run")
    # Keep publishing the triggering action for its full hold. An absent
    # code then blocks captures until a validated transfer is confirmed.
    a.emit(_ld(PHASE), 0x47, 0xA7)
    a.jump("advance", 0x20)
    a.emit(_ld(MODE), 0xA7)
    a.jump("neutral", 0x20)
    a.label("advance")
    a.emit(0x78, 0x3C, 0xFE, PERIOD, 0x20, 1, 0xAF, _st(PHASE), 0x78, 0xA7)
    a.jump("capture", 0xCA)
    a.emit(0xFE, 20)
    a.jump("commit", 0xCA)
    a.jump("held", 0xD2)
    a.emit(_ld(NEXT), 0x21, _word(END), 0xBE)
    a.jump("compare", 0xC2)
    # Wait through unused slices for a fixed 28-poll cadence.
    a.emit(0x78, 0xFE, 19)
    a.jump("readout", 0xCA)
    a.label("neutral")
    a.emit(0xAF)
    a.label("publish")
    a.emit(0xE0, 0xF8, _st(OUTPUT), 0x21, _word(POLLS), 0x34, 0xC9)

    a.label("human")
    a.emit(0xAF, _st(PHASE), _st(DELAY), _st(BEST), _st(NEXT))
    a.emit(0x78, 0xFE, hw.DISARM)
    a.jump("reset_chord", 0x20)
    a.emit(_ld(CHORD), 0xFE, 128, 0x38, 1, 0xAF, 0xFE, hw.DISARM_POLLS)
    a.jump("forward", 0x28)
    a.emit(0x3C)
    a.jump("save_chord", 0x18)
    a.label("reset_chord")
    a.emit(0xAF)
    a.label("save_chord")
    a.emit(_st(CHORD))
    a.label("forward")
    a.emit(0x78, 0xE6, 255 ^ hw.SELECT)
    a.jump("publish", 0x18)
    a.label("disarm")
    a.jump("stock", 0x21)
    a.emit(0x11, _word(hw.DMA), 0x06, len(hw.STOCK_DMA))
    a.label("copy")
    a.emit(0x2A, 0x12, 0x1C, 0x05)
    a.jump("copy", 0x20)
    a.emit(0xAF, 0xE0, 0xF9, _st(CHORD))
    a.jump("publish", 0x18)
    a.label("masks")
    a.emit(bytes(ACTION_MASKS))
    a.label("stock")
    a.emit(hw.STOCK_DMA)


def _receiver(a: _Asm) -> None:
    a.label("chord")
    a.emit(0xAF, _st(PHASE), _st(DELAY), _ld(MODE), 0xA7)
    a.jump("cancel_disarm", 0xCA)  # reserved even during active play
    # Use the high half of the counter for the reload prefix, so SELECT+B
    # cannot contribute to the eight consecutive SELECT+START polls.
    a.emit(_ld(CHORD), 0xFE, 128, 0x30, 2, 0x3E, 128, 0x3C, _st(CHORD), 0xFE, 136)
    a.jump("neutral", 0xC2)
    a.emit(
        0xAF,
        _st(CHORD),
        _st(ERROR),
        _st(SEGMENT),
        _st(POS),
        _st(POS + 1),
        0x3D,
        _st(CRC),
        _st(CRC + 1),
        _set(MODE, RECEIVE),
        _set(POINTER, 52),
    )
    a.jump("record")
    a.label("receive")
    # DE = CRC, B = bit count. Include the two big-endian check bytes.
    a.emit(_ld(CRC), 0x5F, _ld(CRC + 1), 0xA8, 0x57, 0x06, 8)
    a.label("bit")
    a.emit(0xCB, 0x23, 0xCB, 0x12)
    a.jump("skip_xor", 0x30)
    a.emit(0x7A, 0xEE, 0x10, 0x57, 0x7B, 0xEE, 0x21, 0x5F)
    a.jump("bit_done", 0x18)
    a.label("skip_xor")
    a.emit(bytes(10))
    a.label("bit_done")
    a.emit(0x05)
    a.jump("bit", 0x20)
    a.emit(0x7B, _st(CRC), 0x7A, _st(CRC + 1))
    a.emit(_ld(SEGMENT), 0xFE, 4)
    a.jump("trailer", 0xD2)
    a.emit(
        _ld(TARGET),
        0x6F,
        _ld(TARGET + 1),
        0x67,
        _ld(PHYSICAL),
        0x4F,
        _ld(BANK),
        0xCD,
        _word(WRITE),
        0x23,
        0x7D,
        _st(TARGET),
        0x7C,
        _st(TARGET + 1),
    )
    # Validate directory entries incrementally, never walk an unchecked
    # record count or compute a destination from the incoming weights.
    a.emit(_ld(SEGMENT), 0xA7)
    a.jump("count", 0x20)
    a.emit(0x11, _word(POINTER), 0x1A, 0x3D, 0x12)
    a.jump("count", 0x20)
    a.emit(0x3E, 20, 0x12, _ld(POS), 0x3C, _st(POS), 0x47, _ld(BASE + 5), 0xB8)
    a.jump("count", 0x38)
    a.emit(0x11, _word(65536 - 18), 0x19, 0x2A, 0x47, 0x2A, 0xA7)
    a.jump("invalid", 0x28)
    a.emit(0x80)
    a.jump("invalid", 0x38)
    a.emit(0xFE, 145)
    a.jump("invalid", 0x30)
    a.emit(0x06, 16)
    a.label("column")
    a.emit(0x2A, 0xFE, km.HISTORY + 32)
    a.jump("invalid", 0x30)
    a.emit(0x05)
    a.jump("column", 0x20)
    a.jump("count", 0x18)
    a.label("invalid")
    a.emit(_set(ERROR, 1))
    a.label("count")
    a.emit(
        _ld(COUNT),
        0x6F,
        _ld(COUNT + 1),
        0x67,
        0x2B,
        0x7D,
        _st(COUNT),
        0x7C,
        _st(COUNT + 1),
        0xB5,
    )
    a.jump("neutral", 0xC2)
    a.emit(0x21, _word(SEGMENT), 0x34, 0x7E, 0xFE, 4)
    a.jump("neutral", 0xCA)
    a.label("record")
    a.emit(_ld(SEGMENT), 0x6F, 0x26, 0, 0x29, 0x29, 0x85, 0x6F)
    a.jump("weights", 0x11)
    a.emit(0x19)
    for dst in (BANK, TARGET, TARGET + 1, COUNT, COUNT + 1):
        a.emit(0x2A, _st(dst))
    a.jump("neutral")
    a.label("weights")
    for bank, address, n in WEIGHTS:
        a.emit(bank, _word(address), _word(n))
    a.label("trailer")
    a.emit(0x3C, _st(SEGMENT), 0xFE, 6)
    a.jump("neutral", 0xC2)
    a.emit(_set(MODE, CONFIRM))
    a.jump("neutral")
    a.label("confirm")
    a.emit(_ld(ERROR), 0xB0, 0x21, _word(CRC), 0xB6, 0x2C, 0xB6)
    a.jump("reject", 0x20)
    a.emit(0x21, _word(BASE))
    for v in b"HK\1":
        a.emit(0x2A, 0xFE, v)
        a.jump("reject", 0x20)
    a.emit(_ld(NUMBER), 0x5F, _ld(NUMBER + 1), 0x57, 0x13, 0x2A, 0xBB)
    a.jump("reject", 0x20)
    a.emit(0x2A, 0xBA)
    a.jump("reject", 0x20)
    a.emit(0x7E, 0x3D, 0xFE, km.SLOTS)
    a.jump("reject", 0x30)
    a.emit(_ld(CODE), 0x5F, _ld(CODE + 1), 0x57)
    a.jump("lookup", 0xCD)
    a.jump("reject", 0x38)
    a.emit(_ld(BASE + 3), _st(NUMBER), _ld(BASE + 4), _st(NUMBER + 1), 0xAF, _st(MODE))
    a.jump("neutral")
    a.label("reject")
    a.emit(_set(ERROR, 1))
    a.label("wait")
    a.emit(_set(MODE, WAITING), 0xAF, _st(PHASE))
    a.jump("neutral")


def _runtime() -> _Asm:
    a = _Asm(FRAME)
    _scheduler(a)
    _lookup(a)
    _capture(a)
    _compare(a)
    _commit(a)
    _receiver(a)
    a.label("cancel_disarm")
    a.emit(_st(CHORD))  # A = ACTIVE = 0
    a.jump("neutral")
    a.label("cells")
    a.emit(bytes(i for pair in km.CELLS for i in pair))
    if a.here > NOISE:
        raise ValueError(f"code ends at {a.here:#x}, overlapping noise")
    a.emit(bytes(NOISE - a.here), bytes(v + 128 for v in gumbel_table(km.SCALE)))
    a.emit(bytes(tas.ERROR - a.here))
    return a


def build(section: km.Section) -> hw.Image:
    runtime = _runtime()
    state = bytearray(64)
    state[:4] = _word(section.contexts[0].code) + _word(km.SEED)
    state[6:8] = _word(section.number)
    state[DELAY - STATE] = hw.WARMUP
    data = section.serialize()
    segments = []
    for bank, address, size in WEIGHTS:
        segments.append(hw.Segment(bank, address, data[:size]))
        data = data[size:]
    segments.extend(
        (hw.Segment(1, STATE, bytes(state)), hw.Segment(1, FRAME, runtime.finish()))
    )
    segments.extend(hw.Segment(bank, LOCAL, _tail(bank)) for bank in range(4))
    relay, dma = hw.activation()
    return hw.Image(tuple(segments), relay, dma, runtime.labels | {"kernel": KERNEL})


def upload(section: km.Section) -> bytes:
    body = bytearray()
    for seg, layout in zip(tas._records(build(section)), LAYOUT, strict=True):
        if (seg.bank, seg.address, len(seg.data)) != layout:
            raise ValueError("invalid Kanto image layout")
        body += bytes([seg.bank]) + _word(seg.address) + _word(len(seg.data)) + seg.data
    return (
        tas.MENU + LOADER + body + crc_hqx(body, 0xFFFF).to_bytes(2, "big") + tas.CLOSE
    )
