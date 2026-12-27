"""Deterministic SM83 code and sparse memory image for retail Red.

The sole caller is Red's VBlank ISR (IME already clear). It has just finished
its tile map transfers. Leave the original return PC, ROM bank and interrupt
handling alone. Entry uses eight extra bytes of game stack for saved AF, BC,
HL and a return address. Inference and the joypad poll use the private stack.
"""

from dataclasses import dataclass

from gbxcule.rl.haunted_sm83 import _Asm, _jp, _ld, _set, _st, _word
from gbxcule.rl.haunted_spec import ACTION_MASKS
from tools.haunted_live.model import WIDTH, Model

KEYS, COLUMNS, QUERY = 0xA000, 0xA500, 0xA510
BEST, WINNER, NEXT, LIMIT, ACTION, LOGITS = range(0xA520, 0xA526)
PHASE, DELAY, CHORD, PHYSICAL, OUTPUT, POLLS, COMMITS = range(0xA52D, 0xA534)
STATE_END = COMMITS + 2
GAME_SP = 0xA540
SY, SX, WY, WX, BG, WIN = range(0xA542, 0xA548)
SCORES = 0xB524
KERNEL, FRAME = 0xB800, 0xB915
STACK, SWITCH, BANK_ID = 0xBF80, 0xBFC0, 0xBFFF
RELAY, DMA = 0xDEE2, 0xFF80
STOCK_DMA = bytes.fromhex("3E C3 E0 46 3E 28 3D 20 FD C9")
READ_JOYPAD = 0x015F
SELECT = 4
DISARM = SELECT | 2  # Hold SELECT+B, then release both.
DISARM_POLLS = 16
PERIOD, COMMIT, HOLD, WARMUP = 28, 10, 8, 30

# Half-open CPU address ranges. Bank 0 has three 7x7 one-bit sprites, a
# $100-byte gap and 50 teams of six 16-byte entries. Each PC bank has six
# $462-byte boxes and seven checksum bytes.
OCCUPIED = (
    ((0xA000, 0xA498), (0xA598, 0xB858)),
    ((0xA598, 0xB524),),
    ((0xA000, 0xBA53),),
    ((0xA000, 0xBA53),),
)


@dataclass(frozen=True)
class Segment:
    bank: int
    address: int
    data: bytes

    def __post_init__(self) -> None:
        end = self.address + len(self.data)
        if not (0 <= self.bank < 4 and 0xA000 <= self.address < end <= 0xC000):
            raise ValueError("invalid MBC3 segment")
        if any(self.address < b and a < end for a, b in OCCUPIED[self.bank]):
            raise ValueError("overlap with occupied SRAM")

    @property
    def offset(self) -> int:
        return 8192 * self.bank + self.address - 0xA000


@dataclass(frozen=True)
class Image:
    """Sparse writes in CPU address space. Install SRAM and relay before DMA."""

    sram: tuple[Segment, ...]
    relay: bytes
    dma: bytes
    symbols: dict[str, int]


def _kernel() -> _Asm:
    """One reset, eight ten-row calls, one readout. No game or I/O reads."""
    a = _Asm(KERNEL)
    a.label("init")
    a.emit(0xAF, _st(BEST), _st(NEXT), 0xC9)
    a.label("slice")
    # C = current row, HL = keys + 16*C, DE = query.
    a.emit(_ld(NEXT), 0x4F, 0xC6, 10, _st(LIMIT), 0x69, 0x26, 0)
    a.emit(b"\x29" * 4, 0x7C, 0xC6, KEYS >> 8, 0x67, 0x16, QUERY >> 8)
    a.label("row")
    # B = 1 + number of matches, so even zero hits beats reset's 0.
    a.emit(0x06, 1, 0x1E, QUERY & 255)
    for _ in range(WIDTH):
        a.emit(0x1A, 0x1C, 0xBE, 0x23, 0x20, 1, 0x04)
    a.emit(_ld(BEST), 0xB8)
    a.jump("keep", 0x30)  # JR NC preserves the first maximum
    a.emit(0x78, _st(BEST), 0x79, _st(WINNER))
    a.label("keep")
    a.emit(0x0C, _ld(LIMIT), 0xB9)
    a.jump("row", 0xC2)
    a.emit(0x79, _st(NEXT), 0xC9)

    a.label("head")
    a.emit(_ld(WINNER), 0x6F, 0x26, 0, 0x29, 0x29, 0x29)
    a.emit(0x11, _word(SCORES), 0x19, 0x11, _word(LOGITS))
    # Copy all eight scores while finding the first unsigned maximum in B:C.
    a.emit(0x0E, 0, 0x2A, 0x12, 0x1C, 0x47)
    for j in range(1, 8):
        a.emit(0x2A, 0x12, 0x1C, 0xB8, 0x38, 5, 0x28, 3, 0x0E, j, 0x47)
    a.emit(0x79, _st(ACTION), 0xC9)
    return a


def _capture(a: _Asm) -> None:
    """Convert the serialized column numbers to screen coordinates on SM83."""
    a.label("capture")
    shift = bytes([0x0F] * 3 + [0xE6, 31])  # RRCA x3, AND 31
    a.emit(0xF0, 0x42, shift, _st(SY), 0xF0, 0x43, shift, _st(SX))
    a.emit(0xF0, 0x4B, 0xD6, 7, 0x30, 1, 0xAF, shift, _st(WX))
    # WY=255 makes the unsigned row test fail for a disabled window.
    a.emit(0xF0, 0x40, 0xE6, 32, 0x3E, 255)
    a.jump("store_wy", 0x28)
    a.emit(0xF0, 0x4A, shift)
    a.label("store_wy")
    a.emit(_st(WY))
    for bit, dest in ((8, BG), (64, WIN)):
        a.emit(0xF0, 0x40, 0xE6, bit, 0x3E, 0x98, 0x28, 2, 0x3E, 0x9C, _st(dest))
    a.emit(0x11, _word(COLUMNS))
    a.label("tile")
    # B = 2*(index//10)+1, C = 2*(index%10)
    a.emit(0x1A, 0x06, 255)
    a.label("div10")
    a.emit(0x04, 0x04, 0xD6, 10)
    a.jump("div10", 0x30)
    a.emit(0xC6, 10, 0x87, 0x4F)
    # Try (row-WY, col-WX), leaving the original coordinates intact on borrow.
    a.emit(0x21, _word(WY), 0x78, 0x96)
    a.jump("background", 0x38)
    a.emit(0x2C, 0x47, 0x79, 0x96)
    a.jump("window", 0x30)
    a.emit(_ld(WY), 0x80, 0x47)  # restore B on horizontal miss
    a.label("background")
    a.emit(_ld(SX), 0x81, 0xE6, 31, 0x4F)
    a.emit(_ld(SY), 0x80, 0xE6, 31, 0x47, _ld(BG))
    a.jump("address", 0x18)
    a.label("window")
    a.emit(0x4F, _ld(WIN))
    a.label("address")
    # HL = map + B*32 + C. STAT gates bus access only, never a model input.
    a.emit(0x68, 0x26, 0, b"\x29" * 5, 0x84, 0x67, 0x7D, 0xB1, 0x6F)
    a.label("accessible")
    a.emit(0xF0, 0x41, 0xE6, 2)
    a.jump("accessible", 0x20)
    # Query and column indices are in the same page, exactly 16 bytes apart.
    a.emit(0x7E, 0xCB, 0xE3, 0x12, 0xCB, 0xA3, 0x1C, 0x7B, 0xFE, WIDTH)
    a.jump("tile", 0x20)
    a.emit(0xC9)


def _scheduler(kernel: _Asm) -> _Asm:
    a = _Asm(FRAME)
    a.label("frame")
    # hDisableJoypadPolling is 0 in normal play, 1 during SGB packets.
    # Reserve $80 for "already polled". Red still owns the SGB case.
    a.emit(0xF0, 0xF9, 0xE6, 0x7F, 0xC0)
    a.emit(0x3E, 0x80, 0xE0, 0xF9, 0xCD, _word(READ_JOYPAD))
    a.emit(0xF0, 0xF8, _st(PHYSICAL), 0xA7)
    a.jump("human", 0xC2)
    a.emit(_ld(CHORD), 0xFE, DISARM_POLLS)
    a.jump("disarm", 0xCA)
    a.emit(0xAF, _st(CHORD), 0x21, _word(DELAY), 0x7E, 0xA7)
    a.jump("advance", 0x28)
    a.emit(0x35)
    a.jump("neutral", 0x18)
    a.label("advance")
    # Read the current phase into B, pre-increment the next phase modulo PERIOD.
    a.emit(_ld(PHASE), 0x47, 0x3C, 0xFE, PERIOD, 0x20, 1, 0xAF, _st(PHASE))
    a.emit(0x78, 0xA7)
    a.jump("begin", 0x28)
    a.emit(0xFE, 9)
    a.jump("slice_rows", 0x38)
    a.jump("readout", 0x28)
    a.emit(0xFE, COMMIT + HOLD)
    a.jump("neutral", 0x30)
    a.emit(0xFE, COMMIT)
    a.jump("held", 0x20)
    a.emit(0x21, _word(COMMITS), 0x34, 0x20, 2, 0x2C, 0x34)
    a.label("held")
    a.emit(_ld(ACTION), 0x6F, 0x26, 0)
    a.jump("masks", 0x11)  # LD DE, masks
    a.emit(0x19, 0x7E)
    a.jump("publish", 0x18)
    a.label("begin")
    a.jump("capture", 0xCD)
    a.emit(0xCD, _word(kernel.labels["init"]))
    a.jump("neutral", 0x18)
    a.label("slice_rows")
    a.emit(0xCD, _word(kernel.labels["slice"]))
    a.jump("neutral", 0x18)
    a.label("readout")
    a.emit(0xCD, _word(kernel.labels["head"]))
    a.label("neutral")
    a.emit(0xAF)
    a.label("publish")
    a.emit(0xE0, 0xF8, _st(OUTPUT), 0x21, _word(POLLS), 0x34, 0xC9)

    a.label("human")
    # Invalidate both a pending head and a hold. Releasing starts at capture.
    a.emit(0x47, 0xAF, _st(PHASE), _st(DELAY), _st(ACTION))
    a.emit(0xCD, _word(kernel.labels["init"]), 0x21, _word(CHORD))
    a.emit(0x78, 0xFE, DISARM)
    a.jump("reset_chord", 0x20)
    a.emit(0x7E, 0xFE, DISARM_POLLS)
    a.jump("forward", 0x28)
    a.emit(0x34)
    a.jump("forward", 0x18)
    a.label("reset_chord")
    a.emit(0x36, 0)
    a.label("forward")
    a.emit(0x78, 0xE6, 255 ^ SELECT)
    a.jump("publish", 0x18)

    a.label("disarm")
    # DMA is over. Restore all ten bytes before clearing the poll gate.
    a.jump("stock", 0x21)  # LD HL, stock
    a.emit(0x11, _word(DMA), 0x06, len(STOCK_DMA))
    a.label("copy")
    a.emit(0x2A, 0x12, 0x1C, 0x05)
    a.jump("copy", 0x20)
    a.emit(0xAF, 0xE0, 0xF9, _st(CHORD))
    a.jump("publish", 0x18)
    a.label("masks")
    a.emit(bytes(ACTION_MASKS))
    a.label("stock")
    a.emit(STOCK_DMA)
    _capture(a)
    return a


def _switcher(frame: int = FRAME, stack: int = SWITCH, game_sp: int = GAME_SP) -> bytes:
    """Identical instruction stream on both sides of every bank change."""
    a = _Asm(SWITCH)
    # B = pre-enable ID ($ff if gated), C = true ID after enabling.
    a.emit(0xE5, _ld(BANK_ID), 0x4F, _set(0x4000, 1))
    a.emit(0x08, _word(game_sp), 0x31, _word(stack))  # LD [nn],SP / LD SP,nn
    a.emit(0xC5, 0xD5, 0xCD, _word(frame), 0xD1, 0xC1)
    a.emit(_ld(game_sp), 0x6F, _ld(game_sp + 1), 0x67, 0xF9, 0xE1)
    # INC $ff wraps to zero. Return A=0 or $0a so the WRAM relay can
    # restore the gate after the last instruction fetch from SRAM.
    a.emit(0x79, _st(0x4000), 0x78, 0x3C, 0xC8, 0x3E, 10, 0xC9)
    return a.finish()


def build(model: Model) -> Image:
    kernel = _kernel()
    scheduler = _scheduler(kernel)
    switch = _switcher()
    if kernel.here != FRAME or scheduler.here > STACK or SWITCH + len(switch) > BANK_ID:
        raise ValueError("SM83 code exceeds its SRAM allocation")
    relay, dma = activation()
    state = bytearray(STATE_END - QUERY)
    state[DELAY - QUERY] = WARMUP
    segments = (
        Segment(1, KEYS, model.keys.tobytes()),
        Segment(1, COLUMNS, model.columns),
        Segment(1, QUERY, bytes(state)),
        Segment(1, SCORES, model.scores.tobytes()),
        Segment(1, KERNEL, kernel.finish()),
        Segment(1, FRAME, scheduler.finish()),
        *(Segment(i, SWITCH, switch.ljust(63, b"\0") + bytes([i])) for i in range(4)),
    )
    return Image(segments, relay, dma, kernel.labels | scheduler.labels)


def activation() -> tuple[bytes, bytes]:
    # PUSH AF, JP relay. The relay supplies C3 and CALLs the six-byte DMA
    # tail. INC A / JR NZ wraps after 61 iterations (243 M before RET).
    dma = b"\xf5" + _jp(RELAY) + bytes.fromhex("E0 46 3C 20 FD C9")
    relay = _Asm(RELAY)
    relay.emit(0x3E, 0xC3, 0xCD, _word(DMA + 4))
    # Enter after VBlank, in mode 0 or 2. A frame boundary therefore never
    # splits the poll or exposes a partially updated query to a frame observer.
    relay.label("wait")
    relay.emit(0xF0, 0x41, 0x0F)
    relay.jump("wait", 0x38)
    relay.emit(0xC5, _ld(BANK_ID), 0x47, _set(0, 10))
    relay.emit(0xCD, _word(SWITCH), _st(0), 0xC1, 0xF1, 0xC9)
    if relay.here > 0xDF00 or len(dma) != len(STOCK_DMA):
        raise ValueError("relay or DMA overflow")
    return relay.finish(), dma
