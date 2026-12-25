"""Compile a gated, banked neural extension of the frozen ternary experts."""

import hashlib
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from gbxcule.rl import haunted_sm83 as hw
from gbxcule.rl.haunted_sm83 import _Asm, _jp, _ld, _set, _st, _word
from gbxcule.rl.haunted_spec import OBS_SIZE, load_checkpoint
from gbxcule.rl.haunted_verify import Cartridge
from tools.haunted_wave2 import DEFAULT
from tools.haunted_wave2.link import ShipLink

from . import CHECKPOINT, ROM
from .model import BASE, DIM, GAIN, HIDDEN, LATCHES, STATE_GAIN, pack, unpack

QUERY, WINNER = 0xA750, 0xA752
ENTRY = 0x6800
# Two bytes in disconnected state channels. The scratch copy is discarded
# automatically if a physical poll interrupts before the atomic publication.
BITS, PENDING = hw.STATE, hw.NEXT_STATE


def delay(n):
    # Constant cost in M-cycles on the private computation stack.
    return bytes([0xC5, 0xC1]) * (n // 7) + bytes(n % 7)


def similarity(key):
    # B = dot(one_hot(OBS), sparse key). JR NZ / INC B costs three
    # M-cycles for either sign. No tile or feature index lives in the linker.
    code = bytearray([0x06, 0])
    for column, token in key:
        code += _ld(hw.OBS + int(column)) + bytes([0xFE, token, 0x20, 1, 0x04])
    return bytes(code)


class NeuralLink(ShipLink):
    def __init__(self, cfg, t, weights):
        super().__init__(cfg, t, 24, 0.17, 61, 20, use_tables=True)
        self.weights = weights
        self.slot = None
        self.recovery_slot = None
        self.recovery_layer = False

    def project(self, name, src, dst, *idx):
        self.recovery_layer = name == "up" and idx == (
            0,
            int(self.weights["recover_expert"]),
        )
        super().project(name, src, dst, *idx)
        self.recovery_layer = False

    def driver(self):
        super().driver()
        live = np.flatnonzero(self.live).tolist()
        assert live[:6] == list(range(96, 102))
        copy = b"".join(
            _ld(hw.NEXT_STATE + j) + b"\xee\x80" + _st(hw.STATE + j) for j in live
        )
        origin = self.banks[0].index(copy) + hw.BANK
        end = origin + 6 + 5 * self.cfg.d_model
        a = _Asm(origin)
        a.emit(_ld(hw.NEXT_EXPERT), 0xFE, BASE)
        a.jump("packed", 0x30)
        # Coalesce six consecutive outputs. The 13 cycles saved pay for
        # the test above. Earlier experts retain their original poll phase.
        a.emit(0x21, _word(hw.NEXT_STATE + 96), 0x11, _word(hw.STATE + 96))
        a.emit((bytes([0x2A, 0xEE, 128, 0x12, 0x1C]) * 6)[:-1], delay(5))
        a.emit(copy[48:], _jp(end))
        a.label("packed")
        for i in range(2):
            a.emit(_ld(PENDING + i), _st(BITS + i))
        a.emit(_jp(end))
        assert a.here <= end
        self.put(hw.DRIVER, origin, a.finish())

    def input_stage(self):
        super().input_stage()
        # All-zero is the learned prior. Once the additional memory is
        # occupied, the recurrent path needs only the raw hardware capture.
        start = 0x6000 + len(self.check())
        a = _Asm(start)
        a.emit(_ld(BITS), 0x21, _word(BITS + 1), 0xB6, 0xC2, _word(ENTRY))
        # Sixteen cycles recovered by reusing H across nine embedding reads.
        a.emit(0x26, 0x70)
        for j in range(9):
            a.emit(_ld(hw.OBS + j), 0x6F, 0x7E, _st(hw.EMBED + j))
        a.emit(_jp(start + 90))
        assert a.here <= start + 90
        # JP NZ not taken = 3, OR [HL] = 2, LD HL = 3, LD A = 4.
        self.put(hw.DRIVER, start, a.finish())

    def row(self, data, scale=0, fixup=0):
        address = int.from_bytes(data[-2:], "little")
        if self.layer == "enc" and address == hw.X + 121:
            # A fixed-size slot replaces the complete old projection, including
            # its bias. Match the 82/87 cycle positive/negative paths.
            assert len(data) == 108
            start = self.loc + (5 if not self.chunk or self.chunk + 108 > 720 else 0)
            a = _Asm(start)
            a.emit(
                similarity(self.weights["restore"]),
                0x78,
                0xFE,
                int(self.weights["thresholds"][0]),
            )
            a.jump("hit", 0x30)
            a.emit(delay(7), _set(address, 1), _jp(start + 108))
            a.label("hit")
            a.emit(delay(1), _set(address, 255), _jp(start + 108))
            return hw._Link.row(self, a.finish().ljust(108, b"\x00"))
        super().row(data, scale, fixup)

    def network(self):
        super().network()
        # 48 structurally disconnected up units are never read by the down
        # projection. Replace their zero stores with the learned recall gate.
        assert not self.t["down"][0, 11, :, 112:].any()
        old = b"".join(_set(hw.HIDDEN + i, 128) for i in range(112, 160))
        assert self.slot is not None
        bank, addr = self.slot
        assert (
            self.banks[bank - hw.DRIVER][addr - hw.BANK : addr - hw.BANK + 240] == old
        )
        self.recover(old)
        extra = self.bank + 1
        a = _Asm(addr)
        a.emit(
            similarity(self.weights["complete"]),
            0x78,
            0xFE,
            int(self.weights["thresholds"][1]),
        )
        a.jump("fall", 0x38)
        a.emit(self.far(extra, hw.BANK_ENTRY))
        a.label("fall")
        a.emit(delay(288 - 185 - 3 - 4), _jp(addr + 240))
        assert a.here <= addr + 240
        self.put(bank, addr, a.finish().ljust(240, b"\x00"))
        self.expansion()

    def recover(self, old):
        # The update is made after the recurrent projection, so it affects
        # only the following observation. Match both path costs to 48 LDs.
        assert self.recovery_slot is not None
        bank, addr = self.recovery_slot
        w = self.weights
        assert not self.t["down"][0, int(w["recover_expert"]), :, 112:].any()
        assert (
            self.banks[bank - hw.DRIVER][addr - hw.BANK : addr - hw.BANK + 240] == old
        )
        a = _Asm(addr)
        a.emit(similarity(w["recover"]), 0x78, 0xFE, int(w["recover_threshold"]))
        a.jump("miss", 0x38)
        for j in w["reset"]:
            a.emit(_set(hw.NEXT_STATE + int(j), 128))
        a.emit(delay(288 - 149 - 2 - 6 * len(w["reset"]) - 4), _jp(addr + 240))
        a.label("miss")
        a.emit(delay(288 - 149 - 3 - 4), _jp(addr + 240))
        assert a.here <= addr + 240
        self.put(bank, addr, a.finish().ljust(240, b"\x00"))

    def put(self, bank, address, data):
        if self.recovery_layer and data == _set(hw.HIDDEN + 112, 128):
            self.recovery_slot = bank, address
        if data == _set(hw.HIDDEN + 112, 128) and bank >= 125:
            self.slot = bank, address
        super().put(bank, address, data)

    def attend(self, keys, cols, context=None):
        for j, pattern in enumerate(keys):
            a = _Asm()
            a.emit(similarity(zip(cols, pattern, strict=True)))
            if context is not None:
                code = pack(context[j])
                a.emit(0x26, 0x41)
                for b in range(2):
                    a.emit(
                        _ld(QUERY + b),
                        0xEE,
                        (code >> (8 * b)) & 255,
                        0x6F,
                        0x7E,
                        0x80,
                        0x47,
                    )
            if j:
                a.emit(_ld(hw.BEST), 0xB8)
                a.jump("keep", 0x30)
            a.emit(0x78, _st(hw.BEST), _set(WINNER, j))
            a.label("keep")
            self.row(a.finish())

    def conditional_write(self, e, a, page):
        # This expert has a single destination. Compile the two-stage key
        # into per-row (token, column) lookups. The usual HOLD and accepted
        # write each take 30 cycles. A rejected write takes ten more.
        w = self.weights
        gate = w["gate"][e]
        col, token = w["confirm"][e].T
        assert np.array_equal(token != 0, gate.any(1)) and hw.OBS == 0xA100
        bits = np.where(gate == 0, w["context"][e], gate > 0)
        dest = np.unique(bits[token != 0], axis=0)
        assert len(dest) == 1 and self.chunk == 0 and page + 1 < 0x5F
        code = pack(dest[0])
        self.put(self.bank, page << 8, token.tobytes())
        self.put(self.bank, (page + 1) << 8, col.tobytes())
        # L holds the winner. Token zero encodes no write.
        a.emit(
            0x26,
            page,
            0x7E,
            0xA7,
            0xCA,
            _word(0x5F00),
            0x24,
            0x6E,
            0x26,
            hw.OBS >> 8,
            0xBE,
            0xC2,
            _word(0x5F00),
            _set(PENDING, code & 255),
            _set(PENDING + 1, code >> 8),
        )
        resume = self.loc + len(self.check()) + len(a.finish())
        self.put(
            self.bank,
            0x5F00,
            delay(1)
            + _ld(QUERY)
            + _st(PENDING)
            + _ld(QUERY + 1)
            + _st(PENDING + 1)
            + _jp(resume),
        )

    def readout(self, e):
        """Read ternary values by column. Compute every hidden unit and logit."""
        self.new_bank()
        w = self.weights
        assert DIM + 4 <= 32 and w["keys"].shape[1] <= 256
        page = 0x40
        for col in w["value"][e].T:
            self.put(self.bank, page << 8, col.tobytes())
            page += 1
        self.loc = 0x6000
        a = _Asm()
        a.emit(_ld(WINNER), 0x6F, _set(hw.NEXT_EXPERT, BASE + e))
        if "confirm" in w and w["confirm"][e].any():
            self.conditional_write(e, a, page)
        else:
            for i in range(2):
                cmd = w["gate"][e, :, 8 * i : 8 * i + 8]
                for mask in (cmd >= 0, cmd > 0):
                    self.put(
                        self.bank,
                        page << 8,
                        np.packbits(mask, axis=1, bitorder="little").tobytes(),
                    )
                    page += 1
                a.emit(
                    _ld(QUERY + i), 0x26, page - 2, 0xA6, 0x24, 0xB6, _st(PENDING + i)
                )
        self.row(a.finish())
        for j, col in enumerate(w["up"][e].T):
            # Deadline checks may clobber A and B. Reload the winner.
            a = _Asm()
            a.emit(_ld(WINNER), 0x6F, 0xAF)
            for k in np.flatnonzero(col):
                a.emit(0x26, 0x40 + int(k), 0x86 if col[k] > 0 else 0x96)
            # Signed sum in [-24,24] to 0/1 via carry.
            a.emit(0x87, 0x9F, 0x3C, _st(hw.HIDDEN + j))
            self.row(a.finish())
        assert HIDDEN * GAIN < 128 and GAIN == 3
        for j, col in enumerate(w["head"][e].T):
            a = _Asm()
            a.emit(0x26, hw.HIDDEN >> 8, 0xAF)
            for k in np.flatnonzero(col):
                a.emit(0x2E, int(k), 0x86 if col[k] > 0 else 0x96)
            a.emit(
                0x47,
                0x87,
                0x80,
                _st(hw.NEXT_LOGITS + 2 * j),
                0x87,
                0x9F,
                _st(hw.NEXT_LOGITS + 2 * j + 1),
            )
            self.row(a.finish())
        self.write(self.check() + self.far(hw.DRIVER, 0x4800))

    def expansion(self):
        w = self.weights
        n = len(w["keys"])
        assert n + BASE <= 256
        self.new_bank()
        self.chunk = 0
        code = int(w["initial"])
        self.write(_set(QUERY, code & 255) + _set(QUERY + 1, code >> 8))
        # The least significant latch selects a directory. Reuse HL from
        # input_stage. The four saved cycles pay for RRCA and JP C, keeping
        # the original path cycle-exact when a new directory is installed.
        first = self.far(self.bank, self.loc)
        split = int(np.count_nonzero(w["context"][:, 0] == 0))
        assert not w["context"][:split, 0].any() and w["context"][split:, 0].all()
        self.directory(0, split)
        if split < n:
            self.new_bank()
            second = self.far(self.bank, self.loc)
            self.directory(split, n)
            self.put(
                hw.DRIVER,
                ENTRY,
                bytes([0x3A])
                + _st(QUERY + 1)
                + bytes([0x7E])
                + _st(QUERY)
                + bytes([0x0F, 0xDA])
                + _word(ENTRY + 21)
                + first
                + second,
            )
        else:
            self.put(
                hw.DRIVER,
                ENTRY,
                _ld(BITS) + _st(QUERY) + _ld(BITS + 1) + _st(QUERY + 1) + first,
            )

    def directory(self, lo, hi):
        first = self.bank
        w = self.weights
        self.attend(w["coarse"][lo:hi], w["coarse_cols"], w["context"][lo:hi])
        table = bytes(STATE_GAIN * (8 - i.bit_count()) for i in range(256))
        for bank in range(first, self.bank + 1):
            self.put(bank, 0x4100, table)
        branches = []
        for e in range(hi - lo):
            self.reserve(24)
            self.write(_ld(WINNER) + bytes([0xFE, e, 0x20, 9]))
            branches.append((self.bank, self.loc))
            self.write(bytes(9))
        for e, (bank, pc) in enumerate(branches, start=lo):
            self.new_bank()
            self.put(bank, pc, self.far(self.bank, self.loc))
            self.attend(w["keys"][e], w["cols"][e])
            self.reserve(9)
            self.write(self.far(self.bank + 1, 0x6000))
            self.readout(e)


@dataclass
class NeuralCart(Cartridge):
    memory: dict = field(default_factory=dict)


def validate(w):
    """Check compiler layout, memory accesses and reachability before linking."""
    n = len(w["keys"])
    sizes = {
        "keys": (n, 64, 70),
        "coarse": (n, 40),
        "coarse_cols": (40,),
        "cols": (n, 70),
        "gate": (n, 64, LATCHES),
        "context": (n, LATCHES),
        "value": (n, 64, DIM),
        "head": (n, HIDDEN, 8),
        "up": (n, DIM, HIDDEN),
        "restore": (7, 2),
        "complete": (20, 2),
        "recover": (16, 2),
        "thresholds": (2,),
    }
    for name, size in sizes.items():
        if w[name].shape != size or w[name].dtype.kind not in "iu":
            raise ValueError(f"Invalid shape or dtype for {name}")
    for cols in (
        w["cols"],
        w["coarse_cols"],
        *(w[key][:, 0] for key in ("complete", "restore", "recover")),
    ):
        if np.any((cols < 0) | (cols >= OBS_SIZE)):
            raise ValueError("Key reads outside the captured observation")
    if "confirm" in w and (
        w["confirm"].shape != (n, 64, 2)
        or w["confirm"].dtype != np.uint8
        or np.any(w["confirm"][:, :, 0] >= OBS_SIZE)
    ):
        raise ValueError("Invalid conditional key")
    if w["reset"].shape != (1,) or not 0 <= int(w["reset"][0]) < 128:
        raise ValueError("Invalid prefix state address")
    for name in ("gate", "value", "up", "head"):
        if w[name].dtype != np.int8 or np.any((w[name] < -1) | (w[name] > 1)):
            raise ValueError(f"Invalid ternary weight in {name}")
    codes = np.unique(w["context"], axis=0)
    initial = unpack(int(w["initial"]))
    if (
        not np.isin(codes, [0, 1]).all()
        or not codes.any(axis=1).all()
        or not (codes == initial).all(-1).any()
    ):
        raise ValueError("Invalid latch codebook")
    gate = w["gate"]
    written = np.where(gate == 0, w["context"][:, None], gate > 0)
    if not (written[:, :, None] == codes).all(-1).any(-1).all():
        raise ValueError("Write leaves the trained context set")


def compile_cart(path=ROM, checkpoint=CHECKPOINT):
    red = Path("red.gb").read_bytes()
    if hashlib.sha256(red).hexdigest() != hw.RED_SHA256:
        raise ValueError("Clean US Red required")
    cfg, t = load_checkpoint(DEFAULT)
    with np.load(checkpoint / "gates.npz") as z:
        weights = dict(z)
    with np.load(checkpoint / "memory.npz") as z:
        weights.update(z)
    validate(weights)
    link = NeuralLink(cfg, t, weights)
    build = link.link(red)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(build.rom)
    t["enc"][121] = 0
    return NeuralCart(cfg, t, build, path, 0.17, 61, memory=weights)
