"""Re-link the frozen MT4 and learned Badge 3 weights without retiming a row."""

import argparse
import hashlib
from pathlib import Path

import numpy as np

from gbxcule.rl import haunted_sm83 as hw
from gbxcule.rl.haunted_sm83 import _Asm, _jp, _ld, _set, _st, _word
from gbxcule.rl.haunted_spec import load_checkpoint
from tools.haunted_neural_rl import CHECKPOINT
from tools.haunted_neural_rl.link import (
    ENTRY,
    QUERY,
    WINNER,
    NeuralCart,
    NeuralLink,
    delay,
    validate,
)
from tools.haunted_neural_rl.model import STATE_GAIN
from tools.haunted_wave2 import DEFAULT
from tools.haunted_wave2.native import patches

from . import OUT
from .link import COMMIT, Kernel, _commit
from .model import Net

ROM = OUT / "badge3.gb"
CURSOR, PTR = 0xA753, 0xA754
# The two out-of-line projections in ShipLink leave four empty banks.
HOLES = (111, 112, 114, 115)
STRIDE = 0x1540


def key_kernel(origin, columns, lane, readout, check):
    """One shared, restartable key scan per expert, same LY reads as the release.

    POP BC streams two ROM tokens in three M-cycles. Interrupts are masked
    inside a slice. No calls, pushes or exits with SP pointing into ROM.
    D = 1 + matches, E = row + the low-byte offset in the value pages.
    Each comparison costs six cycles, hit or miss. Stable argmax updates
    cost ten more cycles than ties, just as in the original network.
    """
    a = _Asm(origin)
    # Row zero always wins. Its unconditional argmax was 7 cycles
    # shorter, so use 14 setup cycles instead of 21 on this path.
    a.emit(check, 0x1E, lane, 0x31, _word(origin + 0x3C0), 0xAF, _st(hw.BEST), 0)
    a.jump("dot", 0x18)
    a.label("next")
    a.emit(check, 0x21, _word(PTR), 0x2A, 0x66, 0x6F, 0xF9, _ld(CURSOR), 0x5F)
    a.emit(bytes(6))
    a.label("dot")
    a.emit(0x16, 1, 0x21, _word(hw.OBS + int(columns[0])))
    gaps = 0
    for i, col in enumerate(columns):
        if i and col != columns[i - 1] + 1:
            a.emit(0x2E, int(col))
            gaps += 1
        if i % 2 == 0:
            a.emit(0xC1)
        a.emit(0x2A, 0xB8 if i % 2 else 0xB9, 0x20, 1, 0x14)
    a.emit(0x08, _word(PTR), 0x31, _word(0xBFF8))
    # Setup 21, D/HL 5, POP+compare 525, restore 8, loop 20.
    pad = 632 - (21 + 5 + 525 + 2 * gaps + 8 + 20)
    if pad < 0:
        raise ValueError("Too many disjoint columns for the frozen row timing")
    a.emit(delay(pad), _ld(hw.BEST), 0xBA)
    a.jump("keep", 0x30)
    a.emit(0x7A, _st(hw.BEST), 0x7B, _st(WINNER), 0)
    a.label("keep")
    a.emit(0x1C, 0x7B, _st(CURSOR), 0xFE, lane + 25)
    a.jump("first", 0x28)
    a.emit(0xFE, lane + 50)
    a.jump("second", 0x28)
    a.emit(0xFE, lane + 64)
    a.jump("next", 0xC2)
    a.emit(0, readout)
    # The unrolled version crossed a bank after rows 24 and 49.
    a.label("first")
    a.emit(delay(29 + 4 + 6 - 1 - 4))
    a.jump("next")
    a.label("second")
    a.emit(delay(29 + 6 - 1 - 4))
    a.jump("next")
    code = a.finish()
    assert len(code) <= 0x3C0
    return code


class RepackLink(NeuralLink):
    packed_layout = False

    def __init__(self, cfg, t, w, extension):
        super().__init__(cfg, t, w)
        self.extension = extension

    def driver(self):
        super().driver()
        if self.extension is None:
            return
        # Same 28 cycles on the old packed path. The reserved expert marker
        # publishes a full u16 ID, 32 new cells, recency and an optional slot.
        old = (
            b"".join(_ld(hw.NEXT_STATE + i) + _st(hw.STATE + i) for i in range(2))
            + b"\xc3"
        )
        i = self.banks[0].index(old)
        end = int.from_bytes(self.banks[0][i + len(old) : i + len(old) + 2], "little")
        assert self.banks[0][end - hw.BANK : end - hw.BANK + 6] == (
            _ld(hw.NEXT_EXPERT) + _st(hw.EXPERT)
        )
        a = _Asm(hw.BANK + i)
        a.emit(
            0xFE,
            255,
            0xCA,
            _word(COMMIT),
            _st(hw.EXPERT),
            0x21,
            _word(hw.NEXT_STATE),
            0x2A,
            _st(hw.STATE),
            0x7E,
            _st(hw.STATE + 1),
            _jp(end + 6),
        )
        assert a.here <= end
        self.put(hw.DRIVER, a.origin, a.finish())
        self.put(hw.DRIVER, COMMIT, _commit(end + 6))

    def bridge(self, first, kernel):
        # Capture has just zeroed ROM_BANK+1. Use low-byte-only MBC5
        # switches into the frozen directories, both below bank 256.
        # The shorter switch pays for a learned escape code in STATE[1].
        a = _Asm(ENTRY)
        a.emit(0x3A, 0xFE, 255)
        a.jump("extend", 0xCA)
        a.emit(_st(QUERY + 1), 0x7E, _st(QUERY), 0x0F)
        a.jump("second", 0xDA)
        for j, target in enumerate((0x450A, 0x4500)):
            if j:
                a.label("second")
            # 4 JP + 6 pad + 2 LD + 4 switch + 4 store + 4 JP = 24 M
            bank = first + j
            trampoline = 0x7F00 + j * 32
            a.emit(_jp(trampoline))
            code = delay(6) + bytes([0x3E, bank]) + _st(0x2000)
            self.put(hw.DRIVER, trampoline, code)
            self.put(bank, trampoline + len(code), _st(hw.ROM_BANK) + _jp(target))
        a.label("extend")
        a.emit(self.far(kernel.start, hw.BANK))
        self.put(hw.DRIVER, a.origin, a.finish())

    def expansion(self):
        w = self.weights
        n = len(w["keys"])
        split = int(np.count_nonzero(w["context"][:, 0] == 0))
        if (split, n) != (34, 71) or w["context"][:split, 0].any():
            raise ValueError("Expected the two frozen release directories")
        self.new_bank()
        first = self.bank
        code = int(w["initial"])
        self.write(_set(QUERY, code & 255) + _set(QUERY + 1, code >> 8))
        entry = self.far(first, self.loc)
        groups = (n + 2) // 3
        # The prefix has already been linked. Check the empty bank contract
        # before reclaiming any of the fixed-layout padding.
        for bank in HOLES:
            if any(self.banks[bank - hw.DRIVER][0x500:]):
                raise ValueError("Prefix bank layout changed")
        data = [*HOLES, *range(first + 2, first + 2 + groups - len(HOLES))]
        heads = data[-1] + 1
        self.route(0, split, data)
        self.new_bank()
        second = self.far(self.bank, self.loc)
        self.route(split, n, data)
        self.put(
            hw.DRIVER,
            ENTRY,
            bytes([0x3A])
            + _st(QUERY + 1)
            + bytes([0x7E])
            + _st(QUERY)
            + bytes([0x0F, 0xDA])
            + _word(ENTRY + 21)
            + entry
            + second,
        )
        for _ in range(groups * 2 - len(HOLES)):
            self.new_bank()
        # new_bank preloads the older prefix LUTs. These slabs have their
        # own format. Initialize the padding independently of the prefix.
        for bank in data + list(range(heads, heads + groups)):
            self.banks[bank - hw.DRIVER][:] = bytes(hw.BANK)
        for g in range(groups):
            out = heads + g
            # 28 pages of 64-byte columns, with three low-byte lanes.
            # The sole confirmed write uses fixed absolute branches at $6000.
            pc = 0x6000 if g == 11 else 0x5C00
            for e in range(3 * g, min(n, 3 * g + 3)):
                lane = 64 * (e % 3)
                origin = hw.BANK + STRIDE * (e % 3)
                order = w["cols"][e].argsort()
                scan = key_kernel(
                    origin, w["cols"][e, order], lane, self.far(out, pc), self.check()
                )
                self.put(data[g], origin, scan)
                self.put(data[g], origin + 0x3C0, w["keys"][e][:, order].tobytes())
                # readout now emits into the caller's current bank. Build a
                # temporary slab in lane zero before relocating its columns.
                self.new_bank()
                self.loc = 0x6000
                super().readout(e, offset=0)
                slab = self.banks.pop()
                for page in range(28):
                    i = page << 8
                    self.put(out, hw.BANK + i + lane, slab[i : i + 64])
                if w["confirm"][e].any():
                    assert lane == 0 and pc == 0x6000
                    self.put(out, 0x5F00, slab[0x1F00:0x2000])
                self.put(out, pc, slab[0x2000 : self.loc - hw.BANK])
                pc += self.loc - 0x6000

        if self.extension is not None:
            kernel = Kernel(self, self.extension, base=85)
            self.bridge(first, kernel)
            kernel.emit()

    def route(self, lo, hi, data):
        w = self.weights
        bank = self.bank
        self.attend(w["coarse"][lo:hi], w["coarse_cols"], w["context"][lo:hi])
        table = bytes(STATE_GAIN * (8 - i.bit_count()) for i in range(256))
        self.put(bank, 0x4100, table)
        for e in range(lo, hi):
            self.write(_ld(WINNER) + bytes([0xFE, e - lo, 0x20, 9]))
            self.write(self.far(data[e // 3], hw.BANK + STRIDE * (e % 3)))
        assert self.bank == bank and self.loc <= 0x7F00


def compile_cart(
    path=ROM,
    checkpoint=CHECKPOINT,
    prefix=DEFAULT,
    *,
    extension: Net | None = None,
    transfer: np.ndarray | None = None,
):
    """Attach new directories via fitted, previously unprotected gate rows.

    transfer[e,j] is learned offline. An all-false transfer is useful for
    proving that a larger cartridge still replays the entire original run.
    """
    red = Path("red.gb").read_bytes()
    if hashlib.sha256(red).hexdigest() != hw.RED_SHA256:
        raise ValueError("Clean US Red required")
    cfg, t = load_checkpoint(prefix)
    w = {}
    for name in ("gates", "memory"):
        with np.load(checkpoint / f"{name}.npz") as z:
            w.update(z)
    validate(w)
    if (
        w["keys"].dtype != np.uint8
        or w["coarse"].dtype != np.uint8
        or "confirm" not in w
        or not np.array_equal(np.flatnonzero(w["confirm"].any((1, 2))), [33])
    ):
        raise ValueError("Expected the landed byte keys and confirmed gate layout")
    if transfer is not None:
        if (
            extension is None
            or transfer.dtype != np.bool_
            or transfer.shape != w["gate"].shape[:2]
            or np.any(transfer[w["confirm"].any((1, 2))])
        ):
            raise ValueError("Invalid transfer or attempted conditional gate overwrite")
        w["gate"][transfer] = 1
    link = RepackLink(cfg, t, w, extension)
    build = link.link(red)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(build.rom)
    t["enc"][121] = 0
    return NeuralCart(cfg, t, build, path, 0.17, 61, memory=w)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, default=ROM)
    p.add_argument("--extension", type=Path)
    p.add_argument("--transfer", type=Path)
    args = p.parse_args()
    cart = compile_cart(
        args.out,
        extension=Net.load(args.extension) if args.extension else None,
        transfer=np.load(args.transfer) if args.transfer else None,
    )
    patches(cart)
    print(cart.path, cart.build.banks_used, hashlib.sha256(cart.build.rom).hexdigest())
