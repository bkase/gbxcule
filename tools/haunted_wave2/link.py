"""Stock SM83 linker with shorter code for structural zeros and copies."""

from pathlib import Path

import numpy as np

from gbxcule.rl import haunted_sm83 as hw
from gbxcule.rl.haunted_spec import load_checkpoint
from gbxcule.rl.haunted_verify import Cartridge


class SparseLink(hw._Link):
    def project(self, name, src, dst, *idx):
        self.layer = name
        super().project(name, src, dst, *idx)
        self.layer = ""

    layer = ""

    def row(self, data, scale=0, fixup=0):
        if self.layer:
            address = int.from_bytes(data[-2:], "little")
            if data.startswith(b"\xaf\x4f"):
                # Adding zero to a valid residual is identity. All disconnected
                # MT4 cells start at zero, stay zero, and publish offset 128.
                if self.layer in ("down", "state_out"):
                    return
                if self.layer in ("state_in", "up", "enc"):
                    return super().row(hw._set(address, 128))
            if self.layer == "enc":
                j = address - hw.X
                row = self.t["enc"][j]
                if (
                    self.t["enc_scale"][j] == 256
                    and np.count_nonzero(row) == 1
                    and row.max() == 1
                ):
                    # The embedding table in this checkpoint never uses -128.
                    return super().row(
                        hw._ld(hw.EMBED + int(row.argmax())) + hw._st(address)
                    )
        super().row(data, scale, fixup)


class ThinLink(SparseLink):
    """Keep full RMS sums, materialize only columns read by the next layer."""

    PASS = 0xA71A
    phase = 0

    def call_norm(self):
        self.reserve(48)
        self.write(hw._set(self.PASS, self.phase))
        self.phase += 1
        super().call_norm()

    def norm_tables(self):
        super().norm_tables()
        assert self.cfg.n_blocks == 1
        a = hw._Asm(hw.NORM_APPLY)
        a.emit(0x62, hw._ld(self.PASS), 0xA7)
        a.jump("delta", 0xCA)
        a.emit(0x3D)
        a.jump("expert", 0xCA)
        for name, required in (
            ("head", self.t["head"]),
            ("delta", self.t["state_in"]),
            ("expert", None),
        ):
            a.label(name)
            columns = (
                range(self.cfg.d_model)
                if required is None
                else np.flatnonzero(required.any(0))
            )
            for j in columns:
                a.emit(hw._ld(hw.X + int(j)), 0x6F, 0x7E, hw._st(hw.NORM + int(j)))
            a.jump("done")
        a.label("done")
        a.emit(
            hw._load_pair(hw.NORM_RETURN, 0x47, 0x4F),
            hw._load_pair(hw.NORM_RETURN + 2, 0x67, 0x6F),
            hw._jp(self.symbols["switch"]),
        )
        code = a.finish()
        for bank in range(0x42, 0x46):
            self.put(bank, hw.NORM_APPLY, code)

    def driver(self):
        # Leave inactive MT4 cells at their initialized signed zero. Publish
        # only live cells, preserving offsets of all branch targets.
        super().driver()
        d = self.cfg.d_model
        old = (
            b"\x21"
            + hw._word(hw.NEXT_STATE)
            + b"\x11"
            + hw._word(hw.STATE)
            + bytes([0x2A, 0xEE, 128, 0x12, 0x1C]) * d
        )
        start = self.banks[0].index(old) + hw.BANK
        self.live = self.t["state_in"].any(1) & (self.t["state_in_scale"] != 0)
        assert not self.t["state_out"][:, ~self.live].any()
        code = b"".join(
            hw._ld(hw.NEXT_STATE + int(i)) + b"\xee\x80" + hw._st(hw.STATE + int(i))
            for i in np.flatnonzero(self.live)
        )
        assert len(code) + 3 <= len(old)
        self.put(hw.DRIVER, start, code + hw._jp(start + len(old)))

    def row(self, data, scale=0, fixup=0):
        if self.layer == "state_in" and data.startswith(b"\xaf\x4f"):
            assert not self.live[int.from_bytes(data[-2:], "little") - hw.NEXT_STATE]
            return
        super().row(data, scale, fixup)


class FixedSlotLink(ThinLink):
    """Place the post-Cascade expert out of line for matched native trials.

    A different number of scale pages shifts the code of every subsequent
    expert. Even equivalent outputs can shift hardware polls by a frame.
    Keep the observed end of slot 7 and the single live scale page at
    the start of slot 8 fixed across policy updates.
    """

    slots = {7: ((100, 0x6E6B), (104, 0x4921), (125,))}

    def project(self, name, src, dst, *idx):
        if len(idx) == 2 and idx[0] == 0 and idx[1] in self.slots:
            if name == "up":
                start, end, cached = self.slots[idx[1]]
                if (self.bank, self.loc) != start:
                    raise ValueError("This layout needs the Ridge prefix")
                while self.bank < end[0]:
                    self.new_bank()
                self.loc = end[1]
                for idx0, scale in enumerate(cached):
                    page = 0x7F - idx0
                    self.pages[scale] = page
                    self.put(
                        self.bank,
                        page << 8,
                        bytes((v * scale + 128) // 256 for v in range(256)),
                    )
            return
        super().project(name, src, dst, *idx)

    def network(self):
        super().network()
        for expert, (start, end, _) in self.slots.items():
            self.new_bank()
            self.put(*start, self.far(self.bank, self.loc))
            super().project("up", hw.NORM, hw.HIDDEN, 0, expert)
            super().project("down", hw.HIDDEN, hw.X, 0, expert)
            self.reserve(9)
            self.write(self.far(*end))


class PortLink(FixedSlotLink):
    slots = {
        10: (
            (110, 0x6230),
            (113, 27842),
            (110, 113, 114, 115, 116, 118, 120, 122, 123, 124, 125, 91, 112, 121),
        )
    }


class ShipLink(FixedSlotLink):
    # Keep the subsequent shared PP and wild encounter experts in place.
    slots = {**PortLink.slots, 11: ((113, 27851), (116, 31364), (124, 125, 78))}


def compile_cart(
    checkpoint,
    path,
    seed,
    scale,
    capture,
    *,
    thin=False,
    fixed=False,
    port=False,
    ship=False,
):
    cfg, t = load_checkpoint(checkpoint)
    red = Path("red.gb").read_bytes()
    import hashlib

    if hashlib.sha256(red).hexdigest() != hw.RED_SHA256 or t["embed"].min() < -127:
        raise ValueError("Expected clean US Red and symmetric int8 embeddings")
    build = (
        ShipLink
        if ship
        else PortLink
        if port
        else FixedSlotLink
        if fixed
        else ThinLink
        if thin
        else SparseLink
    )(cfg, t, 24, scale, seed, capture, use_tables=True).link(red)
    path.write_bytes(build.rom)
    return Cartridge(cfg, t, build, path, scale, seed)
