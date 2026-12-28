"""Link a ternary threshold ensemble into the ordinary MBC5 joypad driver."""

from __future__ import annotations

import hashlib
from itertools import groupby
from pathlib import Path

import numpy as np

from gbxcule.rl import haunted_sm83 as hw
from gbxcule.rl.haunted_sm83 import _Asm, _jp, _ld, _set, _st, _word
from gbxcule.rl.haunted_spec import HauntedConfig
from gbxcule.rl.haunted_verify import Cartridge

from .blood import OUT
from .forest import Leaf, Node
from .policy import SECOND_BANK, SIZE, THIRD_BANK, Policy, Rule

HEAD = 0x6900
ROUTER = 0x6000


def address(col: int) -> int:
    if not 0 <= col < 138 + SIZE:
        raise ValueError("classifier attempted to read outside C.1")
    return hw.OBS + col if col < 138 else hw.STATE + col - 138


def tree_code(tree: Node, origin: int) -> bytes:
    a = _Asm(origin)

    def walk(node: Node):
        label = str(a.here)
        if isinstance(node, Leaf):
            # Only this column of the signed matrix is active for the tree.
            for index, op in ((node.plus, 0x34), (node.minus, 0x35)):
                if index >= 0:
                    a.emit(0x21, _word(hw.NEXT_LOGITS + 2 * index), op)
            a.jump("done")
        else:
            a.emit(_ld(address(node.column)), 0xFE, node.threshold)
            a.jump(label, 0xD2)
            walk(node.left)
            a.label(label)
            walk(node.right)

    walk(tree)
    a.label("done")
    return a.finish()


class _VisualConfig(HauntedConfig):
    """The visual router uses a full byte, without the MT4 tensor tables."""

    def __post_init__(self):
        if self.n_experts <= 128:
            super().__post_init__()
        elif self.n_experts > 256 or self.d_model != SIZE or not self.compact:
            raise ValueError("visual expert byte out of range")


class _VisualLink(hw._Link):
    def __init__(self, policy: Policy):
        self.policy = policy
        cfg = _VisualConfig(SIZE, 1, len(policy.experts), compact=True)
        super().__init__(cfg, {}, 24, None, 1989, 21, False)

    def norm_tables(self):
        # Threshold units use no RMS or GELU tables.
        self.banks = self.banks[:1]
        self.tables = b""
        self.bank_entry = hw.BANK

    def input_stage(self):
        a = _Asm(ROUTER)
        a.emit(self.check(125))
        # The split layout folds two spare zero bytes into one load and
        # two stores (10 M). This pays for the bank test (4+2+3+1 M)
        # without delaying the early game or changing its encounter RNG.
        split = bool(self.policy.secondary)
        # A third router can perturb the encounter and switch RNG even
        # before it is used. Skip a redundant 10 M copy of the fingerprint
        # (always overwritten below). Spend 5 M on CP + untaken JP for the
        # second router and pad the two old paths to their previous costs.
        relay = self.policy.east_start < THIRD_BANK or self.policy.precheck
        copies = int(relay) + int(self.policy.precheck)
        for i in range(SIZE - 2 if split else SIZE):
            # Both fields are unconditionally recomputed below. Two rare
            # learning-prompt tests consume the saved 20 M on the usual path.
            if 1 <= i <= copies or (self.policy.prelude and i in (6, 8)):
                continue
            a.emit(_ld(hw.STATE + i), 0xEE, 128, _st(hw.NEXT_STATE + i))
        if split:
            a.emit(0x3E, 128, _st(hw.NEXT_STATE + 10), _st(hw.NEXT_STATE + 11))
        a.emit(_ld(hw.STATE + 7), 0xA7)
        a.jump("initialized", 0x20)
        a.emit(_set(hw.NEXT_STATE + 7, 129))
        a.label("initialized")
        a.emit(0x21, _word(hw.OBS), 0xAF, bytes([0xAE, 0x07, 0x2C]) * 90)
        a.emit(
            0x47, 0xEE, 128, _st(hw.NEXT_STATE + 1), _ld(hw.STATE + 1), 0xB8, 0x3E, 0
        )
        a.jump("repeated", 0x28)
        a.emit(_ld(hw.STATE + 8), 0xB8, 0x3E, 0)
        a.jump("different", 0x20)
        a.label("repeated")
        a.emit(_ld(hw.STATE + 2), 0x3C)
        a.label("different")
        a.emit(0xEE, 128, _st(hw.NEXT_STATE + 2))
        a.emit(_ld(hw.STATE + 1), 0xEE, 128, _st(hw.NEXT_STATE + 8))
        a.emit(
            _ld(hw.STATE + 3),
            0x47,
            0x87,
            0x87,
            0x80,
            0x3C,
            0xEE,
            128,
            _st(hw.NEXT_STATE + 3),
        )
        a.emit(_ld(hw.OBS + 60), 0xFE, 124)
        a.jump("dialogue", 0x28)
        a.emit(_set(hw.NEXT_STATE + 9, 128))
        a.label("dialogue")
        a.emit(
            _ld(hw.OBS + 90),
            0x47,
            0xEE,
            128,
            _st(hw.NEXT_STATE + 6),
            _ld(hw.STATE + 6),
            0xB8,
        )
        a.jump("same", 0x28)
        a.emit(_set(hw.NEXT_STATE + 4, 128), _set(hw.NEXT_STATE + 5, 128))
        a.label("same")
        a.emit(0x21, _word(hw.NEXT_LOGITS), 0xAF, bytes([0x22]) * 16)
        if split:
            a.emit(_ld(hw.STATE), 0xFE, SECOND_BANK)
            a.jump("secondary", 0xD2)
            a.emit(0x00)
            if copies:
                a.emit(bytes(10 * copies - 10 * bool(self.policy.prelude)))
        a.emit(self.far(hw.DRIVER + 1, hw.BANK))
        if split:
            a.label("secondary")
            if self.policy.east:
                a.emit(0xFE, self.policy.east_start)
                a.jump("east", 0xD2)
                if relay:
                    a.emit(bytes(5))
            a.emit(self.far(hw.DRIVER + 2, hw.BANK))
            if self.policy.east:
                a.label("east")
                if self.policy.four_screen_memory:
                    # Shift in two older fingerprints. NEXT_STATE is still
                    # offset binary until the driver's atomic commit.
                    for src, dst in ((8, 10), (10, 11)):
                        a.emit(_ld(hw.STATE + src), 0xEE, 128, _st(hw.NEXT_STATE + dst))
                    a.emit(
                        _ld(hw.NEXT_STATE + 1),
                        0xEE,
                        128,
                        0x47,
                        _ld(hw.STATE + 11),
                        0xB8,
                    )
                    a.jump("not_cycle", 0x20)
                    a.emit(_ld(hw.STATE + 2), 0x3C, 0xEE, 128, _st(hw.NEXT_STATE + 2))
                    a.label("not_cycle")
                if self.policy.pages:
                    # Keep the Cut subroutine (100, 101) in the east router.
                    a.emit(_ld(hw.STATE), 0xFE, 38)
                    a.jump("legacy", 0x38)
                    for value in (100, 101):
                        a.emit(0xFE, value)
                        a.jump("legacy", 0x28)
                    a.emit(0x6F, 0x26, 0, 0x29, 0x29, 0x11, _word(0x7000))
                    a.emit(0x19, 0x2A, 0x4F, 0x2A, 0x47, 0x2A, 0x66, 0x6F)
                    a.emit(_jp(self.symbols["switch"]))
                    a.label("legacy")
                a.emit(self.far(hw.DRIVER + 3, hw.BANK))
        if a.here > HEAD:
            raise ValueError("private visual memory overlaps head")
        self.put(hw.DRIVER, ROUTER, a.finish())

    def network(self):
        self.new_bank()
        if self.policy.secondary:
            self.new_bank()
        if self.policy.east:
            self.new_bank()
        dest = {}
        self.new_bank()
        for i, (name, expert) in enumerate(self.policy.experts.items()):
            self.reserve(10)
            dest[name] = _set(hw.NEXT_EXPERT, i) + self.far(self.bank, self.loc)
            for tree in expert:
                code = tree_code(tree, hw.BANK)
                if len(code) > hw.BANK - 24:
                    raise ValueError(f"subdivide terrain gate for {name}")
                self.reserve(len(code) + 5)
                self.write(self.check(124))
                self.write(tree_code(tree, self.loc))
            self.reserve(9)
            self.write(self.far(hw.DRIVER, HEAD))
        for phase in self.policy.pages:
            if not (38 <= phase < 256 and phase not in (100, 101)):
                raise ValueError("goal conflicts with early routers")
            self.new_bank()
            dest[f"@{phase}"] = self.far(self.bank, hw.BANK)
            self.put(hw.DRIVER, 0x7000 + phase * 4, _word(self.bank) + _word(hw.BANK))
        for phase, rules in self.policy.pages.items():
            bank = int.from_bytes(dest[f"@{phase}"][1:3], "little")
            self.router(bank, rules, dest)
        self.router(hw.DRIVER + 1, self.policy.rules, dest)
        if self.policy.secondary:
            self.router(hw.DRIVER + 2, self.policy.secondary, dest)
        if self.policy.east:
            self.router(hw.DRIVER + 3, self.policy.east, dest)
        # Sign-extend the 8-bit sums (one signed vote per tree), then argmax.
        a = _Asm(HEAD)
        for i in range(8):
            a.emit(
                _ld(hw.NEXT_LOGITS + 2 * i),
                0x57,
                0x87,
                0x9F,
                _st(hw.NEXT_LOGITS + 2 * i + 1),
                0x7A,
                0xEE,
                128,
                0x57,
            )
            if i:
                a.emit(0x78, 0xBA)
                a.jump(str(i), 0x30)
            a.emit(0x42, 0x0E, i)
            a.label(str(i))
        a.emit(
            0x79,
            _st(hw.NEXT_ACTION),
            _set(hw.STATUS, hw.READY),
            _jp(self.symbols["leave"]),
        )
        if a.here > 0x7800:
            raise ValueError("head overlaps action masks")
        self.put(hw.DRIVER, HEAD, a.finish())

    def router(self, bank: int, rules: list[Rule], dest: dict[str, bytes]) -> None:
        r = _Asm(hw.BANK)

        def dispatch(rules: list[Rule], depth: int):
            # Only share prefixes of adjacent rules, preserving first match.
            start = r.here
            for condition, group in groupby(
                rules,
                lambda rule: rule.tests[depth] if depth < len(rule.tests) else None,
            ):
                entries = list(group)
                if condition is None:
                    rule = entries[0]
                    for col, value in rule.updates:
                        assert 138 <= col < 138 + SIZE
                        r.emit(_set(hw.NEXT_STATE + col - 138, 128 ^ value))
                    r.emit(dest[rule.name])
                    return
                col, value = condition
                label = str(r.here)
                r.emit(_ld(address(col)), 0xFE, value)
                r.jump(label, 0xC2)
                dispatch(entries, depth + 1)
                r.label(label)
                if r.here - start > 600:
                    r.emit(self.check(110))
                    start = r.here

        if bank <= hw.DRIVER + 3 and self.policy.prelude:
            dispatch(
                self.policy.prelude + self.policy.early_only
                if bank == hw.DRIVER + 1
                else self.policy.prelude,
                0,
            )
        if bank == hw.DRIVER + 2 and self.policy.precheck:
            # First, a rare glyph check. A mismatch costs exactly the 10 M
            # saved by dropping the redundant copy of the repeat counter.
            # Start a new dispatch group so all later deadlines stay put.
            dispatch(rules[:1], 0)
            rules = rules[1:]
        r.emit(self.check(110))
        dispatch(rules, 0)
        r.emit(self.check(124))
        for phase, (col, cut) in self.policy.gates.items():
            section = (
                1
                + int(bool(self.policy.secondary) and phase >= SECOND_BANK)
                + int(bool(self.policy.east) and phase >= self.policy.east_start)
            )
            if bank != hw.DRIVER + section:
                continue
            r.emit(_ld(hw.STATE), 0xFE, phase)
            r.jump(f"next{phase}", 0x20)
            r.emit(_ld(address(col)), 0xFE, cut)
            r.jump(f"high{phase}", 0x30)
            r.emit(dest[f"field-{phase}-0"])
            r.label(f"high{phase}")
            r.emit(dest[f"field-{phase}-1"])
            r.label(f"next{phase}")
        r.emit(dest["escape"])
        self.put(bank, hw.BANK, r.finish())


def compile_policy(policy: Policy, path: Path = OUT / "kanto_cart.gb") -> Cartridge:
    red = Path("red.gb").read_bytes()
    if hashlib.sha256(red).hexdigest() != hw.RED_SHA256:
        raise ValueError("Expected clean Red")
    link = _VisualLink(policy)
    build = link.link(red)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(build.rom)
    return Cartridge(link.cfg, {}, build, path)


def verify_policy(policy: Policy, records: list[tuple[bytes, int]]) -> None:
    state = bytes(SIZE)
    previous = 0
    release = False
    for data, button in records:
        if data[2] == hw.HUMAN:
            assert data[32 : 32 + SIZE] == state
            release = True
            continue
        obs = data[256:]
        assert obs[134:136] == bytes([previous, release])
        scores, expert, state = policy.forward(obs, state)
        assert state == data[32 : 32 + SIZE], (state, data[32 : 32 + SIZE])
        assert scores.tobytes() == data[160:176], (scores, data[160:176])
        previous = int(np.argmax(scores))
        assert (previous, expert) == (data[3], data[4])
        assert button == hw.ACTION_MASKS[previous]
        release = False
