"""Bank-aware SM83 decoder, control flow and flag data flow for ABI v7.

Times are T cycles, first for fallthrough, then for a taken transfer.
STOP is a one-byte trap in this interpreter. Never fetch operands across
a mapping boundary here. Those instructions stay in Bus::instruction.
"""

from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path

SHA256 = "5ca7ba01642a3b27b0cc0b5349b52792795b62d3ed977e98a09390659af96b7b"
Z, N, H, C = 128, 64, 32, 16
ALL = Z | N | H | C
Key = tuple[int, int]  # logical PC, effective fetch bank (ROMX may map bank 0)


def load_rom(path: Path) -> bytes:
    rom = path.read_bytes()
    if len(rom) != 1 << 20 or sha256(rom).hexdigest() != SHA256:
        raise ValueError(f"{path} is not the supported ROM (SHA-256 {SHA256})")
    return rom


def fetch(rom: bytes, key: Key, size: int) -> bytes:
    pc, bank = key
    if not (
        0 <= pc < 0x8000
        and (pc >= 0x4000 or bank == 0)
        and 0 <= bank < len(rom) // 16384
        and (pc & 16383) + size <= 16384
    ):
        raise ValueError(f"unsafe ROM fetch {key} + {size}")
    at = bank * 16384 + (pc & 16383)
    return rom[at : at + size]


def alias(addr: int, write: bool) -> str:
    for end, name in (
        (0x8000, "mapper" if write else "rom"),
        (0xA000, "vram"),
        (0xC000, "cart"),
        (0xE000, "wram"),
        (0xFE00, "echo"),
        (0xFF00, "oam"),
        (0xFF80, "io"),
        (0xFFFF, "hram"),
        (0x10000, "ie"),
    ):
        if addr < end:
            return name
    raise ValueError(addr)


@dataclass(frozen=True)
class Insn:
    key: Key
    raw: bytes
    cycles: int
    taken: int
    use: int
    define: int
    memory: str
    flow: str
    target: int | None = None

    @property
    def pc(self):
        return self.key[0]

    @property
    def op(self):
        return self.raw[0]

    @property
    def imm(self):
        return int.from_bytes(self.raw[1:], "little")

    @property
    def end(self):
        return self.pc + len(self.raw)

    @property
    def conditional(self):
        return self.cycles != self.taken

    def successors(self) -> tuple[int | None, ...]:
        if self.flow == "next":
            return (self.end,)
        if self.conditional or self.flow == "call":
            return self.end, self.target
        return (self.target,)


def cost(path, taken=()):
    return sum(i.taken if i.pc in taken else i.cycles for i in path)


def decode(raw: bytes, key: Key) -> Insn:
    pc, _ = key
    if not raw or (raw[0] == 0xCB and len(raw) < 2):
        raise ValueError(f"incomplete opcode at {key}")
    op = raw[0]
    x, y, z = op >> 6, (op >> 3) & 7, op & 7
    p, q = y >> 1, y & 1
    size, dt, taken, use, define = 1, 4, 0, 0, 0
    mem, flow, target = "", "next", None
    if x == 0:
        if z == 0:
            if y == 1:
                size, dt, mem = 3, 20, "w16"
            elif y == 2:
                dt, flow = 0, "trap"
            elif y >= 3:
                size, dt, flow = 2, 12, "jr"
                if y >= 4:
                    use, dt, taken = Z if y < 6 else C, 8, 12
        elif z == 1:
            if q:
                dt, define = 8, N | H | C
            else:
                size, dt = 3, 12
        elif z == 2:
            dt, mem = 8, ("r:" if q else "w:") + ("bc", "de", "hl", "hl")[p]
        elif z == 3:
            dt = 8
        elif z in (4, 5, 6):
            if z == 6:
                size, dt = 2, 8
            else:
                define = Z | N | H
            if y == 6:
                dt, mem = 12, "w:hl" if z == 6 else "rw:hl"
        else:
            use = (0, 0, C, C, N | H | C, 0, 0, C)[y]
            define = (ALL, ALL, ALL, ALL, Z | H | C, N | H, N | H | C, N | H | C)[y]
    elif x <= 2:
        if op == 0x76:
            flow = "halt"
        elif z == 6:
            mem, dt = "r:hl", 8
        elif x == 1 and y == 6:
            mem, dt = "w:hl", 8
    elif z == 0:
        if y < 4:
            use, dt, taken, mem, flow = Z if y < 2 else C, 8, 20, "r:stack", "ret"
        elif q:
            size, dt, define = 2, 16 if p == 2 else 12, ALL
        else:
            size, dt, mem = 2, 12, "w" if p == 2 else "r"
    elif z == 1:
        if not q:
            dt, mem, define = 12, "r:stack", ALL if p == 3 else 0
        elif p < 2:
            dt, mem, flow = 16, "r:stack", "ret"
        elif p == 2:
            flow = "jp_hl"
        else:
            dt = 8
    elif z == 2 and y >= 4:
        size, dt, mem = (3 if q else 1), (16 if q else 8), "w" if p == 2 else "r"
        if not q:
            mem += ":ff00+c"
    elif (z in (2, 4) and y < 4) or op in (0xC3, 0xCD):
        size, dt, flow = 3, 16, "jp"
        if z >= 4:
            dt, mem, flow = 24, "w:stack", "call"
        if y < 4 and z in (2, 4):
            use, dt, taken = Z if y < 2 else C, 12, dt
    elif op == 0xCB:
        cb = raw[1]
        group, bit, indirect = cb >> 6, (cb >> 3) & 7, (cb & 7) == 6
        size, dt = 2, 8
        if indirect:
            dt, mem = (12, "r:hl") if group == 1 else (16, "rw:hl")
        if group == 0:
            use, define = C if bit in (2, 3) else 0, ALL
        elif group == 1:
            define = Z | N | H
    elif z == 5 and not q:
        dt, mem, use = 16, "w:stack", ALL if p == 3 else 0
    elif z == 6:
        dt, size = 8, 2
    elif z == 7:
        dt, mem, flow, target = 16, "w:stack", "call", y << 3
    elif op not in (0xF3, 0xFB):
        flow, dt = "trap", 0
    if x == 2 or (x == 3 and z == 6):
        use, define = C if y in (1, 3) else 0, ALL
    if len(raw) < size:
        raise ValueError(f"incomplete instruction at {key}")
    raw = raw[:size]
    imm = int.from_bytes(raw[1:], "little")
    if flow == "jr":
        target = (pc + size + (imm ^ 128) - 128) & 65535
    elif flow in ("jp", "call") and target is None:
        target = imm
    if mem in ("r", "w", "w16"):
        addr = 0xFF00 | imm if size == 2 else imm
        mem += ":" + alias(addr, mem.startswith("w"))
        if op == 8:
            mem += "+" + alias((addr + 1) & 65535, True)
    return Insn(key, raw, dt, taken or dt, use, define, mem, flow, target)


def instruction(rom: bytes, key: Key) -> Insn:
    return decode(fetch(rom, key, min(3, 16384 - (key[0] & 16383))), key)


class Graph:
    """A region with explicit entry points, exits and bank assumptions.

    A None edge materializes all flags. Extra cuts are possible bailouts
    *before* the instruction (time or address guard). Calls end a block;
    only proved summaries may replace an unknown callee/return edge.
    """

    def __init__(
        self,
        rom: bytes,
        bank: int,
        entries: tuple[int, ...],
        spans: tuple[tuple[int, int], ...],
        cuts=(),
    ):
        self.nodes: dict[Key, Insn] = {}
        self.edges: dict[Key, tuple[Key | None, ...]] = {}
        self.key = lambda pc: (pc, bank if pc >= 0x4000 else 0)
        self.cuts = {self.key(pc) for pc in cuts}
        work = [self.key(pc) for pc in entries]
        while work:
            key = work.pop()
            if key in self.nodes:
                continue
            i = instruction(rom, key)
            self.nodes[key] = i
            if not any(start <= i.pc and i.end <= end for start, end in spans):
                raise ValueError(f"instruction outside region {key}")
            targets = []
            for pc in i.successors():
                if pc is None or not any(a <= pc < b for a, b in spans):
                    targets.append(None)
                else:
                    targets.append(self.key(pc))
                    work.append(self.key(pc))
            self.edges[key] = tuple(targets)
        self.solve()

    def solve(self):
        live = {key: 0 for key in self.nodes}
        self.needed = {}
        changed = True
        while changed:
            changed = False
            for key, i in reversed(self.nodes.items()):
                out = 0
                for target in self.edges[key]:
                    out |= (
                        ALL if target is None or target in self.cuts else live[target]
                    )
                self.needed[key] = i.define & out
                incoming = i.use | (out & ~i.define)
                if incoming != live[key]:
                    live[key] = incoming
                    changed = True
        self.live = live

    def __getitem__(self, pc: int) -> Insn:
        return self.nodes[self.key(pc)]

    def measure(self, start: int, end: int, *taken: int) -> tuple[int, int]:
        """Return the T-cycles and retirement count of a selected path."""
        path = self.path(start, end, taken)
        return cost(path, taken), len(path)

    def path(self, start: int, end: int, taken=()) -> list[Insn]:
        """Follow a proved arm. Reject accidental loops or wrong endpoints."""
        result = []
        pc = start
        while True:
            i = self[pc]
            result.append(i)
            next_pc = (
                i.target
                if i.flow in ("jr", "jp") and (not i.conditional or pc in taken)
                else i.end
            )
            if next_pc == end:
                return result
            if next_pc is None or len(result) > len(self.nodes):
                raise ValueError(f"invalid path {start:x} to {end:x}")
            pc = next_pc
