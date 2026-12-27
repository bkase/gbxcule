"""CUDA lowering for proved straight-line pieces of a superblock.

Control flow is structured by the region builder. The builder establishes
the alias and event preconditions once for the entire piece. No general
bus access is allowed here. Missing proofs and unknown operations fail
translation, leaving the interpreter the only path for new regions.
"""

from .isa import ALL, Graph, H, Insn, N, Z, fetch


def ram(addr: int) -> str:
    if 0xD800 <= addr < 0xE000:
        return f"*bus.work(0x{addr:x})"
    if 0xC000 <= addr < 0xD800:
        return f"w[0x{addr - 0xC000:x}]"
    if 0xFF80 <= addr < 0xFFFF or addr in (
        0xFF24,
        0xFF42,
        0xFF43,
        0xFF47,
        0xFF48,
        0xFF49,
    ):
        return f"io[0x{addr & 255:x}]"
    raise ValueError(f"unsafe constant alias {addr:x}")


def op_code(i: Insn, need: int, loads: dict[int, str], stores: dict[int, str]) -> str:
    op, v, pc = i.op, i.imm, i.pc
    y, z = (op >> 3) & 7, op & 7
    p = y >> 1

    def reg(r):
        return "s.a" if r == 7 else loads[pc] if r == 6 else f"get(s,{r})"

    def put(r, val):
        if r == 6:
            return stores[pc].replace("$", val)
        return f"s.a = {val};" if r == 7 else f"put(s,{r},{val});"

    if op == 0:
        return ""
    if op < 64 and z == 7:
        return f"misc(s,{y});"
    if i.flow == "call":
        if i.conditional:
            return f"if (condition(s,{y & 3})) red_push(s,bus.stack,0x{i.end:x});"
        return f"red_push(s,bus.stack,0x{i.end:x});"
    if i.flow in ("ret", "jp", "jr", "jp_hl"):
        return ""  # control, including conditional pops, owned by builder
    if op in (0xFA, 0xF0):
        return f"s.a = {ram(v if op == 0xFA else v | 0xFF00)};"
    if op in (0xEA, 0xE0):
        addr = v if op == 0xEA else v | 0xFF00
        if addr == 0x2000:
            return "red_bank(s,bus,s.a);"
        if addr == 0xFF4A:
            return "s.wy = s.a;"
        return f"{ram(addr)} = s.a;"
    if op & 0xCF == 0xC5:
        return f"red_push(s,bus.stack,pair(s,{p},true));"
    if op & 0xCF == 0xC1:
        return f"set_pair(s,{p},red_pop(s,bus.stack),true);"
    if op & 0xCF == 1:
        return f"set_pair(s,{p},0x{v:x});"
    if op & 0xCF == 9:
        flags = ""
        if need:
            flags = "s.f = (s.f&Z) | (sum>65535 ? C:0) | (((s.hl^b^sum)&4096)>>7);"
        return f"{{ U b=pair(s,{p}), sum=s.hl+b; {flags} s.hl=word(sum); }}"
    if op & 0xC7 == 3:
        return f"set_pair(s,{p},pair(s,{p}){'-' if op & 8 else '+'}1);"
    if op in (0x0A, 0x1A):
        return f"s.a = {loads[pc]};"
    if op in (0x2A, 0x3A):
        return f"s.a = {loads[pc]}; s.hl = word(s.hl {1 if op == 0x2A else -1:+});"
    if op in (0x22, 0x32):
        return (
            stores[pc].replace("$", "s.a")
            + f" s.hl = word(s.hl {1 if op == 0x22 else -1:+});"
        )
    if op == 0x12:
        return stores[pc].replace("$", "s.a")
    if op == 0xF8 and not v:
        return "s.hl = s.sp;" + (" s.f = 0;" if need else "")
    if op == 0xF9:
        return "s.sp = s.hl;"
    if op < 64 and z == 6:
        return put(y, hex(v))
    if op < 64 and z in (4, 5):
        d = 1 if z == 4 else -1
        if not need:
            return put(y, f"lo({reg(y)}{d:+})")
        flags = ["s.f&C"]
        if need & Z:
            flags.append("zflag(result)")
        if need & N and d < 0:
            flags.append("N")
        if need & H:
            flags.append("(((old^result)&16)<<1)")
        return (
            f"{{ U old={reg(y)}, result=lo(old{d:+}); s.f={' | '.join(flags)}; "
            + put(y, "result")
            + " }"
        )
    if op == 0xCB:
        r, b = v & 7, (v >> 3) & 7
        if 64 <= v < 128:
            if not need:
                return ""
            return (
                f"s.f = (s.f&C) | {need & H} | (zflag({reg(r)} & {1 << b}) & {need});"
            )
        if v >= 128:
            mask = 1 << b
            return put(
                r, f"({reg(r)} | {mask})" if v >= 192 else f"({reg(r)} & {255 - mask})"
            )
        if v < 64:
            if not need and b in (4, 6):
                a = reg(r)
                return put(r, f"lo({a}<<1)" if b == 4 else f"lo(({a}>>4)|({a}<<4))")
            return put(r, f"rotate(s,{b},{reg(r)})")
    if 0x40 <= op < 0x80 and op != 0x76:
        return put(y, reg(z))
    if 0x80 <= op < 0xC0 or op & 0xC7 == 0xC6:
        rhs = reg(z) if op < 0xC0 else hex(v)
        if not need and y == 7:
            return ""
        if not need and y in (0, 2, 4, 5, 6):
            sign = {0: "+", 2: "-", 4: "&", 5: "^", 6: "|"}[y]
            return f"s.a = lo(s.a {sign} {rhs});"
        return f"alu(s,{y},{rhs});" + (f" s.f &= {need};" if need != ALL else "")
    raise ValueError(f"unlowered instruction {i}")


class Emitter:
    def __init__(self, graph: Graph):
        self.g = graph
        self.loads: dict[int, str] = {}
        self.stores: dict[int, str] = {}
        self.emitted = set()

    def charge(self, start: int, end: int, *taken: int) -> str:
        """Retire a folded path with the same costs as its decoded body."""
        ticks, count = self.g.measure(start, end, *taken)
        return f"dt+={ticks}; ic+={count};"

    def bind_wram(self, *, de_reads: bool = False) -> None:
        """Lower indirect accesses after the caller has proved their range.

        HL must stay in WRAM throughout this graph. DE reads require a
        separate proof. Other aliases still require per-instruction bindings.
        """
        for i in self.g.nodes.values():
            if i.memory in ("r:hl", "rw:hl"):
                self.loads[i.pc] = "*bus.work(s.hl)"
            if i.memory in ("w:hl", "rw:hl"):
                self.stores[i.pc] = "*bus.work(s.hl) = $;"
            if de_reads and i.memory == "r:de":
                self.loads[i.pc] = "*bus.work(s.bcde>>16)"

    def block(self, pc: int, end: int, *, custom=None) -> str:
        """One basic block with a selected final arm. The caller links it."""
        block = []
        while pc != end:
            i = self.g[pc]
            block.append(i)
            pc = i.end
            if pc > end or (pc != end and i.flow != "next"):
                raise ValueError(f"not a basic block: {i}")
        code = []
        for i in block:
            key = i.key
            self.emitted.add(key)
            if custom is not None:
                continue
            need = self.g.needed[key]
            lowered = op_code(i, need, self.loads, self.stores)
            if lowered:
                code.append(lowered)
            dead = i.define & ~need
            if dead:
                code.append(f"RED_POISON({dead});")
        if custom is not None:
            code.append(custom)
        cycles = sum(i.cycles for i in block)
        if block[-1].conditional:
            extra = block[-1].taken - block[-1].cycles
            code.append(f"dt += ({self.test(block[-1].pc)}) ? {extra} : 0;")
        code.append(f"dt += {cycles}; ic += {len(block)};")
        return "\n    ".join(code)

    def test(self, pc):
        i = self.g[pc]
        assert i.conditional
        return f"condition(s,{(i.op >> 3) & 3})"

    def table(self, rom):
        """Fold all 32 sprite records to a pair of small bit fields.

        Index is (tile & 15) + (tile >= a0 ? 16 : 0). Prove the packed
        formula exhaustively, including the unused and alternate frames.
        """
        base = self.g[0x4B57].imm
        assert self.g[0x4B40].imm == self.g[0x4B46].imm == 15
        assert self.g[0x4B42].imm == 16
        records = [
            int.from_bytes(fetch(rom, (base + 4 * j, 1), 4), "little")
            for j in range(32)
        ]
        bc, hl = records[0] & 65535, records[0] >> 16
        alt = sum(((x >> 16) != hl) << j for j, x in enumerate(records))
        stride = (max(records) >> 16) - hl
        for j, record in enumerate(records):
            offset = 2 * min(j >> 2, 2) + (j & 1) if j < 16 else 0
            if record != (bc + 4 * offset) | ((hl + stride * ((alt >> j) & 1)) << 16):
                raise ValueError(f"unexpected sprite table entry {j}")
        return f"""
        U idx = lo(s.hl);
        set_pair(s,0,{bc} + (idx < 16 ? 8*min(idx>>2,2u) + 4*(idx&1) : 0));
        s.hl = {hl} + {stride}*((0x{alt:x}u >> idx)&1);
        """

    def dag(
        self,
        entry: int,
        *,
        calls=None,
        exits=None,
        on_ret="goto finish;",
        on_jump="goto finish;",
    ):
        """Link straight-line blocks of an acyclic region. Every unknown
        edge exits to the interpreter. Compute the entry bound on all arms.

        A call summary is a fallthrough body and an upper cycle bound.
        CALL still pushes its real return PC. The summary must consume
        that slot. A linked exit sets PC first and checks the next budget
        at the destination. The builder proves any target entry guards.
        """
        g = self.g
        calls = calls or {}
        exits = exits or {}
        blocks = {}
        times = {}

        def label(pc):
            return f"L{g.key(entry)[1]}_{entry:x}_{pc:x}"

        def link(pc):
            if pc is None:
                raise ValueError("missing indirect transfer lowering")
            if g.key(pc) not in g.nodes:
                return f"s.pc={pc}; goto {exits.get(pc, 'finish')};", 0
            if pc in times:
                return f"goto {label(pc)};", times[pc]
            if pc in blocks:
                if pc == entry and g.key(pc) in g.cuts and pc in exits:
                    # Re-enter through the caller's address and cycle guards.
                    return f"s.pc={pc}; goto {exits[pc]};", 0
                raise ValueError(f"unbudgeted backedge {pc:x}")
            blocks[pc] = ""
            i = g[pc]
            dt = 0
            while i.flow == "next" and g.key(i.end) in g.nodes:
                dt += i.cycles
                i = g[i.end]
            block = self.block(pc, i.end)
            if i.op == 0xD9:
                raise ValueError("RETI requires explicit interrupt retirement")
            if i.flow in ("ret", "jp_hl"):
                take = (
                    "s.pc=red_pop(s,bus.stack); " + on_ret
                    if i.flow == "ret"
                    else "s.pc=s.hl; " + on_jump
                )
                t = 0
            elif i.flow == "call":
                if i.target in calls:
                    if i.conditional:
                        raise ValueError("conditional CALL cannot inline a leaf")
                    summary, bound = calls[i.target]
                    take, t = link(i.end)
                    block += summary
                    t += bound
                else:
                    take = f"s.pc={i.target}; goto {exits.get(i.target, 'finish')};"
                    t = 0
            else:
                take, t = link(i.target if i.flow != "next" else i.end)
            bound = i.taken + t
            if i.conditional:
                side, u = link(i.end)
                bound = max(bound, i.cycles + u)
                take = f"if ({self.test(i.pc)}) {{ {take} }} {side}"
            blocks[pc] = f"{label(pc)}: {{\n    {block}\n    {take}\n}}"
            times[pc] = dt + bound
            return f"goto {label(pc)};", dt + bound

        jump, bound = link(entry)
        return f"if (left-dt <= {bound}) goto finish; {jump}\n" + "\n".join(
            blocks.values()
        )
