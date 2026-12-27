"""Certify one path of the text wait by symbolic execution at build time.

No guest stack slots are assumed dead. Keep a private, byte-addressed
memory for the top eight bytes and propagate pushes, pops and returns.
The only permitted WRAM addresses are below d800, disjoint from it.
All interprocedural edges (including JP HL) and mapper effects are resolved
from the decoded operands. A change to the proof fails the build.
"""

from .isa import H, Insn, N, Z, fetch, instruction

Value = str | int


def certify(rom: bytes) -> tuple[list[Insn], int, str]:
    # The guard in the emitted code establishes this abstract input. Only
    # equality to zero, bit 5 and the three CPs observe the indicated bytes.
    mem: dict[int, Value] = {
        0xD09B: 0,
        0xC4F2: 0xEE,
        0xFF8B: "counter",
        0xFFB8: "bank",
        0xFFF8: "joy",
        0xFFB1: "joy",
        0xD730: "script",
        0xCD6B: 0,
        0xFFB7: 0,
        0xFFD5: "delay",
        0xD12B: "mode",
    }
    stack: dict[int, Value] = {}
    written = set()
    regs: dict[str, Value] = dict(h="old_h", l="old_l", c="c")
    r = "bcdehl_a"
    pc, sp, cycles = 0x3872, 0, 0
    mapping: Value = "unknown"
    banks = []
    path = []

    def pair(name):
        hi, lo = (regs[k] for k in name)
        assert isinstance(hi, int) and isinstance(lo, int)
        return hi * 256 + lo

    def push(hi, lo):
        nonlocal sp
        sp -= 2
        assert -8 <= sp <= -2
        stack[sp], stack[sp + 1] = lo, hi

    def pop():
        nonlocal sp
        sp += 2
        assert sp <= 0
        return stack[sp - 1], stack[sp - 2]

    def write(addr, value):
        nonlocal mapping
        if addr == 0x2000:
            mapping = value
            banks.append(value)
        else:
            assert 0xC000 <= addr < 0xD800 or 0xFF80 <= addr < 0xFFFF
            mem[addr] = value
            written.add(addr)

    while not path or pc != 0x3872:
        assert len(path) < 160
        bank = 0 if pc < 0x4000 else mapping
        assert isinstance(bank, int)
        assert 1 <= bank < 64 if pc >= 0x4000 else bank == 0
        i = instruction(rom, (pc, bank))
        path.append(i)
        op, v, pc = i.op, i.imm, i.end
        take = True
        if i.conditional:
            # NZ, Z or NC. A symbolic DEC has nonzero result, H unknown.
            flags = regs["f"]
            assert isinstance(flags, int) or flags == "dec_f" and op == 0xC0
            take = flags == "dec_f" or (
                isinstance(flags, int) and bool(flags & i.use) == bool(op & 8)
            )
        cycles += i.taken if take else i.cycles
        if not take:
            continue
        if i.flow in ("jr", "jp", "call"):
            if i.flow == "call":
                push(pc >> 8, pc & 255)
            assert i.target is not None
            pc = i.target
        elif i.flow == "jp_hl":
            pc = pair("hl")
        elif i.flow == "ret":
            hi, lo = pop()
            assert isinstance(hi, int) and isinstance(lo, int)
            pc = hi * 256 + lo
        elif op in (0xE5, 0xF5, 0xD5):
            a, b = {0xE5: "hl", 0xF5: "af", 0xD5: "de"}[op]
            push(regs[a], regs[b])
        elif op in (0xE1, 0xF1):
            a, b = "hl" if op == 0xE1 else "af"
            regs[a], regs[b] = pop()
        elif op in (0xF0, 0xFA, 0x7E, 0x1A):
            addr = (
                pair("hl")
                if op == 0x7E
                else pair("de")
                if op == 0x1A
                else v | (0xFF00 if op == 0xF0 else 0)
            )
            if addr < 0x8000:
                assert isinstance(mapping, int) and addr >= 0x4000
                regs["a"] = fetch(rom, (addr, mapping), 1)[0]
            else:
                regs["a"] = mem[addr]
        elif op in (0xE0, 0xEA):
            write(v | (0xFF00 if op == 0xE0 else 0), regs["a"])
        elif op in (0x22, 0x71):
            addr = pair("hl")
            write(addr, regs["a" if op == 0x22 else "c"])
            if op == 0x22:
                regs["h"], regs["l"] = divmod(addr + 1, 256)
        elif op in (0x11, 0x21):
            a, b = "de" if op == 0x11 else "hl"
            regs[a], regs[b] = divmod(v, 256)
        elif op in (0x13, 0x19):
            n = pair("de") + (pair("hl") if op == 0x19 else 1)
            assert n <= 65535
            a, b = "hl" if op == 0x19 else "de"
            regs[a], regs[b] = divmod(n, 256)
            if op == 0x19:
                assert regs["f"] == H and n == 0x7F00
                regs["f"] = 0
        elif op == 0x3E:
            regs["a"] = v
        elif 0x40 <= op < 0x80:
            regs[r[(op >> 3) & 7]] = regs[r[op & 7]]
        elif op == 0x3D:
            assert regs["a"] == "counter"
            regs.update(a="decremented", f="dec_f")
        elif op == 0xCB:
            assert v == 0x6F and regs["a"] == "script"
            # BIT 5,A. Carry is dead before any observation.
            regs["f"] = Z | H
        elif op in (0xA8, 0xAF):
            assert regs["a"] == regs[r[op & 7]]
            regs.update(a=0, f=Z)
        elif op in (0xA0, 0xA3, 0xA7, 0xE6):
            assert regs["a"] in (0, "delay")
            regs["f"] = H | (Z if regs["a"] == 0 else 0)
        elif op in (0xFE, 0xB8):
            left, right = regs["a"], v if op == 0xFE else regs["b"]
            # These comparisons only feed Z tests. The carry after CP B
            # also feeds DEC, and is known clear on the equal arm.
            assert (left, right) in (
                (0xEE, 0xEE),
                ("joy", 15),
                ("mode", 2),
                ("mode", 3),
                ("mode", 5),
            )
            regs["f"] = N | (Z if left == right else 0)
        elif op in (0x87, 0x83):
            a, b = regs["a"], regs[r[op & 7]]
            assert isinstance(a, int) and isinstance(b, int) and a + b < 256
            regs.update(a=a + b, f=H if (a & 15) + (b & 15) > 15 else 0)
        else:
            raise ValueError(f"unsupported wait instruction {i}")

    # The 019c push exposing DEC H is popped by 01a7. AND at 3836
    # kills its flags. CALL 7e49 overwrites that pair and PUSH DE at
    # 3e8b leaves 3e8d there. No other write or read aliases the stack.
    assert sp == 0 and banks == [3, "bank", 19, 1, "bank"]
    assert [stack[j] for j in range(-8, 0, 2)] == [0xA7, 0x8D, Z, 0x8B]
    assert [stack[j] for j in range(-7, 0, 2)] == [1, 0x3E, "bank", 0x38]
    assert regs == dict(a=0, f=Z | H, b="joy", c="c", d=0x3E, e=0x8D, h=0x5A, l=0x5F)
    # All inputs to the next path are invariant except HL and the
    # countdown. HL is only observed by the two Predef scratch stores.
    assert {a: mem[a] for a in written} == {
        0xFF8B: "decremented",
        0xFFB8: "bank",
        0xFFB1: "joy",
        0xFFB2: 0,
        0xFFB3: 0,
        0xFFB4: "joy",
        0xFFB5: 0,
        0xCC4E: 45,
        0xCF12: "bank",
        0xCC4F: "old_h",
        0xCC50: "old_l",
        0xCC51: 0,
        0xCC52: "joy",
        0xCC53: "joy",
        0xCC54: "c",
        0xD0B7: 1,
    }
    assert (len(path), cycles) == (127, 1364)
    code = f"""
    U counter = io[0x8b], joy = io[0xf8], bank = io[0xb8];
    if (s.sp < 0xd808 || s.sp > 0xe000 || counter < 2 || w[0x109b] ||
        w[0x4f2] != 0xee || joy == 15 || io[0xb1] != joy || (w[0x1730] & 32) ||
        w[0xd6b] || io[0xb7] || !io[0xd5] ||
        w[0x112b] == 2 || w[0x112b] == 3 || w[0x112b] == 5) return 0;
    U n = min(counter - 1, (left - 1) / {cycles});
    if (!n) return 0;
    U old_hl = n == 1 ? s.hl : 0x5a5f;
    B *stack = w + (s.sp - 0xc008);
    stack[0] = 0xa7; stack[1] = 1; stack[2] = 0x8d; stack[3] = 0x3e;
    stack[4] = Z; stack[5] = bank; stack[6] = 0x8b; stack[7] = 0x38;
    io[0x8b] = counter - n;
    io[0xb2] = io[0xb3] = io[0xb5] = 0;
    io[0xb4] = joy;
    w[0xc4e] = 45; w[0xf12] = bank;
    w[0xc4f] = old_hl >> 8; w[0xc50] = lo(old_hl);
    w[0xc51] = 0; w[0xc52] = w[0xc53] = joy; w[0xc54] = lo(s.bcde);
    w[0x10b7] = 1;
    red_bank(s, bus, bank);
    s.a = 0; s.f = Z | H; s.hl = 0x5a5f;
    s.bcde = 0x3e8d0000 | (joy << 8) | lo(s.bcde);
    s.instr_count += n * {len(path)};
    return n * {cycles};
    """
    return path, cycles, code
