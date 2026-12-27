"""Certify one path of the text wait by symbolic execution at build time.

No guest stack slots are assumed dead. Keep a private, byte-addressed
memory for the top eight bytes and propagate pushes, pops and returns.
The only permitted WRAM addresses are below d800, disjoint from it.
All interprocedural edges (including JP HL) and mapper effects are resolved
from the decoded operands. A change to the proof fails the build.
"""

from .isa import H, Insn, N, Z, cost, fetch, instruction

Value = str | int


def certify(
    rom: bytes, visible: bool = True, repeat: bool = False, stopped: bool = False
) -> list[Insn]:
    assert not (visible and stopped)
    # The guard in the emitted code establishes this abstract input. Only
    # equality to zero, bit 5 and the three CPs observe the indicated bytes.
    mem: dict[int, Value] = {
        0xD09B: 0,
        0xC4F2: 0xEE if visible else "other",
        0xFF8B: 0 if stopped else "counter",
        0xFFB8: "bank",
        0xFFF8: "joy",
        0xFFB1: "joy",
        0xD730: "script",
        0xCD6B: 0,
        0xFFB7: int(repeat),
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
            assert regs["a"] in (0, 1, "delay", "counter")
            regs["f"] = H | (Z if regs["a"] == 0 else 0)
        elif op in (0xFE, 0xB8):
            left, right = regs["a"], v if op == 0xFE else regs["b"]
            # These comparisons only feed Z tests. The carry after CP B
            # also feeds DEC, and is known clear on the equal arm.
            assert (left, right) in (
                (0xEE, 0xEE if visible else "other"),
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
        **({} if stopped else {0xFF8B: "decremented"}),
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
    assert (len(path), cycles) == (
        127 + 2 * (not visible) + repeat - 3 * stopped,
        1364 + 16 * (not visible) + 8 * repeat - 24 * stopped,
    )
    return path


def text(r):
    for visible in (True, False):
        for repeat in (True, False):
            path = certify(r.rom, visible, repeat)
            r.extra.extend(path)
            if not visible:
                # A hidden arrow already at zero returns at 3c26. It
                # neither decrements nor toggles until an outside event.
                r.extra.extend(certify(r.rom, visible, repeat, stopped=True))
    code = """
    U counter = io[0x8b], joy = io[0xf8], bank = io[0xb8];
    if (s.sp < STACK_BASE+8 || s.sp > 0xe000 || counter == 1 || w[0x109b] ||
        joy == 15 || io[0xb1] != joy || (w[0x1730] & 32) ||
        w[0xd6b] || !io[0xd5] ||
        w[0x112b] == 2 || w[0x112b] == 3 || w[0x112b] == 5) return 0;
    bool visible = w[0x4f2] == 0xee;
    if (visible && !counter) return 0;
    U repeat = io[0xb7]!=0;
    U ticks = (visible ? 1364 : counter ? 1380 : 1356)+8*repeat;
    U n = (left - 1) / ticks;
    if (counter) n = min(n, counter - 1);
    if (!n) return 0;
    U old_hl = n == 1 ? s.hl : 0x5a5f;
    B *stack = bus.stack + (s.sp - (STACK_BASE+8));
    stack[0] = 0xa7; stack[1] = 1; stack[2] = 0x8d; stack[3] = 0x3e;
    stack[4] = Z; stack[5] = bank; stack[6] = 0x8b; stack[7] = 0x38;
    if (counter) io[0x8b] = counter - n;
    io[0xb2] = io[0xb3] = io[0xb5] = 0;
    io[0xb4] = joy;
    w[0xc4e] = 45; w[0xf12] = bank;
    w[0xc4f] = old_hl >> 8; w[0xc50] = lo(old_hl);
    w[0xc51] = 0; w[0xc52] = w[0xc53] = joy; w[0xc54] = lo(s.bcde);
    w[0x10b7] = 1;
    red_bank(s, bus, bank);
    s.a = 0; s.f = Z | H; s.hl = 0x5a5f;
    s.bcde = 0x3e8d0000 | (joy << 8) | lo(s.bcde);
    s.instr_count += n * ((visible ? 127 : counter ? 129 : 126)+repeat);
    return n * ticks;
    """
    r.add(0x3872, "wait_button", code, "left>1356")


def menu(r):
    """The idle menu tests CC34 but does not store its decrement.

    The arrow is hidden with no blink timer. Every iteration saves the
    same HL, writes the same Joypad outputs and leaves the same DEC flags.
    Only the LDH B4 branch varies in length, selected by the repeat mode.
    """

    entry = 0x3AD9
    g = r.graph(
        "wait_menu",
        (entry,),
        (
            (entry, 0x3AE0),
            (0x3AE8, 0x3B01),
            (0x3831, 0x3844),
            (0x3849, 0x3852),
            (0x3C04, 0x3C0B),
            (0x3C23, 0x3C27),
        ),
        cuts=(entry,),
    )
    joy = list(r.graphs["joypad"].nodes.values()) + r.graphs["joy_state"].path(
        0x4000, 0x4027
    )
    arms = (0x3ADE, 0x3839, 0x3842, 0x4026, 0x3C09, 0x3C26)
    loop = (
        g.path(entry, entry, arms)
        + g.path(0x3831, 0x3852, arms)
        + joy
        + g.path(0x3C04, 0x3C27, arms)
    )
    ticks = cost(loop, arms)
    assert g[0x3AF2].imm == 0xC48E and g[0x3AF9].imm == 0xCC34
    assert g[0x383B].imm == 0xB4
    r.add(
        entry,
        "menu",
        f"""
    U joy=io[0xf8], bank=io[0xb8], tile=w[0x48e], limit=w[0xc34];
    if (s.sp<STACK_BASE+8 || s.sp>0xe000 || w[0x109b] || joy==15 || io[0xb1]!=joy ||
        (w[0x1730]&32) || w[0xd6b] || !io[0xd5] || tile==0xee || io[0x8b] || limit==1)
        {{
            if (s.sp>=STACK_BASE+20 && s.sp<=0xe000 && !s.trial_sp) goto menu_enter;
            return 0;
        }}
    U repeat = io[0xb7]!=0;
    U ticks = {ticks}+{g[0x383B].cycles + g[0x3839].cycles - g[0x3839].taken}*repeat;
    U n = (left-1)/ticks;
    if (!n) {{ if (s.sp>=STACK_BASE+20 && !s.trial_sp) goto menu_enter; return 0; }}
    red_push(s,bus.stack,s.hl); red_push(s,bus.stack,0x3af8);
    red_push(s,bus.stack,(bank<<8)|Z|H); red_push(s,bus.stack,0x1a7);
    s.sp += 8;
    io[0xb2]=io[0xb3]=io[0xb5]=0; io[0xb4]=joy;
    red_bank(s,bus,bank);
    s.bcde=(joy<<16)|(tile<<8)|lo(s.bcde);
    s.a=lo(limit-1); s.f=N|((limit&15) ? 0 : H);
    s.instr_count += n*({len(loop)}+repeat);
    return n*ticks;
    """,
    )

    # This wait has no blink timer. The first Joypad push observes the
    # caller's F. Subsequent iterations push Z|H from the final AND 3.
    wait = r.graph("dex_wait", (0x4423,), ((0x4423, 0x442C),), 16, cuts=(0x4423,))
    loop = wait.path(0x4423, 0x4423, (0x442A,)) + g.path(0x3831, 0x3852, arms) + joy
    ticks = cost(loop, arms + (0x442A,))
    r.add(
        0x4423,
        "dex_wait",
        f"""
    U joy=io[0xf8], bank=io[0xb8], repeat=io[0xb7]!=0;
    if (s.sp<STACK_BASE+8 || s.sp>0xe000 || (bank&63)!=16 || joy==15 || io[0xb1]!=joy ||
        (w[0x1730]&32) || w[0xd6b] || !io[0xd5]) return 0;
    U ticks={ticks}+8*repeat, n=(left-1)/ticks;
    if (!n) return 0;
    red_push(s,bus.stack,0x4426); red_push(s,bus.stack,0x3834);
    red_push(s,bus.stack,(bank<<8)|(n==1 ? s.f : Z|H)); red_push(s,bus.stack,0x1a7);
    s.sp+=8;
    red_bank(s,bus,bank);
    io[0xb2]=io[0xb3]=io[0xb5]=0; io[0xb4]=joy;
    s.bcde=(joy<<16)|(joy<<8)|lo(s.bcde); s.a=0; s.f=Z|H;
    s.instr_count+=n*({len(loop)}+repeat);
    return n*ticks;
    """,
        "s.rom1==16*16384",
    )


def glyph(r):
    """The common printable arm always falls through 20 control tests."""
    g = r.graph("glyph", (0x1956,), ((0x1956, 0x19E8),))
    path = g.path(0x1956, 0x19E8, (0x1959, 0x1961, 0x1977))
    assert all(i.imm < 0x60 for i in path if i.op == 0xFE)
    assert g[0x19DF].imm == 0x5A and g[0x19E5].target == 0x38D3
    step = cost(path, (0x1959, 0x1961, 0x1977))
    r.add(
        0x1956,
        "glyph",
        f"""
    U de=s.bcde>>16;
    if (left<={step} || s.hl-0xc000>=8192) goto finish;
    U value;
    if (de<0x8000) value=__ldg(bus.rom(s,de));
    else if (de-0xc000<8192) value=*bus.work(de);
    else goto finish;
    if (value<0x60) goto finish;
    s.a=value; alu(s,7,0x5a);
    *bus.work(s.hl)=value; ++s.hl;
    red_push(s,bus.stack,0x19e8);
    s.pc=0x38d3; ic={len(path)}; dt={step};
    if (s.sp>=STACK_BASE+12) goto print_start;
    goto finish;""",
        "s.sp>=STACK_BASE+8 && s.sp<=0xdffe",
    )


def input_waits(r):
    """Held-button letter delay, menu exits and the arrow timer."""
    from .emit import Emitter

    g = r.graph("print_start", (0x38D3,), ((0x38D3, 0x38F6),))
    r.add(
        0x38D3,
        "print_start",
        Emitter(g).dag(0x38D3, exits={0x38F6: "print_wait"}),
        "s.sp>=STACK_BASE+12 && s.sp<=0xdffe",
    )
    g = r.graph("print_end", (0x390F,), ((0x390F, 0x3913),))
    r.add(
        0x390F, "print_end", Emitter(g).dag(0x390F), "s.sp>=STACK_BASE && s.sp<=0xdff8"
    )
    g = r.graph("print_wait", (0x38F6,), ((0x38F6, 0x390F),), cuts=(0x38F6,))
    arms = (0x38FD, 0x3903, 0x390D, 0x4026)
    loop = (
        g.path(0x38F6, 0x38F6, arms)
        + list(r.graphs["joypad"].nodes.values())
        + r.graphs["joy_state"].path(0x4000, 0x4027, arms)
    )
    ticks = cost(loop, arms)
    # The first Joypad call saves the original flags in its bank slot.
    # On later iterations this byte is the result of AND delay, always H.
    r.add(
        0x38F6,
        "print_wait",
        f"""
    U n=(left-dt-1)/{ticks}, joy=io[0xf8], bank=io[0xb8];
    if (!n || (joy&3) || io[0xb1]!=joy || (w[0x1730]&32) || w[0xd6b] || !io[0xd5]) {{
        if (left-dt<=24 || s.trial_sp) goto finish;
        {Emitter(g).block(0x38F6, 0x38F9)}
        s.pc=0x19a;
        goto joypad;
    }}
    red_push(s,bus.stack,0x38f9); red_push(s,bus.stack,(bank<<8)|(n==1 ? s.f : H));
    red_push(s,bus.stack,0x1a7);
    s.sp+=6;
    red_bank(s,bus,bank);
    io[0xb2]=io[0xb3]=0; io[0xb4]=joy;
    s.bcde=(joy<<16)|(joy<<8)|lo(s.bcde);
    s.a=io[0xd5]; s.f=H;
    ic+=n*{len(loop)}; dt+=n*{ticks};
    goto finish;""",
        "s.sp>=STACK_BASE+6 && s.sp<=0xe000",
    )
    g = r.graph("menu_enter", (0x3AD9,), ((0x3AD9, 0x3AEC),))
    e = Emitter(g)
    r.parts.append(
        "menu_enter: {"
        + e.dag(0x3AD9, exits={0x3831: "button", 0x35D6: "bankswitch"})
        + "}"
    )
    r.add(
        0x3AE8,
        "menu_read",
        e.dag(0x3AE8, exits={0x3831: "button"}),
        "s.sp>=STACK_BASE+18 && s.sp<=0xdffe",
    )
    g = r.graph("menu_after", (0x3AEC,), ((0x3AEC, 0x3B01),))
    r.add(
        0x3AEC,
        "menu_after",
        Emitter(g).dag(0x3AEC, exits={0x3C04: "blink"}),
        "s.sp>=STACK_BASE+20 && s.sp<=0xe000",
    )
    r.add(
        0x3AF8,
        "menu_resume",
        Emitter(g).dag(0x3AF8),
        "s.sp>=STACK_BASE+18 && s.sp<=0xdffe",
    )
    g = r.graph("blink", (0x3C04,), ((0x3C04, 0x3C3C),))
    e = Emitter(g)
    e.bind_wram()
    r.add(
        0x3C04,
        "blink",
        e.dag(
            0x3C04,
            on_ret="""
        if (s.pc==0x3af8 && s.sp<=0xdffe) goto menu_resume;
        goto finish;""",
        ),
        "s.sp>=STACK_BASE+16 && s.sp<=0xdffe && s.hl-0xc000<8192",
    )
