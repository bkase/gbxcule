"""Frame boundaries and their fixed-bank callers."""

from .emit import Emitter
from .isa import cost


def frame(r):
    # HALT must be the last instruction. The original clock/IRQ path
    # sees the new halted bit and sleeps only after retiring the HALT.
    g = r.graph("delay_frame", (0x20AF, 0x20B4), ((0x20AF, 0x20BA),))
    head = g.path(0x20AF, 0x20B4)
    assert g[0x20B3].flow == "halt"
    r.add(
        0x20AF,
        "delay_frame",
        f"""
    if (left-dt<={cost(head)}) goto finish;
    {Emitter(g).block(0x20AF, 0x20B3)}
    dt+={g[0x20B3].cycles}; ++ic;
    s.pc=0x20b4; s.halted=1;
    goto finish;""",
    )
    wake = r.graph("wake", (0x20B4,), ((0x20B4, 0x20BA),))
    r.add(
        0x20B4,
        "wake",
        Emitter(wake).dag(
            0x20B4,
            on_ret="""
        if (s.pc==0x405 && s.sp>=STACK_BASE+24 && s.sp<=0xe000) goto start_frame;
        if (s.pc==0x402) goto delay_again;
        goto finish;""",
        ),
        "s.sp>=STACK_BASE && s.sp<=0xdffe",
    )
    for pc, label in ((0x3FF, "overworld_loop"), (0x402, "delay_again")):
        g = r.graph(label, (pc,), ((pc, pc + 3),))
        r.add(
            pc,
            label,
            Emitter(g).dag(pc, exits={0x20AF: "delay_frame"}),
            "s.sp>=STACK_BASE+2 && s.sp<=0xe000",
        )


def moving_tiles(r):
    """Both tile animations overwrite exactly 16 consecutive VRAM bytes."""
    g = r.graph("animate", (0x1ECA,), ((0x1ECA, 0x1F19),))

    def charge(start, end, *arms):
        path = g.path(start, end, arms)
        return cost(path, arms), len(path)

    # The final loop branch falls through for four fewer T-cycles.
    def loop(start, branch):
        ticks, count = charge(start, start, branch)
        return 16 * ticks - 4, 16 * count

    def total(*parts):
        ticks, count = map(sum, zip(*parts, strict=True))
        assert ticks <= 1024
        return f"dt+={ticks}; ic+={count};"

    def scroll(left):
        addr = 0x1EE8 if left else 0x1EE0
        arms = (0x1EDE,) if left else ()
        return total(
            charge(0x1ECA, addr, *arms),
            loop(addr, addr + 4),
            (0, 0) if left else charge(0x1EE6, 0x1EEE),
            charge(0x1EEE, 0x1EF2, 0x1EF1),
        )

    def flower(*arms):
        return total(
            charge(0x1ECA, 0x1F12, 0x1ECC, *arms),
            loop(0x1F12, 0x1F16),
            charge(0x1F18, 0x1F19),
        )

    assert g[0x1ECE].imm == 0x9140 and g[0x1F0D].imm == 0x9030
    assert [g[j].imm for j in (0x1F00, 0x1F05, 0x1F0A)] == [0x1F19, 0x1F29, 0x1F39]
    r.add(
        0x1ECA,
        "animate",
        f"""
    if (left-dt<=1100) goto finish;
    put(s,1,0);
    U phase=w[0x1085];
    if (s.a==21) {{
        io[0xd8]=0;
        phase &= 3;
        if (phase<2) {{ {flower(0x1F03)} }}
        else if (phase==2) {{ {flower(0x1F08)} }}
        else {{ {flower()} }}
        U source=0x1f19+16*(phase ? phase-1 : 0);
        const U *src=reinterpret_cast<const U *>(bus.v.rom+source-1);
        U *dst=reinterpret_cast<U *>(bus.ram+0x1030);
        #pragma unroll
        for (U j=0;j<4;++j) {{
            U value=__funnelshift_rc(__ldg(src+j),__ldg(src+j+1),8);
            dst[j]=value;
            if (j==3) s.a=value>>24;
        }}
        set_pair(s,1,0x9040);
        s.hl=source+16; s.f=Z|N|(phase<2 ? C : 0);
    }} else {{
        w[0x1085]=phase=(phase+1)&7;
        U *dst=reinterpret_cast<U *>(bus.ram+0x1140);
        #pragma unroll
        for (U j=0;j<4;++j) {{
            U x=dst[j];
            dst[j]=phase&4 ? ((x<<1)&0xfefefefe)|((x>>7)&0x01010101)
                           : ((x>>1)&0x7f7f7f7f)|((x<<7)&0x80808080);
        }}
        if (phase&4) {{ {scroll(True)} }} else {{ {scroll(False)} }}
        s.hl=0x9150; s.a=io[0xd7]; misc(s,1);
        if (s.f&C) {{
            dt+={cost(g.path(0x1EF2, 0x1EF6)) - g[0x1EF1].taken + g[0x1EF1].cycles};
            ic+=3; s.a=io[0xd8]=0; s.f=Z;
        }}
    }}
    s.pc=red_pop(s,bus.stack);
    if (s.pc==0x2051 && s.sp>=STACK_BASE+16) goto call_2051;
    goto finish;""",
        "s.sp>=STACK_BASE+14 && s.sp<=0xdffe",
    )


def overworld_loop(r):
    # All frame-local indirect WRAM references start from constants.
    # A call can leave the region at any time. Recheck SP on dynamic
    # returns before following any continuation that uses the stack.
    guard = "s.sp>=STACK_BASE+24 && s.sp<=0xe000"
    g = r.graph("palette", (0x20BA,), ((0x20BA, 0x20D1),))
    e = Emitter(g)
    # The subtraction constructs 2116 - unsigned byte, always in ROM0.
    assert g[0x20BE].imm == 0x2116
    e.loads = {pc: "__ldg(bus.v.rom+s.hl)" for pc in (0x20C7, 0x20CA, 0x20CD)}
    r.add(
        0x20BA,
        "palette",
        e.dag(
            0x20BA,
            on_ret="""
        if (s.pc==0x408 && s.sp<=0xe000) goto controls;
        goto finish;""",
        ),
        "s.sp>=STACK_BASE+22 && s.sp<=0xdffe",
    )
    exits = {
        0x101B: "script",
        0x20BA: "palette",
        0x5B5: "walking",
        0xF4D: "overworld_input",
        0x19A: "joypad",
        0x35D6: "bankswitch",
        0x2429: "update_sprites",
        0x3FF: "overworld_loop",
        0xD27: "advance",
    }
    for a, end, name in (
        (0x405, 0x408, "start_frame"),
        (0x408, 0x41A, "controls"),
        (0xF4D, 0xF57, "overworld_input"),
        (0xF57, 0xF5A, "read_controls"),
        (0xF5A, 0xF78, "input_done"),
        (0x41A, 0x422, "check_safari"),
        (0x422, 0x45E, "check_buttons"),
        (0x4EB, 0x51D, "direction"),
        (0x4CD, 0x4D5, "stationary"),
        (0x4D5, 0x4EB, "idle_done"),
        (0x5B5, 0x5C7, "walking"),
        (0x5C7, 0x5DF, "walking_done"),
    ):
        g = r.graph(name, (a,), ((a, end),))
        e = Emitter(g)
        e.bind_wram()
        ret = "goto finish;"
        if a == 0xF5A:
            ret = "if (s.pc==0x41a && s.sp<=0xe000) goto check_safari; goto finish;"
        r.add(
            a,
            name,
            e.dag(
                a, exits={**exits, 0x4EB: "direction", 0x4CD: "stationary"}, on_ret=ret
            ),
            "s.sp>=STACK_BASE+22 && s.sp<=0xdffe" if 0xF4D <= a < 0xF78 else guard,
        )

    g = r.graph("check_step", (0x5DF,), ((0x5DF, 0x603),))
    e = Emitter(g)
    e.bind_wram()
    r.add(0x5DF, "check_step", e.dag(0x5DF, exits={0x7BA: "connections"}), guard)

    g = r.graph("update_sprites", (0x2429,), ((0x2429, 0x2442),))
    e = Emitter(g)
    ret = """
    if (s.sp>=STACK_BASE+24 && s.sp<=0xe000) {
        if (s.pc==0x4d5) goto idle_done;
        if (s.pc==0x5c7) goto walking_done;
    }
    goto finish;"""
    r.add(
        0x2429,
        "update_sprites",
        e.dag(0x2429, exits={0x4C34: "update"}, on_ret=ret),
        "s.sp>=STACK_BASE+20 && s.sp<=0xdffe",
    )
    r.add(
        0x243B,
        "update_done",
        e.dag(0x243B, on_ret=ret),
        "s.sp>=STACK_BASE+18 && s.sp<=0xdffc",
    )


def scripts(r):
    """Inline only the no-boulder, idle-NPC route into a map script.

    Before changing anything, check all branch inputs. Every WRAM
    reference on this path is below D800, disjoint from the saved words.
    The first thunk and both bank-switch helpers leave stack residue.
    """
    g = r.graph(
        "script",
        (0x101B, 0x7225, 0x35E4),
        (
            (0x101B, 0x104C),
            (0x310E, 0x311C),
            (0x12BC, 0x12DA),
            (0x35BC, 0x35D6),
            (0x35D6, 0x35EC),
            (0x7225, 0x722B),
        ),
        3,
    )
    arms = (0x722A, 0x102B, 0x311B)
    path = []
    for a, end in (
        (0x101B, 0x1026),
        (0x35D6, 0x35E4),
        (0x7225, 0x722B),
        (0x35E4, 0x35EC),
        (0x1026, 0x103B),
        (0x310E, 0x311C),
        (0x103B, 0x1041),
        (0x12BC, 0x12C6),
        (0x35BC, 0x35CD),
        (0x12C6, 0x12D0),
        (0x35CD, 0x35D6),
        (0x12D0, 0x12DA),
        (0x1041, 0x104C),
    ):
        path += g.path(a, end, arms)
    assert g[0x1020].imm == 0x7225 and g[0x12C6].imm == 0x423D
    assert g[0x1047].imm == 0x104C and g[0x35DF].imm == 0x35E4
    r.add(
        0x101B,
        "script",
        f"""
    if (left-dt<={cost(path, arms)} || (w[0x1728]&1) || (w[0xd60]&2) ||
        (w[0x1736]&1) || w[0xc57]) goto finish;
    U bank=io[0xb8], target=__ldg(bus.v.rom+0xc23d+w[0x135e]);
    w[0xf09]=3; w[0xf08]=bank;
    io[0xe8]=io[0xb8]=target;
    red_bank(s,bus,target);
    red_push(s,bus.stack,0x104c); red_push(s,bus.stack,0xd736);
    red_push(s,bus.stack,word(s.bcde));
    red_push(s,bus.stack,0x12d0); red_push(s,bus.stack,(bank<<8)|s.f);
    red_push(s,bus.stack,0x35e4);
    s.sp+=10;
    set_pair(s,1,0x104c);
    s.a=w[0x136e]; s.f=Z;
    s.pc=s.hl=w[0x136e]|(w[0x136f]<<8);
    dt+={cost(path, arms)}; ic+={len(path)};
    if (s.pc==0x4b0e && s.rom1==7*16384) goto lab;
    goto finish;""",
        "s.sp>=STACK_BASE+16 && s.sp<=0xe000",
    )
    g = r.graph("script_call", (0x3D97,), ((0x3D97, 0x3DA7),))
    e = Emitter(g)
    e.loads = {
        i.pc: "__ldg(bus.rom(s,s.hl))" for i in g.nodes.values() if i.memory == "r:hl"
    }
    r.add(
        0x3D97,
        "script_call",
        e.dag(
            0x3D97,
            on_jump="""
          if (s.pc==0x5009 && s.rom1==7*16384) goto lab_return;
          goto finish;""",
        ),
        "s.sp>=STACK_BASE+8 && s.sp<=0xe000 && s.hl+lo(2*s.a)<0x7fff"
        " && s.rom1<=0xfc000 && !(s.rom1&16383)",
    )
    g = r.graph("script_pop", (0x3DA7,), ((0x3DA7, 0x3DAB),))
    r.add(
        0x3DA7,
        "script_pop",
        Emitter(g).dag(
            0x3DA7,
            on_ret="""
        if (s.pc==0x104c && s.sp<=0xdffe) goto script_return;
        goto finish;""",
        ),
        "s.sp>=STACK_BASE && s.sp<=0xdff8",
    )
    # The table dispatcher pushed 3da7. Read the actual stack even
    # for the one-instruction callback and continue through the caller.
    g = r.graph("lab_return", (0x5009,), ((0x5009, 0x500A),), 7)
    r.parts.append(
        "lab_return: {"
        + Emitter(g).dag(
            0x5009,
            on_ret="if (s.pc==0x3da7 && s.sp<=0xdff8) goto script_pop; goto finish;",
        )
        + "}"
    )
    g = r.graph("script_return", (0x104C,), ((0x104C, 0x104D),))
    r.add(
        0x104C,
        "script_return",
        Emitter(g).dag(
            0x104C,
            on_ret="""
        if (s.pc==0xf57 && s.sp>=STACK_BASE+22 && s.sp<=0xdffe) goto read_controls;
        goto finish;""",
        ),
        "s.sp>=STACK_BASE && s.sp<=0xdffe",
    )


def connections(r):
    """An interior step falls through all four map-boundary checks."""
    g = r.graph(
        "connections",
        (0x7BA,),
        (
            (0x7BA, 0x7C1),
            (0x7FE, 0x805),
            (0x842, 0x849),
            (0x879, 0x880),
            (0x8C6, 0x8C9),
        ),
    )
    r.add(
        0x7BA,
        "connections",
        Emitter(g).dag(0x7BA, exits={0x3FF: "overworld_loop"}),
        "s.sp>=STACK_BASE+2 && s.sp<=0xe000",
    )
    # The callee can return only to the bank switch stub. A dynamic
    # return requires rechecking the caller's stack bounds.
    g = r.graph("safari", (0x6988,), ((0x6988, 0x6997), (0x69AB, 0x69B0)), 7)
    e = Emitter(g)
    e.bind_wram()
    r.add(
        0x6988,
        "safari",
        e.dag(
            0x6988,
            on_ret="if (s.pc==0x35e4 && s.sp>=STACK_BASE+16 && s.sp<=0xdffc) "
            "goto bank_return;"
            " goto finish;",
        ),
        "s.rom1==7*16384 && s.sp>=STACK_BASE+8 && s.sp<=0xdffe",
    )
    g = r.graph("lab", (0x4B0E,), ((0x4B0E, 0x4B28),), 7)
    r.add(
        0x4B0E,
        "lab",
        Emitter(g).dag(0x4B0E, exits={0x3D97: "script_call"}),
        "s.rom1==7*16384 && s.sp>=STACK_BASE+8 && s.sp<=0xe000",
    )
    g = r.graph("schedule_column", (0xEF7,), ((0xEF7, 0xF07),), cuts=(0xEF7,))
    step, n = g.measure(0xEF7, 0xEF7, 0xF05)
    assert g.measure(0xEF7, 0xEF7, 0xF01, 0xF05) == (step, n - 1)
    r.add(
        0xEF7,
        "schedule_column",
        f"""
    U dest=s.bcde>>16, count=lo(s.bcde);
    #pragma unroll 1
    while (left-dt>{step} && dest-0xc000<8191 && s.hl-0xc000<8191) {{
        *bus.work(dest)=*bus.work(s.hl);
        *bus.work(dest+1)=*bus.work(s.hl+1);
        s.hl+=20; s.a=lo(s.hl);
        dest+=2; count=lo(count-1);
        s.bcde=(dest<<16)|(s.bcde&0xff00)|count;
        s.f=N|zflag(count)|((count&15)==15 ? H : 0)|(s.a<19 ? C : 0);
        dt+={step}-(count ? 0 : 4); ic+={n}-(s.a>=19);
        if (!count) {{ s.pc=0xf07; break; }}
    }}
    goto finish;""",
    )
