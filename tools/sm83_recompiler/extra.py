"""Additional hot paths. All tables and relocated calls come from ROM."""

from .isa import fetch
from .regions import cost


def predef(r):
    # Inline the pointer lookup for indices 0..127. The doubled A in the
    # helper is byte-wide. Above 127 it wraps before ADD E, so bail out.
    pre = r.graph("predef", (0x3E6D,), ((0x3E6D, 0x3E8D),))
    bank = pre[0x3E76].imm
    assert bank == 19 and pre[0x3E7D].target == 0x7E49
    lookup = r.graph("get_predef", (0x7E49,), ((0x7E49, 0x7E79),), bank)
    base = lookup[0x7E5B].imm
    assert base == 0x7E79 and base + 128 * 3 <= 0x8000
    assert fetch(r.rom, (base + 18 * 3, bank), 3) == bytes.fromhex("03a671")
    path = list(pre.nodes.values()) + lookup.path(0x7E49, 0x7E79, (0x7E68,))
    ticks = cost(path, (0x7E68,))
    # The carry and noncarry arms cost the same but INC D retires once
    # more. ADD HL,DE preserves the zero of the low byte of 3*A.
    guard = "s.sp>=0xd810 && s.sp<=0xdffe"
    r.add(
        0x3E6D,
        "predef",
        f"""
    if (s.a>=128 || left<={ticks}) goto finish;
    U index = s.a, offset = 3*index, mirror = io[0xb8];
    w[0xc4e] = index; w[0xf12] = mirror;
    red_push(s,w,(mirror<<8)|s.f);
    w[0xc4f] = s.hl>>8; w[0xc50] = lo(s.hl);
    w[0xc51] = get(s,2); w[0xc52] = get(s,3);
    w[0xc53] = get(s,0); w[0xc54] = get(s,1);
    const B *table = bus.v.rom + {bank * 16384 + base % 16384};
    U target = index==18 ? 3 : __ldg(table+offset);
    s.hl = index==18 ? 0x71a6 : __ldg(table+offset+1)|(__ldg(table+offset+2)<<8);
    io[0xb8] = w[0x10b7] = target;
    red_bank(s,bus,target);
    s.f = zflag(lo(offset));
    set_pair(s,1,{pre[0x3E88].imm});
    red_push(s,w,{pre[0x3E88].imm});
    s.pc = s.hl; s.a = target;
    ic = {len(path)} + (offset>255); dt = {ticks};
    if (index==18) goto hidden;
    goto finish;""",
        guard,
    )

    # Search the fixed WRAM object list. A non-terminating list reaches
    # the scalar guard at d800; never pre-scan a dynamic guest address.
    g = r.graph(
        "hidden",
        (0x71A6,),
        ((0x71A6, 0x71C8), (0x71E6, 0x720C), (0x721C, 0x7225)),
        3,
        cuts=(0x71AE,),
    )
    setup = g.path(0x71A6, 0x71AE)
    miss = g.path(0x71AE, 0x71AE, (0x71B5,))
    sentinel = g.path(0x71AE, 0x71C8, (0x71B1,))
    # CALL / RET and the four-op shift backedge use real stack residues.
    hit = (
        g.path(0x71AE, 0x71C0)
        + g.path(0x71E6, 0x7225, (0x71F7, 0x71FE, 0x720A))
        + g.path(0x71C0, 0x71C8)
    )
    shift = g.path(0x71FD, 0x71FD)
    match = cost(hit, (0x71F7, 0x71FE, 0x720A))
    assert g[0x71AB].imm == 0xD5CE and g[0x71BA].imm == 0xD5A6
    assert g[0x71BD].target == 0x71E6 and cost(shift) == 32
    r.add(
        0x71A6,
        "hidden",
        f"""
    if (left-dt<={cost(setup)}) goto finish;
    U sprite = lo(io[0xda]<<4) | (io[0xda]>>4);
    s.hl = 0xd5ce; s.a = sprite; put(s,0,sprite); s.f = zflag(sprite);
    dt += {cost(setup)}; ic += {len(setup)};
    s.pc = 0x71ae;
    #pragma unroll 1
    while (s.hl<0xd800 && left-dt>{cost(miss, (0x71B5,))}) {{
        U item = w[s.hl-0xc000];
        if (item == 255) {{
            if (left-dt<={cost(sentinel, (0x71B1,))}) break;
            ++s.hl; io[0xe5] = s.a = 0; s.f = Z;
            dt += {cost(sentinel, (0x71B1,))}; ic += {len(sentinel)};
            s.pc = red_pop(s,w);
            goto finish;
        }}
        U flag = w[s.hl-0xc000+1];
        if (item==sprite) {{
            U bit = flag&7, cycles = {match} + {cost(shift)}*bit;
            if (left-dt<=cycles) break;
            red_push(s,w,0x71c0); red_push(s,w,0xd5a6);
            red_push(s,w,s.bcde>>16); red_push(s,w,0x200|flag);
            s.sp += 8;
            s.hl = 0xd5a6;
            s.a = w[0x15a6+(flag>>3)] & (1u<<bit);
            set_pair(s,0,0x200|s.a);
            io[0xe5] = s.a; s.f = s.a ? H : Z;
            dt += cycles; ic += {len(hit)} + {len(shift)}*bit - (s.a!=0);
            s.pc = red_pop(s,w);
            goto finish;
        }}
        s.hl += 2; s.a = flag;
        dt += {cost(miss, (0x71B5,))}; ic += {len(miss)};
        s.f = N | (item<sprite ? C : 0) | ((item&15)<(sprite&15) ? H : 0);
    }}
    goto finish;""",
        "s.rom1==0xc000 && s.sp>=0xd808 && s.sp<=0xdffe",
    )


def audio(r):
    # The three audio engines relocate absolute jumps. Verify all other
    # bytes, all relative branches and the full call/return displacement.
    bases = ((2, 0x5103), (8, 0x5879), (31, 0x5177))
    sample = 0x5177
    graphs = []
    for bank, base in bases:
        d = base - sample
        spans = tuple(
            (a + d, b + d)
            for a, b in (
                (0x5177, 0x518E),
                (0x51A2, 0x51D0),
                (0x51D3, 0x51ED),
                (0x51F0, 0x5203),
            )
        )
        g = r.graph(
            f"audio_{bank}",
            (base, base + 0x2E),
            spans,
            bank,
            cuts=(base + 2, base + 0x35),
        )
        graphs.append(g)
        assert g[base + 0x2B].target == base + 0x35
        guard = f"s.rom1=={bank << 14} && s.sp>=0xd808 && s.sp<=0xdffe"
        r.entries[base] = (guard, "audio")
        r.entries[base + 0x2E] = (guard + " && get(s,1)<8", "audio_return")
    g = graphs[-1]
    for (_, base), graph in zip(bases, graphs, strict=True):
        for i in g.nodes.values():
            other = graph[base + i.pc - sample]
            if i.op in (0xCA, 0xCD):
                assert i.op == other.op and i.imm - sample == other.imm - base
            else:
                assert i.raw == other.raw

    def charge(start, end, *taken):
        path = g.path(start, end, taken)
        return f"dt += {cost(path, taken)}; ic += {len(path)};"

    # On uncommon channel commands exit at the actual callee, with the
    # pushed return address and CP/AND flags. On inlined returns INC C
    # and CP 7 kill all flags. B=0 throughout every admitted effect arm.
    r.parts.append(f"""
audio:
    if (left<=8) goto finish;
    put(s,1,0);
    {charge(0x5177, 0x5179)}
    s.pc += 2;
    goto channel;
audio_return:
    if (left<=44) goto finish;
    s.pc -= 0x2c;
    goto channel_tail;
channel: {{
    if (left-dt<=640) goto finish;
    U c = lo(s.bcde), id = w[0x26+c];
    if (id && c<4 && w[2]) goto finish;
    set_pair(s,0,c);
    s.hl = 0xc026+c;
    if (!id) {{
        {charge(0x5179, 0x51A5, 0x5181)}
        goto channel_tail;
    }}
    if (c<4) {{
        {charge(0x5179, 0x51A5, 0x518C)}
        s.a = 0; s.f = Z|H;
    }} else {{
        {charge(0x5179, 0x51A5, 0x5186)}
        s.a = c; s.f = zflag(c-4)|N;
    }}
    red_push(s,w,s.pc+0x2c);
    U length = w[0xb6+c];
    bool muted = c<4 && w[0x2a+c];
    U flags = w[0x2e + c], delay = w[0x4e + c];
    if (length==1 || (!muted && ((flags&0x54) ||
        (w[0x36+c]&1) || (!delay && w[0x56+c])))) {{
        s.pc += 0x33;
        goto finish;
    }}
    w[0xb6+c] = length-1;
    s.sp += 2;
    if (muted) {{
        {charge(0x51AC, 0x51C8)}
        s.hl = 0xc02a+c;
    }} else {{
        if (c<4) {{
            {charge(0x51AC, 0x51C8, 0x51C5)}
        }} else {{
            {charge(0x51AC, 0x51C8, 0x51BD)}
        }}
        if (delay) {{
            {charge(0x51C8, 0x51FA, 0x51CE, 0x51EB)}
            --w[0x4e + c];
            s.hl = 0xc04e + c;
        }} else {{
            {charge(0x51C8, 0x5203, 0x51CE, 0x51EB, 0x51F6)}
            s.hl = 0xc056+c;
        }}
    }}
}}
channel_tail:
    s.a = lo(s.bcde); ++s.bcde;
    alu(s,7,7);
    if (s.a != 7) {{
        {charge(0x51A5, 0x5179, 0x51A9)}
        goto channel;
    }}
    {charge(0x51A5, 0x51AC)}
    s.pc = red_pop(s,w);
    goto finish;
""")


def overworld(r):
    from .emit import Emitter

    guard = "s.rom1==0x4000 && s.sp>=0xd810 && s.sp<=0xdffe"
    # These paths initialize H before any indirect access. L-only
    # arithmetic stays on c1/c2/d4, GetTileSpriteStandsOn produces
    # c3b4..c62b. No possible alias with d810 or higher.
    for a, b in (
        (0x4C54, 0x4C70),
        (0x4ED1, 0x4EEE),
        (0x4EEE, 0x4F17),
        (0x50E1, 0x5118),
        (0x5207, 0x522F),
    ):
        spans = ((a, b),)
        if a == 0x50E1:
            spans += ((0x512E, 0x513A), (0x5156, 0x5157))
        g = r.graph(f"npc_{a:x}", (a,), spans, 1)
        e = Emitter(g)
        e.loads = {
            i.pc: "w[s.hl-0xc000]" for i in g.nodes.values() if i.memory == "r:hl"
        }
        e.stores = {0x5135: "w[s.hl-0xc000] = $;"}
        r.add(a, f"npc_{a:x}", e.dag(a), guard)
    # Resume the scan at 4ca5 between collisions. Never skip the
    # interactive branch: stop at the first pair requiring resolution.
    g = r.graph(
        "collision", (0x4CA5,), ((0x4CA5, 0x4CBD), (0x4D69, 0x4D72)), 1, (0x4CA5,)
    )
    e = Emitter(g)
    e.loads = {0x4CB1: "w[(s.bcde>>16)-0xc000]", 0x4CB8: "w[(s.bcde>>16)-0xc000]"}
    b, t = e.block, e.test
    r.add(
        0x4CA5,
        "collision",
        f"""
    while (left-dt>180) {{
        {b(0x4CA5, 0x4CB0)}
        if (!{t(0x4CAD)}) {{
            {b(0x4CB0, 0x4CB6)}
            if (!{t(0x4CB3)}) {{
                {b(0x4CB6, 0x4CBD)}
                if (!{t(0x4CBA)}) {{ s.pc=0x4cbd; goto finish; }}
            }}
        }}
        {b(0x4D69, 0x4D71)}
        if (!{t(0x4D6E)}) {{
            {b(0x4D71, 0x4D72)}
            s.pc=red_pop(s,w);
            goto finish;
        }}
    }}
    goto finish;""",
        guard + " && (s.hl>>8)==0xc1",
    )

    g = r.graph("update", (0x4C34, 0x4C49), ((0x4C34, 0x4C54),), 1, (0x4C39,))
    e = Emitter(g)
    e.loads = {0x4C3F: "w[s.hl-0xc000]"}
    b, t = e.block, e.test
    r.add(
        0x4C34,
        "update",
        f"""
    if (left<=20) goto finish;
    {b(0x4C34, 0x4C39)}
    s.pc=0x4c39;
    goto update_slot;""",
        guard,
    )
    r.add(
        0x4C49,
        "update_resume",
        f"""
    if (left<=80 || s.sp>0xdff8 || w[s.sp-0xc000+5]!=0xc2) goto finish;
    {b(0x4C49, 0x4C4C)}
    goto update_tail;""",
        guard,
    )
    r.parts.append(f"""
update_slot:
    if (left-dt<=160) goto finish;
    {b(0x4C39, 0x4C43)}
    if (!{t(0x4C41)}) {{
        {b(0x4C43, 0x4C49)}
        s.pc={g[0x4C46].target};
        goto finish;
    }}
update_tail:
    {b(0x4C4C, 0x4C53)}
    if ({t(0x4C51)}) {{
        s.pc=0x4c39;
        goto update_slot;
    }}
    {b(0x4C53, 0x4C54)}
    s.pc=red_pop(s,w);
    goto finish;""")


def input_rng(r):
    from .emit import Emitter

    guard = "s.sp>=0xd810 && s.sp<=0xdffe"
    read = r.graph("read_joypad", (0x15F,), ((0x15F, 0x19A),))
    path = read.path(0x15F, 0x19A)
    assert [i.imm for i in path if i.op == 0x3E] == [32, 16, 48]
    assert all(i.imm == 0 for i in path if i.op in (0xE0, 0xF0) and i.pc != 0x193)
    r.add(
        0x15F,
        "read_joypad",
        f"""
    if (left<={cost(path)}) goto finish;
    U directions = (joyp(s.action,32)^0xcf)<<4;
    U pressed = directions | (joyp(s.action,16)^0xcf);
    io[0xf8] = pressed;
    s.a = s.select = 48; io[0] = joyp(s.action,48);
    set_pair(s,0,directions<<8); s.f = zflag(pressed);
    s.pc = red_pop(s,w);
    dt = {cost(path)}; ic = {len(path)};
    goto finish;""",
        guard,
    )

    edge = r.graph("joypad", (0x19A,), ((0x19A, 0x1AE), (0x4000, 0x4027)), 3)
    path = list(edge.nodes.values())
    assert edge[0x19D].imm == 3 and edge[0x1A4].target == 0x4000
    ticks = cost(path, (0x4026,))
    r.add(
        0x19A,
        "joypad",
        f"""
    U joy = io[0xf8], prev = io[0xb1], mirror = io[0xb8];
    if (left<={ticks} || joy==15 || (w[0x1730]&32) || w[0xd6b]) goto finish;
    red_push(s,w,(mirror<<8)|s.f);
    red_push(s,w,{edge[0x1A4].end});
    s.sp += 4;
    U change = joy^prev;
    io[0xb2] = change&prev; io[0xb3] = change&joy;
    io[0xb4] = io[0xb1] = joy;
    s.bcde = (change<<24) | (prev<<16) | (joy<<8) | lo(s.bcde);
    s.f &= 240; s.a = mirror;
    red_bank(s,bus,mirror);
    s.pc = red_pop(s,w);
    dt = {ticks}; ic = {len(path)};
    goto finish;""",
        guard,
    )

    enter = r.graph("bankswitch", (0x35D6,), ((0x35D6, 0x35E4),))
    leave = r.graph("bank_return", (0x35E4,), ((0x35E4, 0x35EC),))
    r.add(0x35D6, "bankswitch", Emitter(enter).dag(0x35D6), guard)
    r.add(0x35E4, "bank_return", Emitter(leave).dag(0x35E4), guard + " && s.sp<=0xdffc")
    rng = r.graph("random", (0x3E5C,), ((0x3E5C, 0x3E6D),))
    bank = rng[0x3E5F].imm
    target = rng[0x3E61].imm
    body = r.graph("random_body", (target,), ((target, 0x7AA0),), bank)
    assert bank == 4 and target == 0x7A8F and rng[0x3E64].target == 0x35D6
    assert body[target].raw == body[0x7A97].raw == bytes.fromhex("f004")
    prefix = rng.path(0x3E5C, 0x3E67) + enter.path(0x35D6, 0x35E4)
    path = (
        prefix
        + body.path(target, 0x7AA0)
        + leave.path(0x35E4, 0x35EC)
        + rng.path(0x3E67, 0x3E6D)
    )
    second = cost(prefix) + cost(body.path(target, 0x7A97))
    r.add(
        0x3E5C,
        "random_bytes",
        f"""
    if (left<={cost(path)}) goto finish;
    U bank = io[0xb8];
    red_push(s,w,s.hl); red_push(s,w,s.bcde>>16); red_push(s,w,word(s.bcde));
    red_push(s,w,{rng[0x3E64].end});
    red_push(s,w,(bank<<8)|s.f);
    red_push(s,w,{enter[0x35DF].imm});
    s.sp += 12;
    s.a = io[0xd3]; alu(s,1,word(s.div+{cost(prefix)})>>8);
    io[0xd3] = s.a;
    s.a = io[0xd4]; alu(s,3,word(s.div+{second})>>8);
    io[0xd4] = s.a; s.a = io[0xd3];
    red_bank(s,bus,bank);
    s.pc = red_pop(s,w);
    dt = {cost(path)}; ic = {len(path)};
    goto finish;""",
        guard,
    )
