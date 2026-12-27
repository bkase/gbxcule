"""Additional hot paths. All tables and relocated calls come from ROM."""

from .emit import Emitter
from .isa import cost, fetch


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
    guard = "s.sp>=STACK_BASE+16 && s.sp<=0xdffe"
    r.add(
        0x3E6D,
        "predef",
        f"""
    if (s.a>=128 || left-dt<={ticks}) goto finish;
    U index = s.a, offset = 3*index, mirror = io[0xb8];
    w[0xc4e] = index; w[0xf12] = mirror;
    red_push(s,bus.stack,(mirror<<8)|s.f);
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
    red_push(s,bus.stack,{pre[0x3E88].imm});
    s.pc = s.hl; s.a = target;
    ic += {len(path)} + (offset>255); dt += {ticks};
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
        U item = *bus.work(s.hl);
        if (item == 255) {{
            if (left-dt<={cost(sentinel, (0x71B1,))}) break;
            ++s.hl; io[0xe5] = s.a = 0; s.f = Z;
            dt += {cost(sentinel, (0x71B1,))}; ic += {len(sentinel)};
            s.pc = red_pop(s,bus.stack);
            if (s.pc==0x3e8d && s.sp<=0xdffc) goto predef_return;
            goto finish;
        }}
        U flag = *bus.work(s.hl+1);
        if (item==sprite) {{
            U bit = flag&7, cycles = {match} + {cost(shift)}*bit;
            if (left-dt<=cycles) break;
            red_push(s,bus.stack,0x71c0); red_push(s,bus.stack,0xd5a6);
            red_push(s,bus.stack,s.bcde>>16); red_push(s,bus.stack,0x200|flag);
            s.sp += 8;
            s.hl = 0xd5a6;
            s.a = w[0x15a6+(flag>>3)] & (1u<<bit);
            set_pair(s,0,0x200|s.a);
            io[0xe5] = s.a; s.f = s.a ? H : Z;
            dt += cycles; ic += {len(hit)} + {len(shift)}*bit - (s.a!=0);
            s.pc = red_pop(s,bus.stack);
            if (s.pc==0x3e8d && s.sp<=0xdffc) goto predef_return;
            goto finish;
        }}
        s.hl += 2; s.a = flag;
        dt += {cost(miss, (0x71B5,))}; ic += {len(miss)};
        s.f = N | (item<sprite ? C : 0) | ((item&15)<(sprite&15) ? H : 0);
    }}
    goto finish;""",
        "s.rom1==0xc000 && s.sp>=STACK_BASE+8 && s.sp<=0xdffe",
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
                (0x51F0, 0x5256),
            )
        )
        g = r.graph(
            f"audio_{bank}",
            (base, base + 0x2E),
            spans,
            bank,
            cuts=(base + 2, base + 0x35),
        )
        helper = g[0x523F + d].target
        reg = r.graph(f"register_{bank}", (helper,), ((helper, helper + 15),), bank)
        table = reg[helper + 1].imm
        assert (table & 255) <= 248
        assert fetch(r.rom, (table, bank), 8) == bytes(
            16 + 5 * (j & 3) for j in range(8)
        )
        assert [i.op for i in reg.path(helper, helper + 15, (helper + 5,))] == [
            0x79,
            0x21,
            0x85,
            0x30,
            0x6F,
            0x7E,
            0x80,
            0x6F,
            0x26,
            0xC9,
        ]
        graphs.append(g)
        assert g[base + 0x2B].target == base + 0x35
        guard = f"s.rom1=={bank << 14} && s.sp>=STACK_BASE+8 && s.sp<=0xdffe"
        r.entries[base] = (guard, "audio")
        r.entries[base + 0x2E] = (guard + " && get(s,1)<8", "audio_return")
    g = graphs[-1]
    for (_, base), graph in zip(bases, graphs, strict=True):
        for i in g.nodes.values():
            other = graph[base + i.pc - sample]
            if i.pc == 0x523F:
                assert other.op == 0xCD
            elif i.op in (0xCA, 0xCD):
                assert i.op == other.op and i.imm - sample == other.imm - base
            else:
                assert i.raw == other.raw

    charge = Emitter(g).charge
    reg = r.graphs["register_31"]
    helper = g[0x523F].target
    lookup = reg.path(helper, helper + 15, (helper + 5,))
    # On uncommon channel commands exit at the actual callee, with the
    # pushed return address and CP/AND flags. On inlined returns INC C
    # and CP 7 kill all flags. B=0 throughout every admitted effect arm.
    r.parts.append(f"""
audio:
    if (left-dt<=8) goto finish;
    put(s,1,0);
    {charge(0x5177, 0x5179)}
    s.pc += 2;
    goto channel;
audio_return:
    if (left-dt<=44) goto finish;
    s.pc -= 0x2c;
    goto channel_tail;
channel: {{
    if (left-dt<=1100) goto finish;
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
    red_push(s,bus.stack,s.pc+0x2c);
    U length = w[0xb6+c];
    bool muted = c<4 && w[0x2a+c];
    U flags = w[0x2e + c], delay = w[0x4e + c];
    if (length==1) {{
        {charge(0x51AC, 0x5256, 0x51B5)}
        w[0x4e + c] = w[0x6e + c];
        w[0x2e + c] = flags & ~0x30;
        s.hl = 0xc02e + c;
        s.a = w[0x6e + c]; s.f = Z;
        s.pc += 0xdd;
        goto play_next;
    }}
    bool execute = w[0x36+c]&1;
    bool skip = !execute && (flags&4);
    if (!muted && ((flags&0x40) || (!skip && (flags&16)))) {{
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
        if (execute) {{
            {charge(0x51C8, 0x51E5, 0x51CE, 0x51DB)}
        }} else if (skip) {{
            {charge(0x51C8, 0x51FA, 0x51CE, 0x51E3)}
            s.hl = 0xc02e + c;
            goto channel_tail;
        }} else {{
            {charge(0x51C8, 0x51E5, 0x51CE)}
        }}
        if (delay) {{
            {charge(0x51E5, 0x51FA, 0x51EB)}
            --w[0x4e + c];
            s.hl = 0xc04e + c;
        }} else if (!w[0x56+c]) {{
            {charge(0x51E5, 0x5203, 0x51EB, 0x51F6)}
            s.hl = 0xc056+c;
        }} else {{
            {charge(0x51E5, 0x520E, 0x51EB, 0x51F6, 0x5200)}
            U extent = w[0x56+c], rate = w[0x5e + c];
            if (rate&15) {{
                {charge(0x520E, 0x5210)}
                --w[0x5e + c];
                put(s,2,extent);
                s.hl = 0xc05e + c;
            }} else {{
                // SWAP then OR copies the high nibble into the low one.
                dt += {g[0x520C].taken - g[0x520C].cycles};
                w[0x5e + c] = rate | (rate>>4);
                U freq = w[0x66+c], value;
                w[0x2e + c] = flags^8;
                if (flags&8) {{
                    {charge(0x5210, 0x523C)}
                    value = freq-(extent&15);
                    if (value<256) {{ dt -= 4; --ic; }}
                    else value=0;
                }} else {{
                    {charge(0x5210, 0x523C, 0x5220)}
                    value = freq+(extent>>4);
                    if (value<256) {{ dt -= 4; --ic; }}
                    else value=255;
                }}
                {charge(0x523C, 0x5244)}
                dt += {cost(lookup, (helper + 5,))}; ic += {len(lookup)};
                s.sp -= 2; red_push(s,bus.stack,s.pc+0xc9);
                s.sp += 4;
                s.hl = 0xff13+5*(c&3);
                set_pair(s,1,(value<<8)|freq);
                set_pair(s,0,0x300|c);
                io[lo(s.hl)] = value;
            }}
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
    s.pc = red_pop(s,bus.stack);
    if (s.sp>=STACK_BASE+16 && s.sp<=0xdff6) {{
        if (s.pc==0x2094) goto after_audio;
        if (s.pc==0x2083) goto after_audio1;
        if (s.pc==0x208f) goto after_audio2;
    }}
    goto finish;
""")


def overworld(r):
    guard = "s.rom1==0x4000 && s.sp>=STACK_BASE+16 && s.sp<=0xdffe"
    # The return thunk pops AF and maps the *saved* bank. Always
    # recheck ROMX before resuming an NPC, even after a known Predef.
    leave = r.graph("predef_return", (0x3E8D,), ((0x3E8D, 0x3E94),))
    r.add(
        0x3E8D,
        "predef_return",
        Emitter(leave).dag(
            0x3E8D,
            on_ret="""
        if (s.pc==0x50e1 && s.rom1==0x4000 && s.sp<=0xdffe) goto npc_50e1;
        goto finish;""",
        ),
        "s.sp>=STACK_BASE+8 && s.sp<=0xdffc",
    )
    r.parts.append("""
npc_predef:
    if (s.sp>=STACK_BASE+16) goto predef;
    goto finish;
npc_return:
    if (s.pc==0x4eee && s.sp<=0xdffe) goto npc_4eee;
    if (s.pc==0x4c49) goto update_resume;
    goto finish;""")
    # Fold the straight-line leaf calls into the visibility diamond.
    # H is initialized before any dereference. 5207 returns a tile
    # address in C3B4..C62B, with room for both adjacent rows.
    leaves = {}
    for a, end in ((0x5207, 0x522F), (0x5157, 0x516E)):
        name = f"npc_{a:x}"
        g = r.graph(name, (a,), ((a, end),), 1)
        e = Emitter(g)
        e.bind_wram()
        leaves[a] = (e.block(a, end) + " s.sp+=2;", cost(g.path(a, end)))
        r.add(a, name, e.dag(a, on_ret="goto npc_return;"), guard)

    exits = {a: f"npc_{a:x}" for a in (0x4ED1, 0x50DC, 0x5057, 0x5073, 0x5157)}
    exits[0x3E6D] = "npc_predef"
    exits[0x4E31] = "player_4e31"
    for a, end in (
        (0x4C54, 0x4C70),
        (0x4ED1, 0x4EEE),
        (0x4EEE, 0x4F17),
        (0x50DC, 0x50E1),
        (0x50E1, 0x5157),
        (0x5057, 0x5073),
        (0x5073, 0x507F),
    ):
        name = f"npc_{a:x}"
        g = r.graph(name, (a,), ((a, end),), 1)
        e = Emitter(g)
        e.bind_wram()
        r.add(
            a,
            name,
            e.dag(a, calls=leaves, exits=exits, on_ret="goto npc_return;"),
            guard,
        )
    # A call to SetSpriteCollisionValues has no memory references
    # except the call/return stack. Inline it, retaining the return bytes.
    helper = r.graph("collision_values", (0x4D72,), ((0x4D72, 0x4D85),), 1)
    h = Emitter(helper)
    summary = f"""
        {h.block(0x4D72, 0x4D79)}
        if (!{h.test(0x4D77)}) {{
            {h.block(0x4D79, 0x4D7F)}
            if (!{h.test(0x4D7D)}) {{
                {h.block(0x4D7F, 0x4D83)}
            }}
            {h.block(0x4D83, 0x4D84)}
        }}
        {h.block(0x4D84, 0x4D85)}
        s.sp += 2;
    """
    for a, end, label, resume in (
        (0x4C70, 0x4CA5, "collision_start", 0x4CA5),
        (0x4CBD, 0x4D41, "active_pair", 0x4D69),
    ):
        g = r.graph(label, (a,), ((a, end),), 1)
        e = Emitter(g)
        e.bind_wram(de_reads=True)
        # The setup advances HL by at most three bytes, then modifies
        # L only. Link to the scan only if the high byte stayed c1.
        valid = guard + (
            " && (s.bcde>>24)==0xc1 && (s.hl>>8)==0xc1"
            if a == 0x4CBD
            else " && (io[0xda]&15)==0"
        )
        calls = {0x4D72: (summary, sum(i.taken for i in helper.nodes.values()))}
        r.add(
            a,
            label,
            e.dag(
                a,
                calls=calls,
                exits={resume: "collision" if a == 0x4C70 else "pair_tail"},
            ),
            valid,
        )
    g = r.graph(
        "collision", (0x4CA5,), ((0x4CA5, 0x4CBD), (0x4D69, 0x4D72)), 1, (0x4CA5,)
    )
    e = Emitter(g)
    e.loads = {0x4CB1: "*bus.work(s.bcde>>16)", 0x4CB8: "*bus.work(s.bcde>>16)"}
    b, t = e.block, e.test
    r.add(
        0x4CA5,
        "collision",
        f"""
    if (left-dt<=180) goto finish;
    {b(0x4CA5, 0x4CB0)}
    if (!{t(0x4CAD)}) {{
        {b(0x4CB0, 0x4CB6)}
        if (!{t(0x4CB3)}) {{
            {b(0x4CB6, 0x4CBD)}
            if (!{t(0x4CBA)}) {{ s.pc=0x4cbd; goto active_pair; }}
        }}
    }}
    s.pc=0x4d69;
pair_tail:
    if (left-dt<=56) goto finish;
    {b(0x4D69, 0x4D71)}
    if ({t(0x4D6E)}) {{
        s.pc=0x4ca5;
        goto collision;
    }}
    {b(0x4D71, 0x4D72)}
    s.pc=red_pop(s,bus.stack);
    if (s.pc==0x4e53 && s.sp<=0xdffe) goto player_4e53;
    goto finish;""",
        guard + " && (s.hl>>8)==0xc1",
    )

    g = r.graph("update", (0x4C34, 0x4C49), ((0x4C34, 0x4C54),), 1, (0x4C39,))
    e = Emitter(g)
    e.loads = {0x4C3F: "*bus.work(s.hl)"}
    b, t = e.block, e.test
    r.add(
        0x4C34,
        "update",
        f"""
    if (left-dt<=20) goto finish;
    {b(0x4C34, 0x4C39)}
    s.pc=0x4c39;
    goto update_slot;""",
        guard,
    )
    r.add(
        0x4C49,
        "update_resume",
        f"""
    if (left-dt<=80 || s.sp>0xdff8 || bus.stack[s.sp-STACK_BASE+5]!=0xc2) goto finish;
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
        if (s.sp>=STACK_BASE+16) goto npc_4c54;
        goto finish;
    }}
update_tail:
    {b(0x4C4C, 0x4C53)}
    if ({t(0x4C51)}) {{
        s.pc=0x4c39;
        goto update_slot;
    }}
    {b(0x4C53, 0x4C54)}
    s.pc=red_pop(s,bus.stack);
    if (s.pc==0x243b && s.sp>=STACK_BASE+18 && s.sp<=0xdffc) goto update_done;
    goto finish;""")


def input_rng(r):
    guard = "s.sp>=STACK_BASE+16 && s.sp<=0xdffe"
    read = r.graph("read_joypad", (0x15F,), ((0x15F, 0x19A),))
    path = read.path(0x15F, 0x19A)
    assert [i.imm for i in path if i.op == 0x3E] == [32, 16, 48]
    assert all(i.imm == 0 for i in path if i.op in (0xE0, 0xF0) and i.pc != 0x193)
    r.add(
        0x15F,
        "read_joypad",
        f"""
    if (left-dt<={cost(path)}) goto finish;
    U directions = (joyp(s.action,32)^0xcf)<<4;
    U pressed = directions | (joyp(s.action,16)^0xcf);
    io[0xf8] = pressed;
    s.a = s.select = 48; io[0] = joyp(s.action,48);
    set_pair(s,0,directions<<8); s.f = zflag(pressed);
    s.pc = red_pop(s,bus.stack);
    dt += {cost(path)}; ic += {len(path)};
    if (s.pc==0x20a2 && s.sp<=0xdff6) goto restore_irq;
    goto finish;""",
        guard,
    )

    # Enter the banked routine through the real CALLs. Inlining the
    # callee retains both return slots and handles input lock and masks.
    button = r.graph("button", (0x3831,), ((0x3831, 0x3865),))
    r.add(0x3831, "button", Emitter(button).dag(0x3831, exits={0x19A: "joypad"}), guard)
    r.add(
        0x3834,
        "button_tail",
        Emitter(button).dag(
            0x3834,
            on_ret="if (s.pc==0x3aec && s.sp>=STACK_BASE+20) goto menu_after;"
            " goto finish;",
        ),
        guard,
    )
    edge = r.graph("joypad", (0x19A,), ((0x19A, 0x1AE),))
    assert edge[0x19D].imm == 3 and edge[0x1A4].target == 0x4000
    r.add(0x19A, "joypad", Emitter(edge).dag(0x19A, exits={0x4000: "joy_state"}), guard)
    body = r.graph("joy_state", (0x4000,), ((0x4000, 0x403C),), 3)
    # The last poll before VBlank often has room for just the input
    # edge computation. Keep the two flag outcomes live at the split.
    valid = guard + " && s.rom1==3*16384"
    g = r.graph("joy_edges", (0x4000,), ((0x4000, 0x4017),), 3)
    r.add(
        0x4000, "joy_state", Emitter(g).dag(0x4000, exits={0x4017: "joy_mask"}), valid
    )
    r.add(
        0x4017,
        "joy_mask",
        Emitter(body).dag(
            0x4017,
            on_ret="""
        if (s.pc==0x1a7 && s.sp<=0xdffc) goto joy_return;
        goto finish;""",
        ),
        valid,
    )
    r.entries[0x1A7] = ("s.sp>=STACK_BASE+12 && s.sp<=0xdffc", "joy_return")
    r.parts.append(
        "joy_return: {"
        + Emitter(edge).dag(
            0x1A7,
            on_ret="""
        if (s.pc==0xf5a && s.sp>=STACK_BASE+22 && s.sp<=0xdffe) goto input_done;
        if (s.pc==0x3834 && s.sp<=0xdffe) goto button_tail;
        goto finish;""",
        )
        + "}"
    )

    enter = r.graph("bankswitch", (0x35D6,), ((0x35D6, 0x35E4),))
    leave = r.graph("bank_return", (0x35E4,), ((0x35E4, 0x35EC),))
    r.add(
        0x35D6,
        "bankswitch",
        Emitter(enter).dag(
            0x35D6,
            on_jump="if (s.pc==0x6988 && s.rom1==7*16384) goto safari; goto finish;",
        ),
        guard,
    )
    r.add(
        0x35E4,
        "bank_return",
        Emitter(leave).dag(
            0x35E4,
            on_ret="if (s.pc==0x422 && s.sp>=STACK_BASE+24 && s.sp<=0xe000)"
            " goto check_buttons; goto finish;",
        ),
        guard + " && s.sp<=0xdffc",
    )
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
    if (left-dt<={cost(path)}) goto finish;
    U bank = io[0xb8];
    red_push(s,bus.stack,s.hl); red_push(s,bus.stack,s.bcde>>16);
    red_push(s,bus.stack,word(s.bcde));
    red_push(s,bus.stack,{rng[0x3E64].end});
    red_push(s,bus.stack,(bank<<8)|s.f);
    red_push(s,bus.stack,{enter[0x35DF].imm});
    s.sp += 12;
    s.a = io[0xd3]; alu(s,1,word(s.div+dt+{cost(prefix)})>>8);
    io[0xd3] = s.a;
    s.a = io[0xd4]; alu(s,3,word(s.div+dt+{second})>>8);
    io[0xd4] = s.a; s.a = io[0xd3];
    red_bank(s,bus,bank);
    s.pc = red_pop(s,bus.stack);
    dt += {cost(path)}; ic += {len(path)};
    if (s.pc==0x2061 && s.sp<=0xdff6) goto frame_counters;
    goto finish;""",
        guard,
    )
