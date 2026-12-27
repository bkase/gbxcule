"""Shared note dispatch and returns for the three relocated audio engines."""

from .emit import Emitter
from .isa import fetch

# All PCs below use the Audio3 layout. The three engines agree on the
# command tests up through duration dispatch. Audio2 has extra guards
# before the call and after writing the register pair.
ENGINES = ((2, -0x74), (8, 0x70D), (31, 0))


def commands(r):
    # Bypass only the probes which cannot match ordinary notes. Restrict
    # this proof to 00..CF and E0..E7. Other commands keep the original byte cursor
    # and enter at the actual CALL. Each JP/JR must skip its own body.
    tests = (
        (0x525D, 0x5263),
        (0x52E8, 0x52ED),
        (0x531D, 0x5322),
        (0x5358, 0x535F),
        (0x5397, 0x539C),
        (0x53A9, 0x53AD),
        (0x53E1, 0x53E5),
        (0x5419, 0x541D),
        (0x542E, 0x5432),
        (0x546E, 0x5472),
        (0x547B, 0x547F),
        (0x549A, 0x549E),
        (0x54B8, 0x54BC),
        (0x54C4, 0x54C8),
        (0x54D3, 0x54D9),
    )
    for bank, d in ENGINES:
        g = r.graph(
            f"command_{bank}",
            (0x5256 + d,),
            tuple(
                (a + d, b + d)
                for a, b in (
                    (0x5256, 0x525D),
                    *tests,
                    (0x54D9, 0x54EF),
                    (0x5533, 0x5538),
                    (0x554F, 0x5554),
                )
            ),
            bank,
        )
        assert g[0x5256 + d].target == g[0x54E3 + d].target == 0x525A + d
        read = g[0x525A + d].target
        assert (read, bank) in r.graphs[f"next_byte_{bank}"].nodes
        for (start, end), target in zip(
            tests, [x[0] for x in tests[1:]] + [0x54E6], strict=True
        ):
            ops = g.path(
                start + d, target + d, (end + d - (3 if start <= 0x5358 else 2),)
            )
            probe, jump = ops[-2:]
            assert probe.op == 0xFE and probe.imm >= 0xD0
            if start not in (0x5358, 0x54D3):
                assert probe.imm >= 0xE8
            assert jump.op in (0xC2, 0x20) and jump.target == target + d
        if bank != 31:
            for i in g.nodes.values():
                if i.flow == "next" or i.flow == "jr":
                    assert i.raw == fetch(r.rom, (i.pc - d, 31), len(i.raw))
        guard = f"s.rom1=={bank << 14} && s.sp>=STACK_BASE+8 && s.sp<=0xdffe"
        assert 0x525A + d not in r.entries
        r.entries[0x525A + d] = (guard, "command")
    g = r.graphs["command_31"]
    charge = Emitter(g).charge
    arms = [end - (3 if a <= 0x5358 else 2) for a, end in tests]
    assert g[0x54E6].imm == 0x20 and g[0x54EB].imm == 3
    assert g[0x5534].imm == 4 and g[0x5550].imm == 3
    read = Emitter(r.graphs["next_byte_31"]).charge
    special = r.graph("audio2_checks", (0x5958,), ((0x5958, 0x5963),), 8)
    r.parts.append(f"""
play_next:
    if (s.sp<STACK_BASE+8 || left-dt<=64) goto finish;
    if (s.pc==0x5958) {{
        if (lo(s.bcde)==4) goto finish;
        {Emitter(special).block(0x5958, 0x595D)}
        s.pc=0x5963;
    }}
    {charge(0x5256, 0x5259)}
    red_push(s,bus.stack,s.pc+3);
    s.pc+=4;
command: {{
    U c=lo(s.bcde);
    if (c>7 || left-dt<=800) goto finish;
    U at=6+2*c, ptr=w[at]+256*w[at+1];
    if (ptr>=0x8000) goto finish;
    U code=__ldg(bus.rom(s,ptr));
    if (code>=0xd0 && code-0xe0>=8) goto finish;
    w[at]=lo(ptr+1); w[at+1]=(ptr+1)>>8;
    red_push(s,bus.stack,s.pc+3); s.sp+=2;
    {read(0x5899, 0x58AC)}
    set_pair(s,1,(code<<8)|lo(ptr+1));
    if (code>=0xe0) {{
        {charge(0x525A, 0x525A, *arms[:-1])}
        s.a=w[0xd6+c]=code&15;
        s.hl=0xc0d6+c; put(s,0,0); s.f=H|zflag(s.a);
        goto command;
    }}
    {charge(0x525A, 0x54E6, *arms)}
    s.hl=0xc001+at;
    if (c>=3) {{
        s.a=code&0xf0; alu(s,7,0xe0);
        s.pc+={0x54E6 - 0x525A};
        goto finish;
    }}
    if ((code&0xf0)==0x20) {{ {charge(0x54E6, 0x5533, 0x54ED)} }}
    else {{ {charge(0x54E6, 0x5533, 0x54E8)} }}
    {charge(0x5533, 0x557E, 0x5536, 0x5552)}
    s.a=c; s.f=N|H|C;
    s.pc+={0x557E - 0x525A};
    goto note;
}}
note_return:
    s.pc=red_pop(s,bus.stack);
    if (s.sp>0xdffe || s.pc!=(s.rom1==32768 ? 0x51e5 : s.rom1==131072 ? 0x5966 : 0x5259)
        || left-dt<=16) goto finish;
    {charge(0x5259, 0x525A)}
    s.pc=red_pop(s,bus.stack);
    if (s.sp<=0xdffe && lo(s.bcde)<8 &&
        s.pc==(s.rom1==32768 ? 0x5131 : s.rom1==131072 ? 0x58a7 : 0x51a5))
        goto audio_return;
    goto finish;""")


def note_exits(r):
    """Finish rests and the wave helper with real guest return addresses."""
    for bank, d in ENGINES:
        g = r.graphs[f"pitch_{bank}"]
        table = g[0x55FB + d].imm
        assert fetch(r.rom, (table, bank), 4) == bytes([238, 221, 187, 119])
        assert g[0x5608 + d].target == 0x58AC + (0x5FE4 - 0x5899 if bank == 8 else d)
        if bank == 8:
            r.graph("music_tail", (0x5E10,), ((0x5E10, 0x5E19),), 8)
            continue
        tail = r.graph(
            f"pitch_tail_{bank}",
            (0x5703 + d,),
            tuple(
                (a + d, b + d)
                for a, b in (
                    (0x5703, 0x5707),
                    (0x5729, 0x572E),
                    (0x573A, 0x573B),
                    (0x5759, 0x576D),
                )
            ),
            bank,
        )
        for i in tail.nodes.values():
            if i.flow == "call":
                assert i.target == {0x5703: 0x5729, 0x5729: 0x5759}[i.pc - d] + d
            else:
                assert i.raw == fetch(r.rom, (i.pc - d, 31), len(i.raw))

    charge = Emitter(r.graphs["pitch_31"]).charge
    music = r.graphs["music_tail"]
    tail = r.graphs["pitch_tail_31"]
    reg = Emitter(r.graphs["register_31"]).charge
    end = Emitter(tail).charge
    # A rest reaches this code only on unmuted channels 0..3, B=0.
    # Audio2 bypasses frequency modifiers for music. Audio1/3 skip
    # them for non-cry effects, leaving both nested CALL slots behind.
    r.parts.append(f"""
rest: {{
    U c=lo(s.bcde);
    if (get(s,0)) goto finish;
    s.sp+=2;
    if (c==2) {{
        {charge(0x55DC, 0x5613, 0x55F3)}
        s.hl=(s.rom1==32768 ? 0x5b1f : s.rom1==131072 ? 0x62de : 0x5b93)+2;
        s.a=io[0x25]&=0xbb; s.f=zflag(s.a)|H;
    }} else {{
        {charge(0x55DC, 0x5613, 0x55F7)}
        {reg(0x58AC, 0x58BB, 0x58B1)}
        red_push(s,bus.stack,s.pc+{0x560B - 0x55DC}); s.sp+=2;
        U base=18+5*c;
        io[base]=8; io[base+2]=128;
        s.hl=0xff02+base; put(s,0,2);
        s.a=128; s.f=c==3 ? H : 0;
    }}
    goto note_return;
}}
pitch_tail: {{
    U id=w[0x2a];
    if (s.rom1==131072) {{
        {Emitter(music).charge(0x5E10, 0x5E19, 0x5E13)}
        s.a=lo(s.bcde); s.f=N|H|C;
    }} else {{
        if (id>=20 && id<134) goto finish;
        {end(0x5703, 0x5707)}
        {end(0x5729, 0x573B, 0x572C)}
        if (id<20) {{ {end(0x5759, 0x576B)} }}
        else if (id==134) {{ {end(0x5759, 0x576B, 0x575E, 0x5764)} }}
        else {{ {end(0x5759, 0x576B, 0x575E)} }}
        s.a=id; s.f=zflag(id-134);
        red_push(s,bus.stack,s.pc+3);
        red_push(s,bus.stack,s.pc+{0x572C - 0x5703}); s.sp+=4;
    }}
    s.sp+=2;
    {charge(0x566B, 0x566C)}
    goto note_return;
}}""")


def play_sound(r):
    """Channel reset and the short list of channel data pointers."""
    for bank, d in ((2, 0), (8, 0x7BF), (31, 0x74)):
        pcs = (0x59A3, 0x5A8F, 0x5AB1)
        spans = ((0x59A3, 0x5A2B), (0x5A8F, 0x5AE2))
        r.graph(
            f"sound_{bank}",
            tuple(pc + d for pc in pcs),
            tuple((a + d, b + d) for a, b in spans),
            bank,
            cuts=(0x5AB1 + d,),
        )
        for a, b in spans:
            assert fetch(r.rom, (a + d, bank), b - a) == fetch(r.rom, (a, 2), b - a)
        for pc, label in zip(
            pcs, ("sound_reset", "sound_start", "sound_list"), strict=True
        ):
            assert pc + d not in r.entries
            r.entries[pc + d] = (
                f"s.rom1=={bank << 14} && s.sp>=STACK_BASE+6 && s.sp<=0xe000",
                label,
            )
    g = r.graphs["sound_2"]
    charge = Emitter(g).charge
    assert g[0x59AA].imm == 0xC016 and g[0x59B0].imm == 0xC006
    reset = g.path(0x59B7, 0x5A11)
    assert [i.op for i in reset] == [0x21, 0x19, 0x77] * 18
    assert sorted(i.imm for i in reset[::3]) == list(range(0xC026, 0xC0B6, 8))
    assert g[0x5A11].imm == 1 and [g[i].imm for i in (0x5A13, 0x5A18, 0x5A1D)] == [
        0xC0BE,
        0xC0B6,
        0xC0C6,
    ]
    reset_time = max(g.measure(0x59A3, 0x5A2B, *arm)[0] for arm in ((), (0x5A25,)))
    setup = g.measure(0x5A8F, 0x5AB1)[0]
    step, inc = g.measure(0x5AB1, 0x5AB1)
    assert [i.op for i in g.path(0x5AB1, 0x5AB1)] == [0xB9, 0x28, 0xC, 0x23, 0x23, 0x18]
    arms = (0x5AB2, 0x5AE0)
    bound = max(g.measure(0x5AB1, 0x5AB1, *arms, *arm)[0] for arm in ((), (0x5ACA,)))
    r.parts.append(f"""
sound_reset: {{
    U channel=s.bcde>>16;
    if (channel>=8 || left<={reset_time}) goto finish;
    red_push(s,bus.stack,channel); s.sp+=2;
    U pos=6+channel*2;
    w[pos]=w[pos+1]=w[pos+16]=w[pos+17]=0;
    #pragma unroll 1
    for (U j=0x26; j<0xb6; j+=8) w[j+channel]=0;
    w[0xbe + channel]=w[0xb6+channel]=w[0xc6+channel]=1;
    s.hl=0xc0c6+channel; s.a=channel; alu(s,7,4);
    if (channel==4) {{
        {charge(0x59A3, 0x5A2B)}
        s.a=io[0x10]=8;
    }} else {{ {charge(0x59A3, 0x5A2B, 0x5A25)} }}
    s.pc+={0x5A2B - 0x59A3};
    goto finish;
}}
sound_start: {{
    if (left<={setup}) goto finish;
    {charge(0x5A8F, 0x5AB1)}
    U de=0x4000+3*w[1], value=__ldg(bus.rom(s,de));
    s.a=value&15; s.hl=0xc006;
    s.bcde=((de+1)<<16)|(((value>>6)+1)<<8);
    s.f=zflag((value>>6)+1);
    s.pc+={0x5AB1 - 0x5A8F};
}}
sound_list:
    // One bounded pointer walk followed by one complete list element.
    // Untouched ROM bytes supply the next channel ID, including on exit.
    while (s.a<8 && lo(s.bcde)<=s.a) {{
        U n=s.a-lo(s.bcde), de=s.bcde>>16, dst=s.hl+2*n;
        if (left-dt<=n*{step}+{bound} || de>=0x7ffe || dst-0xc000>=0x17ff) break;
        U b=lo(get(s,0)-1);
        dt+=n*{step}; ic+=n*{inc};
        red_push(s,bus.stack,dst); red_push(s,bus.stack,(get(s,0)<<8)|s.a);
        red_push(s,bus.stack,(s.a<<8)|Z|N); s.sp+=6;
        w[0x26+s.a]=w[1];
        if (s.a>=3) {{
            {charge(0x5AB1, 0x5AB1, *arms)}
            w[0x2e + s.a]|=4;
        }} else {{ {charge(0x5AB1, 0x5AB1, *arms, 0x5ACA)} }}
        w[dst-0xc000]=__ldg(bus.rom(s,de));
        w[dst-0xc000+1]=__ldg(bus.rom(s,de+1));
        s.hl=dst+2; s.bcde=((de+3)<<16)|(b<<8)|(s.a+1);
        s.a=__ldg(bus.rom(s,de+2)); s.f=zflag(b)|H;
        if (!b) {{ dt-=4; s.pc+={0x5AE2 - 0x5AB1}; break; }}
    }}
    goto finish;""")
