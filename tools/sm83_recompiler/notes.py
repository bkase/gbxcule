"""Fold the relocated channel parser's duration math and operand fetch."""

from .emit import Emitter
from .isa import cost, fetch


def notes(r):
    for bank, base, mul in (
        (2, 0x550A, 0x5847),
        (8, 0x5C8B, 0x6006),
        (31, 0x557E, 0x58BB),
    ):
        delta = base - 0x557E
        guard = f"s.rom1=={bank << 14} && s.sp>=STACK_BASE+8 && s.sp<=0xdffe"
        g = r.graph(
            f"note_{bank}",
            (base,),
            ((base, base + 0x5E), (mul, mul + 17)),
            bank,
            cuts=(mul + 2,),
        )
        assert g[base + 15].target == g[base + 60].target == mul
        assert fetch(r.rom, (mul, bank), 17) == fetch(r.rom, (0x58BB, 31), 17)
        # Same note routine except CALL operands. Leave special effects
        # that call a different engine function on the interpreter.
        for i in g.nodes.values():
            if base <= i.pc < base + 0x5E and i.flow != "call":
                assert i.raw == fetch(r.rom, (i.pc - delta, 31), len(i.raw))
        r.entries[base] = (guard, "note")
        read = mul - 34
        assert fetch(r.rom, (read, bank), 19) == fetch(r.rom, (0x5899, 31), 19)
        r.graph(f"next_byte_{bank}", (read,), ((read, read + 19),), bank)
        r.entries[read] = (guard, "next_byte")
    byte = r.graphs["next_byte_31"]
    g = r.graphs["note_31"]
    e = Emitter(byte)
    e.loads = {
        0x58A2: "w[s.hl-0xc000]",
        0x58A4: "w[s.hl-0xc000]",
        0x58A6: "__ldg(bus.rom(s,s.bcde>>16))",
    }
    e.stores = {i: "w[s.hl-0xc000]=$;" for i in (0x58A8, 0x58AA)}
    r.parts.append(f"""
next_byte: {{
    // C is doubled as a byte, so the pointer pair stays in WRAM.
    U pos=lo(s.bcde*2)+6;
    if (left<={cost(byte.path(0x5899, 0x58AC))} || w[pos+1]>=128) goto finish;
    {e.block(0x5899, 0x58AC)}
    s.pc=red_pop(s,bus.stack);
    goto finish;
}}""")

    # From A,DE,L compute L+A*DE mod 65536. One loop per significant
    # bit (including one for A=0), plus one ADD per set bit. Validate
    # the timing formula against every branch sequence in the decoder.
    def measure(value):
        ticks, insns = 0, 0
        pc, bit = 0x58BB, 0
        while True:
            i = g[pc]
            insns += 1
            if pc == 0x58BD:
                bit = value & 1
                value >>= 1
            jump = i.flow == "jr" and (
                not i.conditional or (not bit if pc == 0x58BF else not value)
            )
            ticks += i.taken if jump else i.cycles
            if i.flow == "ret":
                return ticks, insns
            pc = i.target if jump else i.end

    t, n = measure(0)
    add_t, add_n = measure(1)
    more_t, more_n = measure(2)
    for a in range(256):
        bits = max(1, a.bit_length()) - 1
        assert measure(a) == (
            t + bits * (more_t - add_t) + a.bit_count() * (add_t - t),
            n + bits * (more_n - add_n) + a.bit_count() * (add_n - n),
        )

    # Retain the measured instruction order around the two multiplies.
    def charge(a, b, *taken):
        ticks, count = g.measure(a, b, *taken)
        return f"ic+={count}; dt+={ticks};"

    def multiply(x):
        return f"""{{
        U extra=31-__clz({x}|1u), adds=__popc({x});
        dt+={t}+extra*{more_t - add_t}+adds*{add_t - t};
        ic+={n}+extra*{more_n - add_n}+adds*{add_n - n};
    }}"""

    r.parts.append(f"""
note: {{
    U c=lo(s.bcde);
    if ((c>=4 && c!=7) || left-dt<=2000) goto finish;
    U note=get(s,2), speed=w[0xc6+c];
    U units=lo(((note&15)+1)*speed);
    U tempo=c==7 ? 256 : (w[0xe8]<<8)|w[0xe9];
    U result=word(w[0xce + c]+tempo*units);
    red_push(s,bus.stack,(note<<8)|s.f);
    red_push(s,bus.stack,s.pc+0x3f); s.sp+=2;
    {multiply("speed")}
    {multiply("units")}
    if (c==7) {{ {charge(0x557E, 0x55B2, 0x5593, 0x55A5)} }}
    else {{ {charge(0x557E, 0x55B2)} }}
    w[0xce + c]=lo(result);
    w[0xb6+c]=s.a=result>>8;
    s.bcde=(result<<16)|c;
    if (w[0x36+c]&1) {{
        {charge(0x55B2, 0x55DC, 0x55D0)}
        s.hl=0xc036+c; s.f=H;
    }} else if (!(w[0x2e + c]&4)) {{
        {charge(0x55B2, 0x55DC, 0x55D8)}
        s.hl=0xc02e + c; s.f=H|Z;
    }} else {{
        {charge(0x55B2, 0x55DC)}
        s.hl=red_pop(s,bus.stack); s.f=H;
        s.pc=red_pop(s,bus.stack);
        goto finish;
    }}
    s.pc+=0x5e;
    goto pitch;
}}""")


def pitch(r):
    # Verify the three register tables and all relative branches. The
    # engines diverge at 5703 (Audio2 tests the channel before IsCry).
    graphs = []
    for bank, base in ((2, 0x5568), (8, 0x5CE9), (31, 0x55DC)):
        d = base - 0x55DC
        g = r.graph(f"pitch_{bank}", (base,), ((base, 0x5703 + d),), bank)
        freq = g[0x561C + d].target
        tone = r.graph(f"tone_{bank}", (freq,), ((freq, freq + 30),), bank)
        table = tone[freq + 6].imm
        assert table + 32 <= 0x8000 and table >= 0x4000
        assert table == {2: 0x5B2F, 8: 0x62EE, 31: 0x5BA3}[bank]
        assert fetch(r.rom, (g[0x566E + d].imm, bank), 4) == bytes([17, 34, 68, 136])
        assert fetch(r.rom, (g[0x5692 + d].imm, bank), 4) == bytes([238, 221, 187, 119])
        graphs.append((d, g, tone, freq))
        r.entries[base] = (
            f"s.rom1=={bank << 14} && s.sp>=STACK_BASE+8 && s.sp<=0xdffc",
            "pitch",
        )
    g, tone = r.graphs["pitch_31"], r.graphs["tone_31"]
    for d, graph, helper, freq in graphs:
        for i in g.nodes.values():
            j = graph[i.pc + d]
            if i.op == 0xCD or i.pc in (0x55FB, 0x566E, 0x568A, 0x5692):
                assert j.op == i.op
            else:
                assert j.raw == i.raw
        for i in tone.nodes.values():
            if i.pc != 0x58D2:
                assert helper[i.pc + freq - 0x58CC].raw == i.raw

    charge = Emitter(g).charge
    loop = tone.measure(0x58DA, 0x58DA)
    head = tone.measure(0x58CC, 0x58EA, 0x58DC)
    wave = g.measure(0x56E8, 0x56E8, 0x56EE)
    reg = r.graphs["register_31"].measure(0x58AC, 0x58BB, 0x58B1)
    assert g[0x56D8].imm == 0x4361 and g[0x56E2].imm == 15
    r.parts.append(f"""
pitch: {{
    U c=lo(s.bcde);
    if (left-dt<=3500 || c>=4 || w[0x2a+c] || (w[0x2e + c]&16)) goto finish;
    U note=bus.stack[s.sp-STACK_BASE+1]>>4, octave=w[0xd6+c];
    if (note==12) goto rest;
    if (octave>7) goto finish;
    const B *wave=nullptr;
    if (c==2) {{
        const B *table=bus.rom(s,0x4361+lo(2*w[0xe6]));
        U src=__ldg(table)+256*__ldg(table+1);
        if (src>=0x8000 || (src&16383)>16368) goto finish;
        wave=bus.rom(s,src);
    }}
    U table=s.rom1==32768 ? 0x5b2f : s.rom1==131072 ? 0x62ee : 0x5ba3;
    const B *tones=bus.rom(s,table+2*note);
    U raw=__ldg(tones)+256*__ldg(tones+1);
    U freq=word(((int(raw^32768)-32768)>>(7-octave))+2048);
    {charge(0x55DC, 0x565D, 0x55E1, 0x5627)}
    dt+={head[0]}+{loop[0]}*(7-octave)+3*{reg[0]};
    ic+={head[1]}+{loop[1]}*(7-octave)+3*{reg[1]};
    U base=16+5*c;
    io[base+2]=w[0xde + c];
    if (c==2) {{
        {charge(0x569D, 0x56BF, 0x56A7)}
        io[base+1]=w[0xb6+c];
    }} else {{
        {charge(0x569D, 0x56BF)}
        io[base+1]=(w[0xb6+c]&63)|w[0x3e + c];
    }}
    {charge(0x566C, 0x569D)}
    U mask=17u<<c;
    io[0x25]=(io[0x25]&~mask)|(w[4]&mask);
    U low=lo(freq);
    if (w[0x2e + c]&1) {{
        {charge(0x565D, 0x566B, 0x5660)}
        low=lo(low+1);
    }} else {{ {charge(0x565D, 0x566B, 0x565D)} }}
    w[0x66+c]=low;
    if (c==2) {{
        {charge(0x56BF, 0x56F5, 0x56C2, 0x56CE)}
        dt+=15*{wave[0]}; ic+=15*{wave[1]};
        #pragma unroll 4
        for (U j=0;j<16;++j) io[48+j]=__ldg(wave+j);
        io[26]=128;
    }} else {{ {charge(0x56BF, 0x56F5, 0x56C6)} }}
    {charge(0x56F5, 0x5703)}
    U high=128|((freq>>8)&0x47);
    io[base+3]=low; io[base+4]=high;
    // Live residues below the CALL at 5668 are GetRegisterPointer's
    // return address and the earlier duty-cycle helper's nested call.
    s.sp+=2;
    red_push(s,bus.stack,s.pc+{0x566B - 0x55DC});
    red_push(s,bus.stack,s.pc+{0x5700 - 0x55DC});
    red_push(s,bus.stack,s.pc+{0x56BD - 0x55DC}); s.sp+=4;
    s.bcde=(high<<24)|(low<<16)|(3<<8)|c;
    s.a=base+3; s.f=c==3 ? H : 0; s.hl=0xff04+base;
    s.pc+={0x5703 - 0x55DC};
    goto pitch_tail;
}}""")
