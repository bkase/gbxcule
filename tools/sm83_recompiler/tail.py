"""Bounded arithmetic and scan loops from the slowest warps."""

from .emit import Emitter
from .isa import cost


def divide(r):
    """One subtraction or one shift at a time, even for divisor zero.

    Shift the four quotient bytes together. The increment on the subtract
    arm is only byte-wide. Carry, D and C survive at different exits.
    """
    g = r.graph("divide", (0x7DB3,), ((0x7DB3, 0x7E2D),), 13, (0x7DB3,))

    def arm(*taken, end=0x7DB3):
        path = g.path(0x7DB3, end, taken)
        ticks = cost(path, taken)
        assert ticks <= 640
        return f"dt+={ticks}; ic+={len(path)};"

    r.add(
        0x7DB3,
        "divide",
        f"""
    U x=(io[0x95]<<8)|io[0x96], divisor=(io[0x99]<<8)|io[0x9a];
    U q=(io[0x9b]<<24)|(io[0x9c]<<16)|(io[0x9d]<<8)|io[0x9e];
    U b=get(s,0), e=get(s,3);
    #pragma unroll 1
    while (left-dt>640) {{
        U diff=x-divisor;
        s.bcde=(lo(diff)<<24) | (e<<16) | (b<<8) | (divisor>>8);
        if (x>=divisor) {{
            x=diff; s.a=lo(q+1); q=(q&~255u)|s.a;
            s.f=zflag(s.a)|((s.a&15) ? 0 : H);
            {arm()}
        }} else if (b==1) {{
            {arm(0x7DC0, 0x7DD1, end=0x7E2D)}
            io[0x98]=lo(q); io[0x97]=lo(q>>8);
            divisor=(lo(x)<<8)|lo(divisor);
            x=q>>16; s.a=q>>24; s.f=Z|N;
            s.pc=red_pop(s,bus.stack);
            break;
        }} else {{
            q<<=1;
            e=lo(e-1);
            if (!e) {{
                {arm(0x7DC0, 0x7E07)}
                e=8;
                divisor=lo(divisor)<<8;
                x=(lo(x)<<8)|io[0x97];
                io[0x97]=io[0x98];
            }} else if (e==1) {{
                {arm(0x7DC0, 0x7DEC)}
                b=lo(b-1);
            }} else {{ {arm(0x7DC0, 0x7DEC, 0x7E07)} }}
            s.a=lo(divisor>>1); s.f=zflag(s.a)|((divisor&1)<<4);
            divisor>>=1;
            put(s,0,b); put(s,3,e);
        }}
    }}
    if (dt) {{
        io[0x95]=x>>8; io[0x96]=lo(x);
        io[0x99]=divisor>>8; io[0x9a]=lo(divisor);
        io[0x9b]=q>>24; io[0x9c]=lo(q>>16);
        io[0x9d]=lo(q>>8); io[0x9e]=lo(q);
    }}
    goto finish;""",
        "s.rom1==13*16384 && s.sp>=STACK_BASE && s.sp<=0xdffe",
    )


def scans(r):
    # Guard each trip independently. The stack and sprite records are
    # disjoint, and the last record cannot carry into the next page.
    for pc, end, name, test in (
        (0xBA7, 0xBC5, "front", "(s.hl&0xff0f)!=0xc100"),
        (0xC4E, 0xC7E, "pair_scan", "s.hl>0x3ffd"),
        (
            0x3DAE,
            0x3DBE,
            "array_scan",
            "s.hl>=0x8000 || s.rom1>0xfc000 || (s.rom1&16383)",
        ),
    ):
        g = r.graph(name, (pc,), ((pc, end),), cuts=(pc,))
        e = Emitter(g)
        if pc == 0xBA7:
            e.bind_wram()
        else:
            e.loads = {
                i.pc: "__ldg(bus.rom(s,s.hl))"
                for i in g.nodes.values()
                if i.memory == "r:hl"
            }
        r.add(
            pc,
            name,
            f"if ({test}) goto finish;\n" + e.dag(pc, exits={pc: name}),
            "s.sp>=STACK_BASE+16 && s.sp<=0xdffe",
        )

    for pc, end, branch, column in (
        (0x1D17, 0x1D2C, 0x1D2A, True),
        (0x1D44, 0x1D56, 0x1D54, False),
    ):
        name = "redraw_column" if column else "redraw_row"
        g = r.graph(name, (pc,), ((pc, end),), cuts=(pc,))
        path = g.path(pc, pc, (branch,))
        step = cost(path, (branch,))
        if column:
            assert step == cost(g.path(pc, pc, (branch, 0x1D20)), (branch, 0x1D20))
        update = (
            """
        ic-=lo(dest+1)<225;
        dest=0x9800|((dest+32)&1023);
        s.a=dest>>8;"""
            if column
            else """
        put(s,0,(dest+2)&31);
        dest=((dest+1)&0xffe0)|get(s,0);
        s.a=lo(dest);"""
        )
        r.add(
            pc,
            name,
            f"""
    U dest=s.bcde>>16, count=lo(s.bcde);
    #pragma unroll 1
    while (left-dt>{step} && dest-0x8000<8191 && s.hl-0xc000<8191) {{
        bus.ram[dest-0x8000]=*bus.work(s.hl);
        bus.ram[dest-0x8000+1]=*bus.work(s.hl+1);
        {update}
        s.hl+=2; count=lo(count-1);
        dt+={step}-(count ? 0 : 4); ic+={len(path)};
        s.f=N|zflag(count)|((count&15)==15 ? H : 0);
        s.bcde=(dest<<16)|(s.bcde&0xff00)|count;
        if (!count) {{ s.pc={end}; break; }}
    }}
    goto finish;""",
        )


def clears(r):
    """LD [HL+],A / DEC r / JR NZ with a byte countdown in B, C or D."""
    starts = (0x88, 0x18CB, 0x1918, 0x1950)
    steps = set()
    for pc in starts:
        g = r.graph(f"clear_{pc:x}", (pc,), ((pc, pc + 4),), cuts=(pc,))
        body = g.path(pc, pc, (pc + 2,))
        assert [i.op for i in body] == [
            0x22,
            0x15 if pc == 0x1950 else 0x05 if pc == 0x88 else 0x0D,
            0x20,
        ]
        steps.add(cost(body, (pc + 2,)))
    (step,) = steps
    for pc in starts[1:]:
        r.entries[pc] = ("", "clear_run")
    r.add(
        starts[0],
        "clear_run",
        f"""
    U reg=s.pc==0x1950 ? 2 : s.pc==0x88 ? 0 : 1;
    if (s.hl-0xc000>=8192) goto finish;
    U count=get(s,reg), n=min(min((left-1)/{step},count ? count : 256u),red_room(s.hl));
    if (!n) goto finish;
    B *dst=bus.work(s.hl);
    #pragma unroll 4
    for (U j=0;j<n;++j) dst[j]=s.a;
    s.hl+=n; count=lo(count-n); put(s,reg,count);
    s.f=(s.f&C)|N|zflag(count)|((count&15)==15 ? H : 0);
    if (!count) s.pc+=4;
    ic=n*3; dt=n*{step}-(count ? 0 : 4);
    goto finish;""",
    )


def transitions(r):
    # LCD-off and battle copies use identical 20-byte rows. INC E does
    # not propagate a carry, so stop before E could wrap within a row.
    g = r.graph("vram_row", (0x127F,), ((0x127F, 0x1291),), cuts=(0x127F,))
    other = r.graph("battle_row", (0x407F,), ((0x407F, 0x4091),), 15, (0x407F,))
    assert [i.raw for i in g.nodes.values()] == [i.raw for i in other.nodes.values()]
    inner = g.path(0x1281, 0x1281, (0x1285,))
    row = g.path(0x127F, 0x127F, (0x128F,))
    dt = cost(row, (0x128F,)) + 19 * cost(inner, (0x1285,))
    assert (
        g[0x127F].imm == 20
        and g[0x1287].imm == 12
        and cost(row, (0x128F,)) == g.measure(0x127F, 0x127F, 0x128B, 0x128F)[0]
    )
    r.entries[0x407F] = ("s.rom1==15*16384", "vram_row")
    r.add(
        0x127F,
        "vram_row",
        f"""
    U dest=s.bcde>>16;
    #pragma unroll 1
    while (left-dt>{dt} && dest-0x8000<=8192-20 && lo(dest)<236 &&
           s.hl-0xc000<8192 && red_room(s.hl)>=20 && !((dest|s.hl)&3)) {{
        #pragma unroll
        for (U j=0;j<5;++j)
            reinterpret_cast<U *>(bus.ram+(dest-0x8000))[j] =
                reinterpret_cast<U *>(bus.work(s.hl))[j];
        U b=lo(get(s,0)-1);
        dest+=32; s.hl+=20;
        s.bcde=(dest<<16)|(b<<8);
        s.a=lo(dest); s.f=zflag(b)|N|((b&15)==15 ? H : 0)|(s.a<12 ? C : 0);
        dt+={dt}-(b ? 0 : 4); ic+={len(row) + 19 * len(inner)}-(s.a>=12);
        if (!b) {{ s.pc+=18; break; }}
    }}
    goto finish;""",
    )
    g = r.graph("clear_vram", (0x406F,), ((0x406F, 0x4077),), 15, (0x406F,))
    path = g.path(0x406F, 0x406F, (0x4075,))
    step = cost(path, (0x4075,))
    assert g[0x406F].imm == 127
    r.add(
        0x406F,
        "clear_vram",
        f"""
    if (s.hl-0x8000>=8192) goto finish;
    U count=word(s.bcde);
    U n=min(min((left-1)/{step},count ? count : 65536u),0xa000-s.hl);
    if (!n) goto finish;
    #pragma unroll 4
    for (U j=0;j<n;++j) bus.ram[s.hl-0x8000+j]=127;
    s.hl+=n; count=word(count-n); set_pair(s,0,count);
    s.a=(count>>8)|lo(count); s.f=zflag(count);
    if (!count) s.pc=0x4077;
    ic=n*{len(path)}; dt=n*{step}-(count ? 0 : 4);
    goto finish;""",
        "s.rom1==15*16384",
    )
    for pc, reg in ((0x1166, 0), (0xA32, 1)):
        name = f"load_{pc:x}"
        g = r.graph(name, (pc,), ((pc, pc + 6),), cuts=(pc,))
        path = g.path(pc, pc, (pc + 4,))
        step = cost(path, (pc + 4,))
        if pc == 0x1166:
            body = """
    if (de-0xc000>=8192) goto finish;
    n=min(n,256-lo(de));
    #pragma unroll 4
    for (U j=0;j<n;++j) *bus.work(s.hl+j)=*bus.work(de+j)=s.a;
    put(s,3,lo(de+n));"""
        else:
            body = """
    if (de>=0x8000 || s.rom1>0xfc000 || (s.rom1&16383)) goto finish;
    n=min(n,16384-(de&16383));
    const B *src=bus.rom(s,de);
    #pragma unroll 4
    for (U j=0;j<n;++j) *bus.work(s.hl+j)=__ldg(src+j);
    if (n) s.a=__ldg(src+n-1);
    set_pair(s,1,de+n);"""
        r.add(
            pc,
            name,
            f"""
    if (s.hl-0xc000>=8192) goto finish;
    U de=s.bcde>>16, count=get(s,{reg});
    U n=min(min((left-1)/{step},count ? count : 256u),red_room(s.hl));
    if (!n) goto finish;
    {body}
    s.hl+=n; count=lo(count-n); put(s,{reg},count);
    s.f=(s.f&C)|N|zflag(count)|((count&15)==15 ? H : 0);
    if (!count) s.pc+=6;
    ic=n*{len(path)}; dt=n*{step}-(count ? 0 : 4);
    goto finish;""",
        )


def battle(r):
    # Zero in C encodes 256 iterations. The early exit preserves C.
    g = r.graph("bonus_pp", (0x6661,), ((0x6661, 0x6674),), 3, (0x6661,))

    def arm(*taken):
        dt, ic = g.measure(0x6661, 0x6661, 0x6672, *taken)
        return f"ticks={dt}; count={ic};"

    r.add(
        0x6661,
        "bonus_pp",
        f"""
    U amount=io[0x98], total=get(s,0), n=lo(s.bcde), mode=w[0x111e];
    if (mode==1) goto finish;
    U ticks,count;
    if (amount<8) {{ {arm(0x6665)} }} else {{ {arm()} }}
    U trips=min(n ? n : 256u,(left-1)/ticks);
    if (!trips) goto finish;
    n=lo(n-trips); total=lo(total+trips*min(amount,7u));
    set_pair(s,0,(total<<8)|n); s.a=lo(mode-1);
    s.f=N|zflag(n)|((n&15)==15 ? H : 0)|(total<min(amount,7u) ? C : 0);
    ic=count*trips; dt=ticks*trips-(n ? 0 : 4);
    if (!n) s.pc=0x6674;
    goto finish;""",
        "s.rom1==3*16384",
    )

    g = r.graph("name_scan", (0x37B8,), ((0x37B8, 0x37BD),), cuts=(0x37B8,))
    e = Emitter(g)
    e.loads[0x37B8] = "__ldg(bus.rom(s,s.hl))"
    r.add(
        0x37B8,
        "name_scan",
        "if (s.hl>=0x8000) goto finish;\n" + e.dag(0x37B8, exits={0x37B8: "name_scan"}),
        "s.rom1<=0xfc000 && !(s.rom1&16383)",
    )
    for start, end in ((0x7890, 0x78A5), (0x78AA, 0x78BD)):
        label = f"sprite_search_{start:x}"
        g = r.graph(label, (start,), ((start, end),), 5, (start,))
        e = Emitter(g)
        e.bind_wram(de_reads=True)
        r.add(
            start,
            label,
            e.dag(start, exits={start: label}),
            "s.rom1==5*16384 && (s.bcde>>24)==0xc2 && s.hl-0xc000<8192",
        )


def scale(r):
    # Duplicate the low nibble, read the source again (it might alias the
    # first two writes), then duplicate the high nibble. Both pushes of HL
    # leave their values below SP, even when the loop ends on this trip.
    g = r.graph("scale", (0x7E59,), ((0x7E59, 0x7E6F), (0x7E97, 0x7EA8)), 11, (0x7E59,))
    step, retired = g.measure(0x7E59, 0x7E59, 0x7E6D)
    ticks, n = g.measure(0x7E97, 0x7EA8, 0x7E9F)
    assert g[0x7E9A].imm == 0x7EA8 and g[0x7E5B].imm == 0xFFC9 and g[0x7E65].imm == 55
    step += 2 * ticks
    retired += 2 * n
    r.add(
        0x7E59,
        "scale",
        f"""
    U de=s.bcde>>16, c=lo(s.bcde);
    if (de-0xa000>=8192 || s.hl-0xa000>=8192) goto finish;
    B *p=red_window(bus,0xa000);
    if (!p) goto finish;
    const B *table=bus.v.rom+11*16384+0x3ea8;
    #pragma unroll 1
    while (left-dt>{step} && de>=0xa000 && s.hl>=0xa039) {{
        B *dst=p+(s.hl-0xa000);
        U offset=de-0xa000;
        dst[0]=dst[-1]=__ldg(table+(p[offset]&15));
        dst[-56]=dst[-57]=s.a=__ldg(table+(p[offset]>>4));
        red_push(s,bus.stack,word(s.bcde)); red_push(s,bus.stack,0x7e6b);
        red_push(s,bus.stack,s.hl-56);
        s.sp+=6;
        s.hl-=2; --de; c=lo(c-1);
        s.bcde=(de<<16)|(s.bcde&0xff00)|c;
        s.f=zflag(c)|N|((c&15)==15 ? H : 0);
        dt+={step}-(c ? 0 : 4); ic+={retired};
        if (!c) {{ s.pc=0x7e6f; break; }}
    }}
    goto finish;""",
        "s.rom1==11*16384 && s.sp>=STACK_BASE+6 && s.sp<=0xe000",
    )


def dex(r):
    # CountSetBits visits the bits of a byte from low to high. DEC D,
    # then DEC B, preserve only the carry of the very last ADC. It can
    # overflow iff that bit was set and the final byte count wrapped.
    g = r.graph("count_set_bits", (0x2B81,), ((0x2B81, 0x2B91),), cuts=(0x2B81, 0x2B85))
    inner = g.path(0x2B85, 0x2B85, (0x2B8C,))
    outer = g.path(0x2B81, 0x2B81, (0x2B8F,))
    assert [i.op for i in inner] == [0xCB, 0x3E, 0x89, 0x4F, 0x15, 0x20]
    assert g[0x2B85].imm == 0x3B and g[0x2B83].imm == 8
    step = cost(outer, (0x2B8F,)) + 7 * cost(inner, (0x2B8C,))
    r.add(
        0x2B81,
        "count_set_bits",
        f"""
    U b=get(s,0), c=lo(s.bcde);
    if (s.hl-0xc000>=8192) goto finish;
    U n=min((left-1)/{step},min(b ? b : 256u,red_room(s.hl)));
    if (!n) goto finish;
    U last=0;
    #pragma unroll 1
    for (U i=0;i<n;++i) {{
        last=*bus.work(s.hl+i);
        c+=__popc(last);
    }}
    s.hl+=n; b=lo(b-n); s.a=lo(c);
    s.bcde=(b<<8)|s.a;
    s.f=N|zflag(b)|((b&15)==15 ? H : 0)|(!s.a && last>=128 ? C : 0);
    ic=n*{len(outer) + 7 * len(inner)}; dt=n*{step}-(b ? 0 : 4);
    if (!b) s.pc=0x2b91;
    goto finish;""",
    )
    g = r.graph("dex_index", (0x5004,), ((0x5004, 0x5009),), 16, cuts=(0x5004,))
    assert [i.op for i in g.path(0x5004, 0x5004, (0x5007,))] == [12, 42, 184, 32]
    step, insns = g.measure(0x5004, 0x5004, 0x5007)
    r.add(
        0x5004,
        "dex_index",
        f"""
    if (s.hl-0x4000>=16384) goto finish;
    U n=min((left-1)/{step},0x8000-s.hl), b=get(s,0);
    if (!n) goto finish;
    U i=0;
    #pragma unroll 1
    do {{
        s.a=__ldg(bus.rom(s,s.hl+i));
        ++i;
    }} while (s.a!=b && i<n);
    s.hl+=i; put(s,1,lo(s.bcde+i)); alu(s,7,b);
    dt=i*{step}-(s.a==b ? 4 : 0); ic=i*{insns};
    if (s.a==b) s.pc=0x5009;
    goto finish;""",
        "s.rom1==16*16384",
    )
