"""Small block operations over a proved, contiguous guest window."""

from .isa import cost


def streams(r):
    # All four loops use BC as a 16-bit countdown. The last OR B / OR C
    # produces the same flags on every variant, killing intermediate flags.
    for bank, a, end, ops, body in (
        (
            28,
            0x7858,
            0x7860,
            [0x2A, 0x82, 0x57],
            """
    U sum = s.bcde>>24;
    #pragma unroll 4
    for (U j=0;j<n;++j) sum+=ptr[j];
    put(s,2,lo(sum));""",
        ),
        (
            0,
            0x16E2,
            0x16E9,
            [0xAF, 0x22],
            """
    #pragma unroll 4
    for (U j=0;j<n;++j) ptr[j]=0;""",
        ),
        (
            0,
            0x171B,
            0x1723,
            [0xCB, 0x23],
            """
    #pragma unroll 4
    for (U j=0;j<n;++j) ptr[j]=lo((ptr[j]<<4)|(ptr[j]>>4));""",
        ),
        (
            0,
            0x1837,
            0x1841,
            [0x2A, 0x12, 0x13, 0x12, 0x13],
            """
    U dest=s.bcde>>16;
    if (dest-0x8000>=8192) goto finish;
    n=min(n,(0xa000-dest)/2);
    #pragma unroll 4
    for (U j=0;j<n;++j) {
        B v=ptr[j];
        bus.ram[dest-0x8000+2*j]=bus.ram[dest-0x8000+2*j+1]=v;
    }
    s.bcde+=n<<17;""",
        ),
    ):
        label = f"stream_{a:x}"
        g = r.graph(label, (a,), ((a, end),), bank, cuts=(a,))
        path = g.path(a, a, (end - 2,))
        rom = a == 0x1837
        assert [i.op for i in path] == ops + [0xB] + (
            [0x79, 0xB0] if rom else [0x78, 0xB1]
        ) + [0x20]
        if a == 0x171B:
            assert g[a].imm == 0x36
        ticks = cost(path, (end - 2,))
        if rom:
            setup = """
    if (s.hl>=0x8000 || s.rom1>0xfc000 || (s.rom1&16383)) goto finish;
    const B *ptr=bus.rom(s,s.hl);
    n=min(n,16384-(s.hl&16383));"""
        else:
            setup = """
    B *ptr=red_window(bus,s.hl);
    if (!ptr) goto finish;
    n=min(n,8192-(s.hl&8191));"""
        r.add(
            a,
            label,
            f"""
    U count=word(s.bcde);
    U n=min((left-1)/{ticks},count ? count : 65536u);
    {setup}
    {body}
    if (!n) goto finish;
    s.hl+=n;
    count=word(count-n);
    set_pair(s,0,count);
    s.a=lo(count)|(count>>8); s.f=zflag(count);
    ic=n*{len(path)};
    dt=n*{ticks}-(count ? 0 : 4);
    if (!count) s.pc={end};
    goto finish;""",
            f"s.rom1=={bank << 14}" if bank else "",
        )
