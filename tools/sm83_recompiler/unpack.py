"""Bounded sprite decoding into the current MBC3 SRAM bank."""

from .emit import Emitter
from .isa import cost


def unpack(r):
    # All dynamic references are to ROM, the active SRAM window, D0xx or
    # the guest stack. Do not specialize disabled SRAM or RTC registers.
    guard = (
        "s.sp>=STACK_BASE+8 && s.sp<=0xdffe && bus.cart && "
        "bus.cold.at(offsetof(State,enabled)) && "
        "bus.cold.at(offsetof(State,rtc_sel))<4 && "
        "bus.cold.at(offsetof(State,ram_off))<=24576"
    )
    g = r.graph(
        "unpack",
        (0x2580, 0x25C4, 0x2670),
        ((0x2580, 0x2595), (0x25C4, 0x2630), (0x2897, 0x28A6), (0x2649, 0x269F)),
        cuts=(0x2580, 0x25C4, 0x2670),
    )

    charge = Emitter(g).charge
    writes = [
        g.measure(0x2649, 0x2670, *arm) for arm in ((0x264E,), (0x2652,), (0x2654,), ())
    ]
    assert [g[p].target for p in (0x2580, 0x2584, 0x258D, 0x2590, 0x25C6, 0x25CA)] == [
        0x2670,
        0x2670,
        0x2649,
        0x25D8,
        0x2649,
        0x25D8,
    ]
    assert g[0x2676].target == 0x268B
    # Each input bit is rotated out of the MSB. A refill can change B,
    # HL and the two bytes below the call. Keep those even on a zero
    # literal, where no store to the sprite buffer follows.
    bit = f"""
        U bits=p[6], data=p[5];
        if (bits==1) {{
            U src=p[11]+256*p[12];
            data=__ldg(bus.rom(s,src));
            put(s,0,data); s.hl=src+1;
            p[11]=lo(s.hl); p[12]=s.hl>>8;
            red_push(s,bus.stack,0x2679); s.sp+=2;
            {charge(0x2670, 0x268B)}
            {charge(0x268B, 0x269F)}
            bits=9;
        }} else {{
            {charge(0x2670, 0x268B, 0x2674)}
        }}
        p[6]=lo(bits-1);
        p[5]=lo((data<<1)|(data>>7));
        s.a=data>>7;
    """
    rom = "s.rom1>0xfc000 || (s.rom1&16383) || p[12]>=128"
    r.add(
        0x2670,
        "input_bit",
        f"""
    B *p=w+0x10a0;
    if (left<=320 || {rom}) goto finish;
    {bit}
    s.f=zflag(s.a)|H;
    s.pc=red_pop(s,bus.stack);
    goto finish;""",
        "s.sp>=STACK_BASE+8 && s.sp<=0xdffe",
    )
    r.entries[0x2580] = (guard, "unpack")
    r.add(
        0x25C4,
        "unpack",
        f"""
    B *p=w+0x10a0, *cart=bus.cart+bus.cold.at(offsetof(State,ram_off));
    #pragma unroll 1
    while (left-dt>1200) {{
        U ptr=p[13]+256*p[14], offset=p[7], next=lo(p[2]+1), height=p[4];
        if (offset>3 || ptr-0xa000>=8192 ||
            (next==height && !offset && lo(p[1]+8)==p[3])) break;
        bool run=s.pc==0x25c4;
        U pair_bits=0;
        if (!run) {{
            if ({rom}) break;
            // At most one refill in two bits, including an initial zero
            // count, which wraps to FF on DEC.
            #pragma unroll 1
            for (U j=0;j<2;++j) {{
                red_push(s,bus.stack,j ? 0x2587 : 0x2583);
                {bit}
                s.sp+=2;
                pair_bits=pair_bits*2+s.a;
            }}
            put(s,1,pair_bits&2);
            if (!pair_bits) {{
                {charge(0x2580, 0x2595, 0x258B)}
                s.pc=0x2595; s.f=Z|H;
                break;
            }}
            {charge(0x2580, 0x2580)}
            put(s,3,pair_bits<<(2*offset));
            cart[ptr-0xa000]|=get(s,3);
        }} else {{
            {charge(0x25C4, 0x25CD)}
        }}
        // The move call overwrites the write call's return slot.
        red_push(s,bus.stack,run ? 0x25cd : 0x2593); s.sp+=2;
        dt+=offset==0 ? {writes[0][0]} : offset==1 ? {writes[1][0]} :
            offset==2 ? {writes[2][0]} : {writes[3][0]};
        ic+=offset==0 ? {writes[0][1]} : offset==1 ? {writes[1][1]} :
            offset==2 ? {writes[2][1]} : {writes[3][1]};
        s.hl=ptr; put(s,0,height);
        if (next==height) {{
            p[2]=0;
            if (offset) {{
                {charge(0x25D8, 0x2610, 0x25E1)}
                p[7]=offset-1; s.f=N|zflag(offset-1);
                s.hl=0xd0b0; p[13]=p[15]; s.a=p[14]=p[16];
            }} else {{
                {charge(0x25D8, 0x28A6, 0x25E1, 0x25FE)}
                p[7]=3; p[1]+=8; put(s,0,p[1]);
                s.a=p[3]; alu(s,7,p[1]);
                ++s.hl; p[13]=p[15]=lo(s.hl); s.a=p[14]=p[16]=s.hl>>8;
            }}
        }} else {{
            p[2]=next;
            s.a=p[13]=lo(ptr+1);
            if (s.a) {{
                {charge(0x25D8, 0x25EE, 0x25ED)}
            }} else {{
                {charge(0x25D8, 0x25F6)}
                s.a=++p[14];
            }}
            s.f=zflag(s.a)|((s.a&15) ? 0 : H)|(next<height ? C : 0);
        }}
        if (run) {{
            s.bcde-=1u<<16;
            s.a=get(s,2);
            if (s.a) {{
                {charge(0x25CD, 0x25C4, 0x25D0, 0x25D4)}
            }} else {{
                s.a=get(s,3);
                if (s.a) {{ {charge(0x25CD, 0x25C4, 0x25D4)} }}
                else {{ {charge(0x25CD, 0x2580)} s.pc=0x2580; }}
            }}
            s.f=zflag(s.a)|H;
        }}
    }}
    goto finish;""",
        guard,
    )
    runs(r, bit, rom)
    center(r, guard)
    differential(r, guard)
    merge(r, guard)


def center(r, guard):
    g = r.graph("center_column", (0x16CF,), ((0x16CF, 0x16D5),), cuts=(0x16CF,))
    step, insns = g.measure(0x16CF, 0x16CF, 0x16D3)
    assert [i.op for i in g.path(0x16CF, 0x16CF, (0x16D3,))] == [
        0x1A,
        0x13,
        0x22,
        0x0D,
        0x20,
    ]
    r.add(
        0x16CF,
        "center_column",
        f"""
    U de=s.bcde>>16, count=lo(s.bcde);
    if (de-0xa000>=8192 || s.hl-0xa000>=8192) goto finish;
    U n=min((left-1)/{step},min(count ? count : 256u,0xc000-max(de,s.hl)));
    if (!n) goto finish;
    B *cart=bus.cart+bus.cold.at(offsetof(State,ram_off));
    // The source and destination can overlap. Read each byte just
    // before writing it, including the final value published in A.
    #pragma unroll 1
    for (U j=0;j<n;++j)
        cart[s.hl-0xa000+j]=s.a=cart[de-0xa000+j];
    count=lo(count-n);
    s.hl+=n; s.bcde+=n<<16; put(s,1,count);
    s.f=(s.f&C)|N|zflag(count)|((count&15)==15 ? H : 0);
    ic=n*{insns}; dt=n*{step}-(count ? 0 : 4);
    if (!count) s.pc=0x16d5;
    goto finish;""",
        guard,
    )


def differential(r, guard):
    g = r.graph(
        "differential", (0x2704,), ((0x2704, 0x2747), (0x276D, 0x27A7)), cuts=(0x2704,)
    )

    measure = g.measure

    def nybble(flip, previous, odd):
        jumps = [0x2799, 0x279F if odd else 0x2771]
        if not flip:
            jumps.append(0x277A)
        if previous:
            jumps.append(0x2783)
        return measure(0x276D, 0x27A7, *jumps)

    # Odd values take INC C's arm but skip the final SWAP. Compute the
    # costs for both selector bits and verify they are additive.
    base, count = nybble(False, False, False)
    flip_t, flip_n = nybble(True, False, False)
    prev_t, prev_n = nybble(False, True, False)
    for x in (False, True):
        for y in (False, True):
            for z in (False, True):
                assert nybble(x, y, z) == (
                    base + x * (flip_t - base) + y * (prev_t - base),
                    count + x * (flip_n - count) + y * (prev_n - count),
                )
    ticks, insns = measure(0x2704, 0x2704, 0x272E, 0x2745)
    assert measure(0x2704, 0x2704, 0x2745) == (ticks, insns + 1)
    assert g[0x2712].target == g[0x271B].target == 0x276D
    bound = ticks + 2 * max(
        nybble(x, y, False)[0] for x in (False, True) for y in (False, True)
    )
    advance = r.graph(
        "differential_column", (0x2747,), ((0x2747, 0x276D), (0x2897, 0x28A6))
    )
    assert advance[0x2763].target == 0x2897
    charge = Emitter(advance).charge
    more = advance.measure(0x2747, 0x2704)[0] + advance.measure(0x2897, 0x28A6)[0]
    assert more >= advance.measure(0x2747, 0x276D, 0x2758)[0]
    r.add(
        0x2704,
        "differential",
        f"""
    B *p=w+0x10a0, *cart=bus.cart+bus.cold.at(offsetof(State,ram_off));
    U t0=p[17]+256*p[18], t1=p[19]+256*p[20];
    if (max(t0,t1)>0x3ff8 || lo(t0)>248 || lo(t1)>248) goto finish;
    U flipped=p[10]!=0, bit=flipped ? 8 : 1;
    while (left-dt>{bound}) {{
        U ptr=p[13]+256*p[14];
        if (ptr-0xa000>=8192) break;
        U value=cart[ptr-0xa000], prev=get(s,3), decoded=0;
        #pragma unroll
        for (U j=0;j<2;++j) {{
            U part=(value>>(4-4*j))&15;
            U table=(prev&bit) ? t1 : t0;
            U packed=__ldg(bus.v.rom+table+(part>>1));
            dt+={base}+{flip_t - base}*flipped+({prev_t - base})*((prev&bit)!=0);
            ic+={count}+{flip_n - count}*flipped+({prev_n - count})*((prev&bit)!=0);
            prev=(packed>>((part&1) ? 0 : 4))&15;
            decoded=(decoded<<4)|prev;
        }}
        red_push(s,bus.stack,0x271e); s.sp+=2;
        cart[ptr-0xa000]=decoded;
        U carry=lo(ptr)+p[4]>255;
        s.hl=ptr+(carry<<8);
        p[13]=lo(ptr+p[4]); p[14]=s.hl>>8;
        U col=p[1]=lo(p[1]+8);
        s.bcde=((decoded&240)<<24)|(prev<<16)|(col<<8)|(value&1);
        s.a=p[3]; alu(s,7,col);
        ic+={insns}+carry;
        dt+={ticks}-(s.a==col ? 4 : 0);
        if (s.a==col) {{
            if (left-dt<={more}) {{ s.pc=0x2747; break; }}
            p[1]=0; put(s,3,0);
            U row=p[2]=lo(p[2]+1);
            put(s,0,row);
            if (row==p[4]) {{
                {charge(0x2747, 0x276D, 0x2758)}
                s.a=p[2]=0; s.f=Z;
                s.pc=red_pop(s,bus.stack);
                break;
            }}
            {charge(0x2747, 0x2704)}
            {charge(0x2897, 0x28A6)}
            s.a=p[4]; alu(s,7,row);
            s.hl=word(p[15]+256*p[16]+1);
            p[13]=p[15]=lo(s.hl);
            s.a=p[14]=p[16]=s.hl>>8;
            red_push(s,bus.stack,0x2766); s.sp+=2;
        }}
    }}
    goto finish;""",
        guard,
    )


def merge(r, guard):
    # The interleaver walks backwards and may overlap unread data. Retain
    # guest byte order. Bound all three streams before forming pointers.
    g = r.graph("interlace", (0x16FC,), ((0x16FC, 0x170F),), cuts=(0x16FC,))
    path = g.path(0x16FC, 0x16FC, (0x170D,))
    assert [i.op for i in path] == [0x1A, 0x1B, 0x32, 0x0A, 0x0B, 0x32] * 2 + [
        0xF0,
        0x3D,
        0xE0,
        0x20,
    ]
    step = cost(path, (0x170D,))
    r.add(
        0x16FC,
        "interlace",
        f"""
    B *cart=bus.cart+bus.cold.at(offsetof(State,ram_off));
    U de=s.bcde>>16, bc=word(s.bcde);
    U count=io[0x8b], n=min((left-1)/{step}, count ? count : 256u);
    if (!n || max(s.hl,max(de,bc))>=0xc000 || s.hl+1<0xa000+4*n ||
        min(de,bc)+1<0xa000+2*n) goto finish;
    #pragma unroll 1
    for (U j=0;j<2*n;++j) {{
        cart[s.hl-0xa000-2*j]=cart[de-0xa000-j];
        cart[s.hl-0xa001-2*j]=cart[bc-0xa000-j];
    }}
    s.bcde-=n*0x20002; s.hl-=4*n;
    s.a=io[0x8b]=lo(count-n); s.f=(s.f&C)|N|zflag(s.a)|((s.a&15)==15 ? H:0);
    ic=n*{len(path)}; dt=n*{step}-(s.a ? 0 : 4);
    if (!s.a) s.pc=0x170f;
    goto finish;""",
        guard,
    )
    g = r.graph(
        "xor_chunks", (0x27EF,), ((0x27EF, 0x281F), (0x2837, 0x2841)), cuts=(0x27EF,)
    )
    normal = g.path(0x27EF, 0x27EF, (0x27F3, 0x281D))
    flipped = g.path(0x27EF, 0x27EF, (0x281D,)) + 2 * g.path(0x2837, 0x2841, (0x283C,))
    base = g[0x2837].imm
    assert base == 0x2867 and g[0x2805].target == 0x2837
    r.add(
        0x27EF,
        "xor_chunks",
        f"""
    B *cart=bus.cart+bus.cold.at(offsetof(State,ram_off));
    U de=s.bcde>>16;
    if (de-0xa000>=8192 || s.hl-0xa000>=8192) goto finish;
    bool flip=w[0x10aa]!=0;
    U step=flip ? {cost(flipped, (0x281D, 0x283C))} : {cost(normal, (0x27F3, 0x281D))};
    U start=w[0x10a2], count=lo(w[0x10a4]-start);
    U n=min((left-1)/step,min(0xc000-max(s.hl,de),count ? count : 256u));
    if (!n) goto finish;
    #pragma unroll 1
    for (U j=0;j<n;++j) {{
        B *dst=cart+(de-0xa000+j);
        if (flip) {{
            U value=*dst;
            U high=__ldg(bus.v.rom+{base}+(value>>4))<<4;
            *dst=high|__ldg(bus.v.rom+{base}+(value&15));
            put(s,1,high);
        }}
        *dst^=cart[s.hl-0xa000+j];
    }}
    if (flip) {{
        red_push(s,bus.stack,de+n-1); red_push(s,bus.stack,0x2808); s.sp+=4;
    }}
    s.hl+=n; s.bcde+=n<<16;
    U pos=w[0x10a2]=lo(start+n);
    put(s,0,pos); s.a=w[0x10a4]; alu(s,7,pos);
    ic=n*(flip ? {len(flipped)} : {len(normal)});
    dt=n*step-(s.a==pos ? 4 : 0);
    if (s.a==pos) s.pc=0x281f;
    goto finish;""",
        guard,
    )


def runs(r, bit, rom):
    # The length prefix has a unary part followed by C+1 payload bits.
    # Keep the two loops interruptible at every read. Refills can overwrite
    # HL, B and the slot below each call, but not the saved table word.
    g = r.graph("zero_length", (0x2595,), ((0x2595, 0x25C4),), cuts=(0x2597, 0x25B2))
    charge = Emitter(g).charge
    assert g[0x25A2].imm == 0x269F and g[0x2597].target == g[0x25B2].target == 0x2670
    guard = "s.sp>=STACK_BASE+8 && s.sp<=0xdffe"
    r.entries[0x2597] = (guard, "zero_length")
    r.add(
        0x25B2,
        "zero_length",
        f"""
    B *p=w+0x10a0;
    #pragma unroll 1
    while (left-dt>600 && !({rom})) {{
        bool unary=s.pc==0x2597;
        red_push(s,bus.stack,unary ? 0x259a : 0x25b5);
        {bit}
        s.sp+=2;
        U c=lo(s.bcde);
        if (unary) {{
            if (s.a) {{
                {charge(0x2597, 0x2597)}
                put(s,1,lo(c+1));
                s.f=zflag(lo(c+1))|((c&15)==15 ? H : 0);
            }} else {{
                {charge(0x2597, 0x25B2, 0x259B, 0x25A7)}
                U offset=lo(2*c), addr=0x269f+offset;
                if (offset>96) ++ic;
                s.a=__ldg(bus.v.rom+addr);
                red_push(s,bus.stack,s.a|(__ldg(bus.v.rom+addr+1)<<8));
                s.hl=addr+1; set_pair(s,1,0); put(s,1,lo(c+1));
                s.f=zflag(lo(c+1))|((c&15)==15 ? H : 0)|(offset>96 ? C : 0);
                s.pc=0x25b2;
            }}
        }} else {{
            s.a|=get(s,3); put(s,1,lo(c-1));
            U value=(s.bcde>>16)|s.a;
            if (c!=1) {{
                {charge(0x25B2, 0x25B2)}
                set_pair(s,1,value<<1);
                s.f=zflag(get(s,2))|((value>>11)&C);
            }} else {{
                {charge(0x25B2, 0x25C4, 0x25B8)}
                U base=red_pop(s,bus.stack), sum=base+value;
                s.hl=word(sum); set_pair(s,1,s.hl);
                s.f=Z|((sum>>12)&C)|(((base^value^sum)&4096)>>7);
                s.pc=0x25c4;
                break;
            }}
        }}
    }}
    goto finish;""",
        guard,
    )
