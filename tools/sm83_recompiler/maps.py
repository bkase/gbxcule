"""LoadCurrentMapView. Fold a 4x4 ROM block and the visible-area rows."""

from .emit import Emitter
from .isa import cost


def maps(r):
    guard = "s.sp>=STACK_BASE+16 && s.sp<=0xdffc"
    # The map's six tiles per row each have a 24-byte destination pitch.
    # DE reads precede the tile stores. The disjoint stack retains all five
    # saved words, including the last BC pushed inside DrawTileBlock.
    g = r.graph("map_tile", (0xCC6,), ((0xCC6, 0xCD9), (0xF1D, 0xF4D)), cuts=(0xCC6,))
    row = g.path(0xF37, 0xF37, (0xF4A,))
    assert [i.op for i in row] == [0xC5] + [0x1A, 0x22, 0x13] * 3 + [
        0x1A,
        0x77,
        0x13,
        1,
        9,
        0xC1,
        0x0D,
        0x20,
    ]
    trip = g.path(0xCC6, 0xCC6, (0xCD7,)) + g.path(0xF1D, 0xF37) + row * 4 + [g[0xF4C]]
    ticks = cost(trip, (0xCD7, 0xF4A)) - 4
    assert g[0xF44].imm == 21 and g[0xCCB].target == 0xF1D
    r.add(
        0xCC6,
        "map_tile",
        f"""
    while (left-dt>{ticks} && (s.hl&3)==0 && s.hl-0xc000<=0x1800-76 &&
           (s.bcde>>16)-0xc000<0x1800 && s.rom1<=0xfc000 && !(s.rom1&16383)) {{
        U tile=w[(s.bcde>>16)-0xc000];
        U table=w[0x152c]+(w[0x152d]<<8);
        U source=word(table+16*tile);
        if (source>=0x8000 || (source&16383)>16368) break;
        const U *block=reinterpret_cast<const U *>(bus.rom(s,source&~3u));
        U *dest=reinterpret_cast<U *>(w+(s.hl-0xc000));
        red_push(s,bus.stack,word(s.bcde)); red_push(s,bus.stack,s.bcde>>16);
        red_push(s,bus.stack,s.hl); red_push(s,bus.stack,0xcce);
        red_push(s,bus.stack,((tile>>4)<<8)|1);
        s.sp+=10;
        U shift=(source&3)*8;
        U last=shift ? __ldg(block+4) : 0;
        #pragma unroll
        for (U j=0;j<4;++j) {{
            U next=j==3 ? last : __ldg(block+j+1);
            U value=__funnelshift_rc(__ldg(block+j),next,shift);
            dest[6*j]=value;
            if (j==3) s.a=value>>24;
        }}
        s.hl+=4;
        U c=lo(s.bcde-1);
        s.bcde+=1u<<16; put(s,1,c);
        // ADD HL,21 on the fourth row cannot overflow 16 bits.
        s.f=N|zflag(c)|((c&15)==15 ? H : 0);
        ic+={len(trip)}; dt+={ticks}-(c ? 0 : 4);
        if (!c) {{ s.pc=0xcd9; break; }}
    }}
    goto finish;""",
        guard,
    )
    # Alias proof for a complete row. Guard each iteration independently,
    # so odd coordinates or the final partial row can resume scalar.
    g = r.graph("visible_rows", (0xD0E,), ((0xD0E, 0xD20),), cuts=(0xD0E,))
    inner = g.path(0xD10, 0xD10, (0xD14,))
    assert [i.op for i in inner] == [0x2A, 0x12, 0x13, 0x0D, 0x20]
    outer = g.path(0xD0E, 0xD0E, (0xD1E,))
    assert g[0xD0E].imm == 20 and g[0xD16].imm == 4
    ticks = cost(outer, (0xD1E,)) + 19 * cost(inner, (0xD14,))
    r.add(
        0xD0E,
        "visible_rows",
        f"""
    while (left-dt>{ticks} && s.hl-0xc500<=0x1000-20 &&
           (s.bcde>>16)-0xc300<=0x208-20 && (s.bcde>>16)+20<=s.hl) {{
        B *dst=w+((s.bcde>>16)-0xc000);
        const B *src=w+(s.hl-0xc000);
        #pragma unroll
        for (U j=0;j<20;++j) dst[j]=src[j];
        s.hl+=24;
        U b=lo(get(s,0)-1);
        s.bcde=((s.bcde+0x140000)&0xffff0000u)|(b<<8);
        s.a=lo(s.hl);
        s.f=N|zflag(b)|((b&15)==15 ? H : 0)|(s.a<4 ? C : 0);
        dt+={ticks}-(b ? 0 : 4);
        ic+={len(outer) + 19 * len(inner)}-(s.a>=4);
        if (!b) {{ s.pc=0xd20; break; }}
    }}
    goto finish;""",
    )
    for a, b, exits in (
        (0xCAA, 0xCC2, {0xCC2: "map_row"}),
        (0xCD9, 0xD0E, {0xD0E: "visible_rows", 0xCC2: "map_row"}),
        (0xD20, 0xD27, {}),
    ):
        name = f"view_{a:x}"
        g = r.graph(name, (a,), ((a, b),))
        valid = guard if a == 0xCAA else "s.sp>=STACK_BASE+16 && s.sp<=0xdff8"
        r.add(a, name, Emitter(g).dag(a, exits=exits), valid)
    g = r.graph("map_row", (0xCC2,), ((0xCC2, 0xCC6),))
    r.parts.append(
        "map_row: {" + Emitter(g).dag(0xCC2, exits={0xCC6: "map_tile"}) + "}"
    )


def movement(r):
    # The update begins by setting H=C1. Only a single INC HL can carry
    # into C2. The direct entry to collision still checks sprite alignment.
    for start, end, to in (
        (0x4E31, 0x4E53, {0x4C70: "check_pair"}),
        (0x4E53, 0x4EC7, {}),
    ):
        name = f"player_{start:x}"
        g = r.graph(name, (start,), ((start, end),), 1)
        e = Emitter(g)
        e.bind_wram()
        r.add(
            start,
            name,
            e.dag(start, exits=to, on_ret="goto npc_return;"),
            "s.rom1==0x4000 && s.sp>=STACK_BASE+16 && s.sp<=0xdffe",
        )
    r.parts.append("""
check_pair:
    if (s.sp>=STACK_BASE+16 && !(io[0xda]&15)) goto collision_start;
    goto finish;""")
    g = r.graph("advance", (0xD27,), ((0xD27, 0xD4B),))
    e = Emitter(g)
    e.loads[0xD32] = "w[0xfc5]"
    e.stores[0xD32] = "w[0xfc5]=$;"
    r.add(0xD27, "advance", e.dag(0xD27, exits={0xE36: "scroll"}))
    g = r.graph("scroll", (0xE36,), ((0xE36, 0xE56),))
    r.add(0xE36, "scroll", Emitter(g).dag(0xE36, exits={0xE56: "shift_sprites"}))
    g = r.graph("shift_sprites", (0xE56,), ((0xE56, 0xE64),), cuts=(0xE56,))
    path = g.path(0xE56, 0xE56, (0xE62,))
    assert [i.op for i in path] == [
        0x7E,
        0x90,
        0x22,
        0x2C,
        0x7E,
        0x91,
        0x77,
        0x3E,
        0x85,
        0x6F,
        0x1D,
        0x20,
    ]
    step = cost(path, (0xE62,))
    r.add(
        0xE56,
        "shift_sprites",
        f"""
    if ((s.hl&0xff0f)!=0xc104) goto finish;
    U count=get(s,3);
    U n=min(count ? count : 256u, (left-dt-1)/{step});
    if (!n) goto finish;
    #pragma unroll 1
    for (U j=0;j<n;++j) {{
        U base=0x100+lo(s.hl+16*j);
        w[base]-=get(s,0); w[base+2]-=get(s,1);
    }}
    s.a=lo(s.hl+16*n); s.hl=0xc100|s.a;
    count=lo(count-n); put(s,3,count);
    s.f=N|zflag(count)|((count&15)==15 ? H:0)|(s.a<14 ? C:0);
    ic+=n*{len(path)}; dt+=n*{step}-(count ? 0 : 4);
    if (!count) {{
        s.pc=0xe64;
        if (s.sp>=STACK_BASE+22 && s.sp<=0xdffe) goto step_return;
    }}
    goto finish;""",
    )

    g = r.graph("step_return", (0xE64,), ((0xE64, 0xE65),))
    r.parts.append(
        "step_return: {"
        + Emitter(g).dag(0xE64, on_ret="if(s.pc==0x5df) goto check_step; goto finish;")
        + "}"
    )
