"""Select superblocks, link proved successors and collapse verified idioms."""

from .commands import commands, note_exits, play_sound
from .emit import Emitter
from .extra import audio, input_rng, overworld, predef
from .frame import connections, frame, moving_tiles, overworld_loop, scripts
from .handler import continuation
from .isa import Graph, cost, decode, fetch
from .maps import maps, movement
from .notes import notes, pitch
from .stream import streams
from .tail import battle, clears, dex, divide, scale, scans, transitions
from .unpack import unpack
from .wait import glyph, input_waits, menu, text

# The two transfer routines borrow SP as a read cursor. Only link
# their epilogues if the saved SP can pop in the private stack window.
SAVED_SP = "(((io[0xbf]<<8)|io[0xc0])-STACK_BASE<=0xdffeu-STACK_BASE)"


class Regions:
    def __init__(self, rom: bytes):
        self.rom = rom
        self.graphs = {}
        self.entries = {}
        self.extra = []
        self.parts = []

    def graph(self, name, entries, spans, bank=0, cuts=()):
        g = Graph(self.rom, bank, entries, spans, cuts)
        self.graphs[name] = g
        return g

    def add(self, pc, label, body, guard=""):
        if pc in self.entries:
            raise ValueError(f"ambiguous dispatch at {pc:04x}")
        self.entries[pc] = (guard, label)
        self.parts.append(f"{label}: {{\n    {body}\n}}")

    def sprites(self):
        anchors = (0x4B0F, 0x4B21, 0x4B6C, 0x4BAD, 0x4BCB, 0x4BD1)
        g = self.graph("sprites", anchors, ((0x4B0F, 0x4BED),), 1, anchors)
        e = Emitter(g)
        b, test = e.block, e.test
        # D=C1 at slot entry. Only byte E is incremented, even on wrap.
        # The priority access uses D=C2. All are disjoint from the stack.
        for pc in (0x4B28, 0x4B2F, 0x4B4F, 0x4BD3, 0x4BD8):
            e.loads[pc] = "w[(s.bcde>>16)-0xc000]"
        for pc in (0x4BE5, 0x4BEB):
            e.stores[pc] = "w[(s.bcde>>16)-0xc000] = $;"
        for pc in (0x4B70, 0x4B77, 0x4B9B, 0x4BA2):
            e.loads[pc] = "__ldg(bus.v.rom+s.hl)"
        e.loads[0x4B7B] = "__ldg(bus.v.rom+word(s.bcde))"
        # All intervening reads are ROM, HRAM, d5cd or the disjoint
        # stack. Pack the four stores only on the aligned c3xx path.
        for j, pc in enumerate((0x4B71, 0x4B79, 0x4B98, 0x4BA4)):
            e.stores[pc] = f"pixel |= $ << {j * 8};"
        guard = "s.rom1 == 0x4000 && s.sp >= STACK_BASE+4 && s.sp <= 0xdffe"
        assert g[0x4B37].target == g[0x4B64].target == 0x4BD1
        xy = b(0x4BD1, 0x4BED)
        self.add(
            0x4BD1,
            "xy",
            f"""
    if (left <= {cost(g.path(0x4BD1, 0x4BED))} || (s.bcde>>24)!=0xc1) goto finish;
    {xy}
    s.pc = red_pop(s,bus.stack);
    goto finish;""",
            guard,
        )
        self.add(
            0x4B0F,
            "sprites",
            f"""
    if (left-dt <= 80) goto finish;
    {b(0x4B0F, 0x4B15)}
    if (!{test(0x4B13)}) {{
        {b(0x4B15, 0x4B18)}
        if ({test(0x4B17)}) {{
            s.pc = red_pop(s,bus.stack);
            if (s.pc==0x205e && s.sp>=STACK_BASE+16 && s.sp<=0xdff6) goto post_sprites;
        }} else {{
            {b(0x4B18, 0x4B1E)}
            s.pc = {g[0x4B1B].target};
        }}
        goto finish;
    }}
    {b(0x4B1E, 0x4B21)}
    s.pc = 0x4b21;
    goto slot;""",
            guard,
        )
        # Empty slots advance by 16 without touching OAM. Keep the last
        # slot for the normal exit through the variable-length clear.
        empty, retired = g.measure(0x4B21, 0x4B21, 0x4B2A, 0x4BB3)
        # Prove the two layouts and the four consecutive tile IDs. The
        # low bit is set only on the last tile, where BIT sees carry
        # cleared by the priority OR. No intermediate store can alias.
        for j in range(6):
            tiles = fetch(self.rom, (0x4080 + 4 * j, 1), 4)
            assert all(n == tiles[0] + i for i, n in enumerate(tiles))
        for flip in (0, 1):
            layout = fetch(self.rom, (0x4098 + 12 * flip, 1), 12)
            for j in range(4):
                assert tuple(layout[j * 3 : j * 3 + 3]) == (
                    j // 2 * 8,
                    ((j & 1) ^ flip) * 8,
                    flip * 32 + (0, 0, 2, 3)[j],
                )

        def batch(*arms):
            total = [
                g.measure(
                    0x4B6C,
                    0x4BAD if j == 3 else 0x4B6C,
                    *arms,
                    *((0x4B9E,) if j < 2 else ()),
                    *((0x4BA8,) if j < 3 else ()),
                )
                for j in range(4)
            ]
            dt, ic = map(sum, zip(*total, strict=True))
            assert dt <= 1320
            return f"dt+={dt}; ic+={ic};"

        self.add(
            0x4B21,
            "slot",
            f"""
    #pragma unroll 1
    while (s.a<240 && left-dt>{empty} && !w[0x100+s.a]) {{
        io[0x8f]=s.a; set_pair(s,1,0xc100+s.a); s.a+=16; s.f=N;
        ic+={retired}; dt+={empty};
    }}
    if (left-dt <= 600) goto finish;
    {b(0x4B21, 0x4B2D)}
    if ({test(0x4B2A)}) goto next_slot;
    {b(0x4B2D, 0x4B37)}
    if (!{test(0x4B35)}) {{
        {b(0x4B37, 0x4B3A)}
        {xy}
        s.sp += 2;
        {b(0x4B3A, 0x4B3C)}
        goto next_slot;
    }}
    {b(0x4B3C, 0x4B40)}
    if ({test(0x4B3E)}) {{
        {b(0x4B46, 0x4B48)}
    }} else {{
        {b(0x4B40, 0x4B46)}
    }}
    {b(0x4B48, 0x4B55)}
    {b(0x4B55, 0x4B64, custom=e.table(self.rom))}
    {b(0x4B64, 0x4B67)}
    {xy}
    s.sp += 2;
    {b(0x4B67, 0x4B6C)}
    s.pc = 0x4b6c;
    U dest=lo(s.bcde>>16);
    if (left-dt>1320 && !(dest&3)) {{
        U flip=s.hl==0x40a4, index=w[0x15cd]>>4, first=__ldg(bus.v.rom+word(s.bcde));
        if (index==11) {{ {batch()} }} else {{ {batch(0x4B88)} }}
        first+=index==11 ? 124 : 12*index;
        #pragma unroll
        for (U j=0;j<4;++j) {{
            U y=lo(io[0x92]+16+(j>>1)*8), x=lo(io[0x91]+8+((j&1)^flip)*8);
            U attr=flip*32 | (j<2 ? 0 : io[0x94]|j);
            *reinterpret_cast<U *>(w+0x300+lo(dest+4*j))=
                y|(x<<8)|(lo(first+j)<<16)|(attr<<24);
        }}
        s.hl+=12; s.a=io[0x90]=lo(dest+16); s.f=H;
        s.bcde=((0xc300|s.a)<<16)|(word(s.bcde)+4);
        red_push(s,bus.stack,word(s.bcde)); s.sp+=2;
        goto next_slot;
    }}
    goto tile;""",
            guard,
        )
        self.add(
            0x4B6C,
            "tile",
            f"""
    U dest = s.bcde>>16;
    if (left-dt <= 360 || (dest & 0xff03)!=0xc300 ||
        s.hl-0x4000 > 0x3ffd || word(s.bcde)-0x4000 > 0x3fff) goto finish;
    U pixel = 0;
    {b(0x4B6C, 0x4B8A)}
    if ({test(0x4B88)}) {{
        {b(0x4B8E, 0x4B96)}
    }} else {{
        {b(0x4B8A, 0x4B8E)}
    }}
    {b(0x4B96, 0x4BA0)}
    if (!{test(0x4B9E)}) {{
        {b(0x4BA0, 0x4BA3)}
    }}
    {b(0x4BA3, 0x4BAA)}
    *reinterpret_cast<U *>(w+(dest-0xc000)) = pixel;
    if ({test(0x4BA8)}) goto tile;
    {b(0x4BAA, 0x4BAD)}
    goto next_slot;""",
            guard,
        )
        self.add(
            0x4BAD,
            "next_slot",
            f"""
    s.pc = 0x4bad;
    if (left-dt <= 140) goto finish;
    {b(0x4BAD, 0x4BB6)}
    if ({test(0x4BB3)}) {{
        s.pc = {g[0x4BB3].target};
        goto slot;
    }}
    {b(0x4BB6, 0x4BC9)}
    if (!{test(0x4BC7)}) {{
        {b(0x4BC9, 0x4BCB)}
    }}
    s.pc = 0x4bcb;
    goto clear;""",
            guard,
        )
        body = g.path(0x4BCB, 0x4BCB)
        assert [i.op for i in body] == [0xBD, 0xC8, 0x70, 0x19, 0x18]
        e.emitted.update(i.key for i in body)
        step = cost(body)
        self.add(
            0x4BCB,
            "clear",
            f"""
    U start = lo(s.hl);
    if ((s.hl>>8)!=0xc3 || (s.bcde>>16)!=4 || (start&3) ||
        (s.a!=0x90 && s.a!=0xa0) || start>s.a) goto finish;
    U n = min((s.a-start)/4,(left-dt-1)/{step});
    #pragma unroll 1
    for (U j=0; j<n; ++j) w[0x300+start+4*j] = get(s,0);
    dt += n*{step}; ic += n*{len(body)};
    s.hl += 4*n;
    // CP A,L was unequal and ADD HL,4 has no carry here.
    if (n) s.f = 0;
    if (lo(s.hl)==s.a && left-dt > 24) {{
        s.f = Z|N;
        s.pc = red_pop(s,bus.stack);
        dt += 24; ic += 2;
    }}
    if (s.pc==0x205e && s.sp>=STACK_BASE+16 && s.sp<=0xdff6) goto post_sprites;
    goto finish;""",
            guard,
        )
        assert e.emitted == g.nodes.keys(), g.nodes.keys() - e.emitted

    def transfers(self):
        # SP is a source cursor, never assumed to be the real stack.
        # Aligned complete rows only. A failed guard keeps the first
        # unexecuted POP and all previously committed rows intact.
        for start, end, nbytes, dup in (
            (0x1D9E, 0x1DD9, 20, False),
            (0x1E21, 0x1E48, 8, True),
            (0x1E7D, 0x1EA8, 16, False),
        ):
            label = f"row_{start:x}"
            g = self.graph(label, (start,), ((start, end),), cuts=(start,))
            body = g.path(start, start, (end - 2,))
            step = cost(body, (end - 2,))
            dest = 2 * nbytes if dup else nbytes
            bg = start == 0x1D9E
            if bg:
                assert (step, len(body)) == (400, 56)
                shorter = g.path(start, start, (0x1DD3, end - 2))
                assert (cost(shorter, (0x1DD3, end - 2)), len(shorter)) == (400, 55)
            else:
                assert body[-3].op == 0x23
            # Validate the entire POP/INC/store train, not just its header.
            pair = (
                [0xD1, 0x73, 0x2C, 0x72, 0x2C]
                if not dup
                else [0xD1, 0x73, 0x2C, 0x73, 0x2C, 0x72, 0x2C, 0x72, 0x2C]
            )
            expected = (pair * (nbytes // 2))[:-1]
            assert [i.op for i in body[: len(expected)]] == expected
            rom_source = ""
            if not bg:
                rom_source = (
                    "else if (s.sp<0x8000 && !(s.rom1&16383) && s.rom1<=0xfc000 "
                    f"&& (s.sp&16383)<=16384-{nbytes}) src = bus.rom(s,s.sp);"
                )
            if bg:
                restore = f"if ({SAVED_SP}) goto bg_restore;"
            else:
                setup, stop, resume = (
                    (0x1E06, 0x1E5E, 0x204E) if dup else (0x1E62, 0x1EBE, 0x204B)
                )
                begin = self.graph(f"setup_{start:x}", (setup,), ((setup, start),))
                done = self.graph(f"restore_{start:x}", (end,), ((end, stop),))
                self.add(
                    setup,
                    f"setup_{start:x}",
                    Emitter(begin).dag(setup, exits={start: label}),
                )
                self.add(
                    end,
                    f"restore_{start:x}",
                    Emitter(done).dag(
                        end,
                        on_ret=f"""
                    if (s.pc=={resume} && s.sp>=STACK_BASE+16) goto call_{resume:x};
                    goto finish;""",
                    ),
                    SAVED_SP,
                )
                restore = f"if ({SAVED_SP}) goto restore_{start:x};"
            write = "dst[j] = value;"
            if dup:
                write = (
                    "dst[j*2] = __byte_perm(value,0,0x1100); "
                    "dst[j*2+1] = __byte_perm(value,0,0x3322);"
                )
            source = "value = reinterpret_cast<const U *>(src)[j];"
            if not bg:
                # ROM, WRAM and SRAM windows are aligned. The final aligned
                # word can straddle the end of the row but not its window.
                rom_source += f"""
        else if (s.sp-0xa000<=8192-{nbytes} && red_window(bus,s.sp))
            src=red_window(bus,s.sp);"""
                source = """
            const U *words=reinterpret_cast<const U *>(src-(s.sp&3));
            U next=(s.sp&3) ? words[j+1] : 0;
            value=__funnelshift_rc(words[j],next,8*(s.sp&3));"""
            self.add(
                start,
                label,
                f"""
    while (left-dt > {step} && !(({"s.sp|" if bg else ""}s.hl)&3) &&
           s.hl-0x8000 <= 8192-{dest} && lo(s.hl) <= 256-{dest}) {{
        const B *src;
        if (s.sp-0xc000 < 8192 && red_room(s.sp)>={nbytes}) src = bus.work(s.sp);
        {rom_source}
        else break;
        U *dst = reinterpret_cast<U *>(bus.ram+(s.hl-0x8000));
        U value;
        #pragma unroll
        for (U j=0; j<{nbytes // 4}; ++j) {{
            {source}
            {write}
        }}
        s.sp += {nbytes};
        U count = lo(get(s,0)-1);
        s.bcde = ((value >> 16)<<16) | (count<<8) | lo(s.bcde);
        {"s.a = lo(s.hl+32); s.f = lo(s.hl)>=224 ? C : 0;" if bg else ""}
        ic += {len(body)} {"- (lo(s.hl)<224)" if bg else ""};
        s.hl += {32 if bg else dest};
        s.f = (s.f&C) | N | zflag(count) | ((count&15)==15 ? H : 0);
        dt += {step} - (count ? 0 : 4);
        if (!count) {{
            s.pc = {end};
            {restore}
            break;
        }}
    }}
    goto finish;""",
            )

    def ordinary(self):
        for start, end, copy in ((0xB5, 0xBD, True), (0x36E2, 0x36E9, False)):
            label = "copy" if copy else "fill_bytes"
            g = self.graph(label, (start,), ((start, end),), cuts=(start,))
            path = g.path(start, start, (end - 2,))
            assert [i.op for i in path] == (
                [0x2A, 0x12, 0x13, 0xB, 0x79, 0xB0, 0x20]
                if copy
                else [0x7A, 0x22, 0xB, 0x78, 0xB1, 0x20]
            )
            step = cost(path, (end - 2,))
            source = (
                """
    const B *src;
    if (s.hl<0x8000 && s.rom1<=0xfc000 && !(s.rom1&16383)) {
        n = min(n,16384-(s.hl&16383));
        src = bus.rom(s,s.hl);
    } else {
        n = min(n,red_room(s.hl));
        src = red_window(bus,s.hl);
        if (!src) goto finish;
    }"""
                if copy
                else ""
            )
            self.add(
                start,
                label,
                f"""
    U dest = {"s.bcde>>16" if copy else "s.hl"};
    B *dst = red_window(bus,dest);
    if (!dst) goto finish;
    U count = word(s.bcde);
    U n = min(min((left-dt-1)/{step},count ? count : 65536u),red_room(dest));
    {source}
    if (!n) goto finish;
    // Ascending byte order is significant on a forward overlap.
    #pragma unroll 1
    for (U j=0; j<n; ++j) dst[j] = {"src[j]" if copy else "s.bcde>>24"};
    count = word(count-n);
    s.bcde = (s.bcde&0xffff0000u) | count;
    {"s.bcde += n<<16;" if copy else ""}
    s.hl += n;
    s.a = lo(count) | (count>>8); s.f = zflag(count);
    dt += n*{step} - (count ? 0 : 4);
    ic += n*{len(path)};
    if (!count) s.pc = {"s.pc==0xa06 ? 0xa0d : " if not copy else ""}{end};
    goto finish;""",
            )
        other = self.graph(
            "background_fill", (0xA06,), ((0xA06, 0xA0D),), cuts=(0xA06,)
        )
        path = other.path(0xA06, 0xA06, (0xA0B,))
        assert [i.op for i in path] == [0x7A, 0x22, 0xB, 0x79, 0xB0, 0x20]
        fill = self.graphs["fill_bytes"].path(0x36E2, 0x36E2, (0x36E7,))
        assert cost(path, (0xA0B,)) == cost(fill, (0x36E7,))
        self.entries[0xA06] = ("", "fill_bytes")
        g = self.graph("fill_setup", (0x36E0,), ((0x36E0, 0x36E2),))
        self.add(
            0x36E0,
            "fill_start",
            f"""
    if (left <= 20 || s.sp<STACK_BASE+2 || s.sp>0xe000) goto finish;
    {Emitter(g).block(0x36E0, 0x36E2)}
    s.pc = 0x36e2;
    goto fill_bytes;""",
        )

    def polls(self):
        for bank, start, end in ((0, 0x6B, 0x71), (15, 0x4110, 0x4115)):
            name = f"poll_{start:x}"
            g = self.graph(name, (start,), ((start, end),), bank, (start,))
            body = g.path(start, start, (end - 2,))
            assert body[0].raw == bytes.fromhex("f044") and body[2].op == 0x20
            assert body[1].op in (0xFE, 0xBD)
            rhs = "lo(s.hl)" if body[1].op == 0xBD else str(body[1].imm)
            step = cost(body, (end - 2,))
            self.add(
                start,
                name,
                f"""
    U cmp = {rhs};
    // Each comparison observes LY at the *start* of its iteration.
    // Stop at the first matching scanline, even across the 153 -> 0 wrap.
    U lines = cmp>=154 ? 154 : cmp>=s.ly ? cmp-s.ly : cmp+154-s.ly;
    if (!lines) goto finish;
    U n = min(left-1, lines*456-s.dot+{step}-1)/{step};
    if (!n) goto finish;
    U ly = s.ly+(s.dot+(n-1)*{step})/456;
    s.a = ly>=154 ? ly-154 : ly; alu(s,7,cmp);
    dt = n*{step}; ic = n*{len(body)};
    goto finish;""",
                "s.rom1 == 0x3c000" if bank else "",
            )

    def vblank(self):
        g = self.graph(
            "vblank",
            (0x40,),
            ((0x40, 0x43), (0x2024, 0x205E)),
            cuts=(0x2024, 0x2042, 0x2054),
        )
        e = Emitter(g)
        b = e.block
        guard = "s.sp >= STACK_BASE+16 && s.sp <= 0xe000"
        bg = self.graph("bg_setup", (0x1D57,), ((0x1D57, 0x1D9E),))
        restore = self.graph("bg_restore", (0x1DD9,), ((0x1DD9, 0x1DE1),))
        bg_done = """
    if (s.pc == 0x2042 && s.sp>=STACK_BASE+16 && s.sp<=0xe000) goto call_2042;
    goto finish;"""
        self.add(
            0x1D57,
            "bg_setup",
            Emitter(bg).dag(0x1D57, exits={0x1D9E: "row_1d9e"}, on_ret=bg_done),
            "s.sp>=STACK_BASE && s.sp<=0xdffe",
        )
        self.add(
            0x1DD9,
            "bg_restore",
            Emitter(restore).dag(0x1DD9, on_ret=bg_done),
            SAVED_SP,
        )
        self.add(
            0x40,
            "vector",
            f"""
    if (left<=16) goto finish;
    {b(0x40, 0x43)}
    s.pc = {g[0x40].target};
    goto vblank;""",
            guard,
        )
        self.add(
            0x2024,
            "vblank",
            f"""
    // WY affects the window counter sampled on a line transition.
    if (left-dt<=240 || s.dot+dt+240>=456) goto finish;
    {b(0x2024, 0x203B)}
    if (!{e.test(0x2039)}) {{
        {b(0x203B, 0x203F)}
    }}
    {b(0x203F, 0x2042)}
    s.pc = {g[0x203F].target};
    goto bg_setup;""",
            guard,
        )
        # Each optional transfer begins LDH / AND A / RET Z. Link
        # zero-length arms directly. Leave the call and real return PC
        # on the stack when falling back on an active transfer.
        for pc in range(0x2042, 0x2051, 3):
            target = g[pc].target
            assert target is not None
            test = self.graph(f"test_{target:x}", (target,), ((target, target + 4),))
            assert [i.op for i in test.nodes.values()] == [0xF0, 0xA7, 0xC8]
            active = "goto finish;"
            if pc == 0x2048:
                active = "goto setup_1e7d;"
            if pc == 0x204B:
                active = "goto setup_1e21;"
            if pc == 0x204E:
                move = self.graph("moving_tiles", (0x1EC2,), ((0x1EC2, 0x1ECA),))
                active = f"""
        if (left-dt<=80) goto finish;
        {Emitter(move).block(0x1EC2, 0x1ECA)}
        if (!(s.f&C)) {{s.pc=0x1eca; goto animate;}}
        """
            self.add(
                pc,
                f"call_{pc:x}",
                f"""
    if (left-dt<=60) goto finish;
    {b(pc, pc + 3)}
    {Emitter(test).block(target, target + 4)}
    if (s.a) {{
        s.pc = {target + 4};
        {active}
    }}
    s.sp += 2;
    s.pc = {pc + 3};
    goto call_{pc + 3:x};""",
                guard,
            )
        self.add(
            0x2051,
            "call_2051",
            f"""
    if (left-dt<=24) goto finish;
    {b(0x2051, 0x2054)}
    s.pc = {g[0x2051].target};
    goto dma;""",
            guard,
        )

        code = fetch(self.rom, (0x4BFB, 1), 10)
        assert code.hex() == "3ec3e0463e283d20fdc9"
        dma = []
        while sum(len(i.raw) for i in dma) < len(code):
            n = sum(len(i.raw) for i in dma)
            dma.append(decode(code[n:], (0xFF80 + n, -1)))
        self.extra.extend(dma)
        assert dma[4].target == dma[3].pc
        loops = dma[2].imm - 1
        ticks = cost(dma) + loops * (dma[3].cycles + dma[4].taken)
        assert ticks == 680
        checks = []
        for n, size, typ in ((0, 4, "U"), (4, 4, "U"), (8, 2, "uint16_t")):
            bits = int.from_bytes(code[n : n + size], "little")
            checks.append(
                f"*reinterpret_cast<const {typ} *>(io+{128 + n}) != 0x{bits:x}u"
            )
        self.add(
            0xFF80,
            "dma",
            f"""
    if (left-dt<={ticks} || {" || ".join(checks)}) goto finish;
    io[70] = {dma[0].imm};
    #pragma unroll 2
    for (U j=0;j<10;++j)
        reinterpret_cast<uint4 *>(bus.ram+OAM)[j] =
            reinterpret_cast<uint4 *>(w+0x300)[j];
    s.a = 0; s.f = (s.f&C)|Z|N;
    dt += {ticks}; ic += {len(dma) + 2 * loops};
    s.pc = red_pop(s,bus.stack);
    if (s.pc == 0x2054 && s.sp >= STACK_BASE+16) goto bank1;
    goto finish;""",
            "s.sp >= STACK_BASE+14 && s.sp <= 0xdffe",
        )
        assert g[0x2054].imm == 1 and g[0x2058].imm == 0x2000
        self.add(
            0x2054,
            "bank1",
            f"""
    if (left-dt<=60) goto finish;
    {b(0x2054, 0x205E)}
    s.pc = {g[0x205B].target};
    goto sprites;""",
            guard,
        )

    def generate(self):
        self.sprites()
        self.transfers()
        self.ordinary()
        self.polls()
        streams(self)
        self.vblank()
        text(self)
        glyph(self)

        predef(self)
        audio(self)
        notes(self)
        commands(self)
        play_sound(self)
        pitch(self)
        note_exits(self)
        overworld(self)
        input_rng(self)
        continuation(self)
        menu(self)
        maps(self)
        movement(self)
        unpack(self)
        frame(self)
        moving_tiles(self)
        overworld_loop(self)
        divide(self)
        scans(self)
        scripts(self)
        input_waits(self)
        clears(self)
        transitions(self)
        battle(self)
        scale(self)
        dex(self)
        connections(self)
