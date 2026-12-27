"""Link the common VBlank path, with a precise PC at every budget cut."""

from .emit import Emitter
from .isa import cost


def continuation(r):
    guard = "s.sp>=STACK_BASE+18 && s.sp<=0xdff6"

    # The saved register frame occupies ten bytes including the IRQ PC.
    # Every nested call either checks its own stack or returns here with
    # the entry SP restored. No pending interrupt can reach RETI.
    def add(a, end, name, to, bank=0):
        g = r.graph(name, (a,), ((a, end),), bank)
        r.add(a, name, Emitter(g).dag(a, exits=to), guard)

    add(0x205E, 0x2061, "post_sprites", {0x3E5C: "rng_guard"})
    r.parts.append("""
rng_guard:
    if (s.sp>=STACK_BASE+16) goto random_bytes;
    goto finish;""")
    add(0x2061, 0x2074, "frame_counters", {0x28CB: "fade"})
    fade = r.graph("fade", (0x28CB,), ((0x28CB, 0x28DC),))
    r.parts.append(
        "fade: {" + Emitter(fade).dag(0x28CB, on_ret="goto select_audio;") + "}"
    )
    add(
        0x2074,
        0x2094,
        "select_audio",
        {0x5103: "audio", 0x5177: "music3", 0x536E: "alarm"},
    )
    # Unlike Audio1/2, Audio3 is selected by default. An unrecognized
    # music bank must not execute the Audio3 body.
    r.parts.append("music3: if (s.rom1==31*16384) goto audio; goto finish;")
    alarm = r.graph("alarm", (0x536E,), ((0x536E, 0x5378),), 8)
    r.parts.append("alarm: {" + Emitter(alarm).dag(0x536E, on_ret="goto music2;") + "}")
    add(0x208C, 0x208F, "music2", {0x5879: "audio"})
    r.entries[0x208C] = (guard + " && s.rom1==8*16384", "music2")
    add(0x2083, 0x2085, "after_audio1", {0x2094: "after_audio"})
    add(0x208F, 0x2091, "after_audio2", {0x2094: "after_audio"})
    # Specialize Bankswitch for the TrackPlayTime callee. Return via the
    # real stack even if a WRAM write might alias a saved return address.
    enter = r.graphs["bankswitch"]
    leave = r.graphs["bank_return"]
    track = r.graph("track_time", (0x4DEE,), ((0x4DEE, 0x4E06),), 6)
    count = r.graph("ignore_counter", (0x4E36,), ((0x4E36, 0x4E46),), 6)
    g = r.graph("irq_tail", (0x2094,), ((0x2094, 0x20AF),))
    b = Emitter(g).block

    entry_cost = cost(g.path(0x2094, 0x209C)) + cost(enter.path(0x35D6, 0x35E4))
    leave_cost = cost(leave.path(0x35E4, 0x35EC))

    def body(graph, start, end):
        return Emitter(graph).block(start, end)

    r.add(
        0x2094,
        "after_audio",
        f"""
    if (left-dt<={entry_cost}) goto finish;
    {b(0x2094, 0x209C)}
    {body(enter, 0x35D6, 0x35E4)}
    s.pc=s.hl;
    goto track_time;""",
        guard,
    )
    r.add(
        0x4DEE,
        "track_time",
        Emitter(track).dag(0x4DEE, exits={0x4E36: "ignore_counter"}),
        "s.rom1==6*16384 && s.sp>=STACK_BASE+8 && s.sp<=0xdffe",
    )
    r.parts.append(
        "ignore_counter: {"
        + Emitter(count).dag(0x4E36, on_ret="goto time_continue;")
        + "}"
    )
    r.parts.append(
        "time_continue: {" + Emitter(track).dag(0x4DF1, on_ret="goto time_pop;") + "}"
    )
    r.parts.append(f"""
time_pop:
    if (s.pc!=0x35e4 || s.sp>0xdffc || left-dt<={leave_cost}) goto finish;
    {body(leave, 0x35E4, 0x35EC)}
    s.pc=red_pop(s,bus.stack);
    if (s.pc!=0x209c || s.sp>0xdff6) goto finish;
    goto check_input;""")
    r.add(
        0x209C,
        "check_input",
        f"""
    if (left-dt<=40) goto finish;
    {b(0x209C, 0x209F)}
    ++ic;
    if (s.f&Z) {{
        dt+={g[0x209F].taken};
        red_push(s,bus.stack,0x20a2);
        s.pc={g[0x209F].target};
        goto read_joypad;
    }}
    dt+={g[0x209F].cycles};
    s.pc=0x20a2;
    goto restore_irq;""",
        guard,
    )
    r.add(
        0x20A2,
        "restore_irq",
        f"""
    if (left-dt<={cost(g.path(0x20A2, 0x20AF))}) goto finish;
    {b(0x20A2, 0x20AF)}
    s.pc=red_pop(s,bus.stack);
    s.ime=1;
    if (s.pc==0x20b4 && s.sp<=0xdffe) goto wake;
    goto finish;""",
        guard,
    )
