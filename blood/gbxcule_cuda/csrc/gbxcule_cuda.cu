#include "gbxcule_cuda.h"
#include <cuda_runtime.h>
#include <algorithm>
#include <memory>
#include <new>

namespace {
using B = uint8_t;
using U = uint32_t;
using Wide = uint64_t;
using State = GbState;
constexpr U RAM = 16896, WRAM = 8192, OAM = 16384, IO = 16640;
constexpr U SERIAL = 1024, PACKED = 1440, SCREEN = 160 * 144, FRAME = 70224;
constexpr U Z = 128, N = 64, H = 32, C = 16;
constexpr U WORDS = sizeof(State) / 4;
struct Line {
    B lcdc, scx, scy, bgp, wx, wy, window, obp0, obp1;
};
static_assert(sizeof(Line) == 9 && sizeof(State) == 240 && RAM % 128 == 0);

struct Device {
    const B *rom, *boot;
    U banks, kind, has_rtc, cart_size, count;
    U *planes, *trapped;
    B *ram, *cart, *serial, *packed, *frame;
    Line *lines;
    float *out;
#ifdef GBXCULE_RL
    U *history = nullptr;
#endif
};

#define D __device__ __forceinline__
D U lo(U x) {
    return x & 255;
}
D U word(U x) {
    return x & 65535;
}
D U zflag(U x) {
    return x == 0 ? Z : 0;
}
D U relative(U pc, U d) {
    return word(pc + (d ^ 128) - 128);
}

// Preserve the flat wire format for capture, reset and readback. Only the
// fields used on the instruction path live across the loop in registers.
struct Hot {
    // A nonzero trial_sp marks a live loop check. The tag only filters
    // candidates. undo holds one additional RAM offset and its old byte.
    U tag = 0, trial_sp = 0, undo = 0;
    Wide instr_count, cycle_count;
    // Keep BC in the low half and DE in the high half. HL is also
    // used as an address, so keep that pair directly accessible.
    U pc, sp, a, f, bcde, hl, frame_cycle, div, dot, window, next_dot, rom0, rom1;
    U ie : 8, irq : 8, action : 8, boot : 1, ime : 1, ime_delay : 1, halted : 1;
    U tac : 8, tima : 8, tma : 8, delay : 8;
    U lcdc : 8, lyc : 8, wy : 8, ly : 8;
    U stat : 8, prev : 8, select : 8;
};

struct Planes {
    U *base;
    U stride;

    D U &at(U offset) const {
        return base[(offset / 4) * stride];
    }
    D Wide load64(U offset) const {
        return at(offset) | (Wide(at(offset + 4)) << 32);
    }
    D void store64(U offset, Wide x) const {
        at(offset) = U(x);
        at(offset + 4) = U(x >> 32);
    }

    template <bool store> D void hot(Hot &s) const {
        if constexpr (store) {
            store64(offsetof(State, instr_count), s.instr_count);
            store64(offsetof(State, cycle_count), s.cycle_count);
        } else {
            s.instr_count = load64(offsetof(State, instr_count));
            s.cycle_count = load64(offsetof(State, cycle_count));
        }
#define FIELD(name)                                                                                          \
    if constexpr (store)                                                                                     \
        at(offsetof(State, name)) = s.name;                                                                  \
    else                                                                                                     \
        s.name = at(offsetof(State, name))
        // clang-format off
        FIELD(pc); FIELD(sp); FIELD(a); FIELD(f);
        if constexpr (store) {
            at(offsetof(State, b)) = lo(s.bcde >> 8);
            at(offsetof(State, c)) = lo(s.bcde);
            at(offsetof(State, d)) = s.bcde >> 24;
            at(offsetof(State, e)) = lo(s.bcde >> 16);
            at(offsetof(State, h)) = s.hl >> 8;
            at(offsetof(State, l)) = lo(s.hl);
        } else {
            s.bcde = at(offsetof(State, c)) | (at(offsetof(State, b)) << 8) |
                     (at(offsetof(State, e)) << 16) | (at(offsetof(State, d)) << 24);
            s.hl = at(offsetof(State, l)) | (at(offsetof(State, h)) << 8);
        }
        FIELD(ime); FIELD(ime_delay); FIELD(halted); FIELD(frame_cycle);
        FIELD(ie); FIELD(irq); FIELD(select); FIELD(action);
        FIELD(div); FIELD(tac); FIELD(tima); FIELD(tma); FIELD(delay);
        FIELD(lcdc); FIELD(ly); FIELD(lyc); FIELD(wy); FIELD(stat); FIELD(prev); FIELD(dot);
        FIELD(window); FIELD(next_dot);
        FIELD(boot); FIELD(rom0); FIELD(rom1);
        // clang-format on
#undef FIELD
    }
};

D Line latch(const Hot &s, const B *ram) {
    return {B(s.lcdc), ram[IO + 67], ram[IO + 66], ram[IO + 71], ram[IO + 75],
            B(s.wy),   B(s.window),  ram[IO + 72], ram[IO + 73]};
}

D Wide rtc_tick(Planes cold, Wide now) {
    Wide elapsed = now - cold.load64(offsetof(State, last));
    cold.store64(offsetof(State, last), now);
    Wide live = cold.load64(offsetof(State, live));
    if (live & (Wide(64) << 32)) return live;
    Wide sub = cold.load64(offsetof(State, sub)) + elapsed;
    live &= 0xc1ff1f3fffULL;
    while (sub >= 4194304) {
        sub -= 4194304;
        U sec = live & 255, minute = (live >> 8) & 63, hour = (live >> 16) & 31;
        U days = (live >> 24) & 511, carry = (live >> 32) & 128;
        if (++sec >= 60) {
            sec = 0;
            if (++minute >= 60) {
                minute = 0;
                if (++hour >= 24) {
                    hour = 0;
                    if (++days >= 512) {
                        days = 0;
                        carry = 128;
                    }
                }
            }
        }
        live = sec | (minute << 8) | (hour << 16) | (Wide(days) << 24) | (Wide(carry) << 32);
    }
    cold.store64(offsetof(State, live), live);
    cold.store64(offsetof(State, sub), sub);
    return live;
}

D void mapper(Hot &s, Device v, Planes cold, U addr, U x) {
    if (!v.kind) return;
    bool mbc1 = v.kind == 1;
    if (addr < 0x2000) {
        cold.at(offsetof(State, enabled)) = (x & 15) == 10;
        return;
    }
    bool mbc5 = v.kind == 5;
    if (mbc5) {
        if (addr < 0x3000)
            cold.at(offsetof(State, lo)) = x;
        else if (addr < 0x4000)
            cold.at(offsetof(State, hi)) = x & 1;
        else if (addr < 0x6000)
            cold.at(offsetof(State, bank)) = x & 15;
        else
            return;
    } else if (addr < 0x4000)
        cold.at(offsetof(State, lo)) = max(1u, x & (mbc1 ? 31 : 127));
    else if (mbc1) {
        if (addr < 0x6000)
            cold.at(offsetof(State, hi)) = cold.at(offsetof(State, bank)) = x & 3;
        else
            cold.at(offsetof(State, mode)) = x & 1;
    } else if (addr < 0x6000) {
        U sel = x & 15;
        cold.at(offsetof(State, rtc_sel)) = sel;
        if (sel < 4) cold.at(offsetof(State, bank)) = sel;
    } else {
        if (!x) cold.at(offsetof(State, latched)) = 0;
        if (x == 1 && !cold.at(offsetof(State, latched))) {
            Wide live = v.has_rtc ? rtc_tick(cold, s.cycle_count) : cold.load64(offsetof(State, live));
            cold.store64(offsetof(State, snapshot), live);
            cold.at(offsetof(State, latched)) = 1;
        }
        return;
    }
    U high = (cold.at(offsetof(State, hi)) & 3) << 5;
    bool alt = mbc1 && cold.at(offsetof(State, mode));
    U low = cold.at(offsetof(State, lo));
    U bank = mbc1 ? high | (low & 31) : low & 127;
    s.rom0 = alt ? (high % v.banks) << 14 : 0;
    bank = mbc5 ? ((cold.at(offsetof(State, hi)) & 1) << 8) | (low & 255) : max(bank, 1u);
    s.rom1 = (bank % v.banks) << 14;
    cold.at(offsetof(State, ram_off)) =
        v.cart_size && (alt || !mbc1)
            ? ((cold.at(offsetof(State, bank)) & (mbc5 ? 15 : 3)) << 13) % v.cart_size
            : 0;
}

D U period(U tac) {
    return 16u << (((tac - 1) & 3) * 2);
}
D bool timer_input(const Hot &s) {
    return (s.tac & 4) && (s.div & (period(s.tac) >> 1));
}
D U edge(const Hot &s) {
    U p = period(s.tac);
    return (s.tac & 4) ? p - (s.div & (p - 1)) : 65536;
}
D void inc_timer(Hot &s) {
    s.tima = lo(s.tima + 1);
    if (!s.tima) s.delay = 4;
}
D void timer_tick(Hot &s, U dt) {
    if (!s.delay && (!(s.tac & 4) || dt < edge(s))) {
        s.div = word(s.div + dt);
        return;
    }
    while (dt) {
        U until = edge(s), part = min(until, dt);
        bool pending = s.delay != 0;
        if (pending) {
            part = min(part, s.delay);
            s.delay -= part;
        }
        s.div = word(s.div + part);
        dt -= part;
        if (part == until) inc_timer(s);
        if (pending && !s.delay) {
            s.tima = s.tma;
            s.irq |= 4;
        }
    }
}
D U conditions(const Hot &s, U mode) {
    return ((1u << mode) & 7) | ((s.ly == s.lyc) << 3);
}
D void status(Hot &s, U mode) {
    s.prev = conditions(s, mode);
    s.stat = (s.stat & 248) | ((s.prev & 8) >> 1) | mode;
    s.next_dot = mode == 2 ? 80 : mode == 3 ? 250 : 456;
}
D void tick(Hot &s, U dt, const B *ram, Line *lines) {
    timer_tick(s, dt);
    if (!(s.lcdc & 128)) {
        if (!s.next_dot) {
            s.ly = s.dot = s.window = 0;
            status(s, 0);
            s.prev = 0;
        }
        return;
    }
    s.dot += dt;
    if (s.dot < s.next_dot) return;
    // Long idle intervals are legal only with all STAT sources disabled.
    // A non-rendering environment can advance whole scanlines in one go.
    if (!lines && s.dot >= 912) {
        U end = s.ly + s.dot / 456;
        s.dot %= 456;
        if ((s.ly < 144 && end >= 144) || end >= 298) s.irq |= 1;
        if (end >= 154) {
            s.ly = end - 154;
            s.window = (s.lcdc & 32) && s.ly >= s.wy ? s.ly - s.wy : 0;
        } else {
            U first = max(s.ly, s.wy), last = min(end, 144u);
            if ((s.lcdc & 32) && first < last) s.window += last - first;
            s.ly = end;
        }
    }
    while (s.dot >= 456) {
        s.dot -= 456;
        if (s.ly < 144 && (s.lcdc & 32) && s.ly >= s.wy) ++s.window;
        if (++s.ly >= 154) s.ly = s.window = 0;
        // ABI v7 samples edges before publishing the instruction's final mode.
        if (conditions(s, s.ly >= 144) & ~s.prev & (s.stat >> 3)) s.irq |= 2;
        if (s.ly == 144) s.irq |= 1;
        if (lines && s.ly < 144) lines[s.ly] = latch(s, ram);
    }
    status(s, s.ly >= 144 ? 1 : s.dot < 80 ? 2 : s.dot < 250 ? 3 : 0);
}
D U until_vblank(const Hot &s) {
    return ((s.ly < 144 ? 144 : 298) - s.ly) * 456 - s.dot;
}
D U sleep_ticks(const Hot &s) {
    if (s.ie & s.irq & 31) return 4;
    U dt = min(FRAME - s.frame_cycle, edge(s));
    if (s.delay) dt = min(dt, s.delay);
    if (s.lcdc & 128) {
        U stop = s.next_dot ? s.next_dot : s.dot < 80 ? 80 : s.dot < 250 ? 250 : 456;
        dt = min(dt, (s.stat & 120) ? stop - s.dot : until_vblank(s));
    }
    return (dt + 3) & ~3u;
}
D void sync_io(const Hot &s, B *p) {
    p[4] = s.div >> 8;
    p[5] = s.tima;
    p[6] = s.tma;
    p[7] = s.tac;
    p[15] = s.irq;
    p[255] = s.ie;
    p[64] = s.lcdc;
    p[65] = s.stat;
    p[68] = s.ly;
    p[69] = s.lyc;
    p[74] = s.wy;
}
D U joyp(U action, U select) {
    if (action > 7) return 0xcf;
    U row = select == 16 ? 0x8210 : select == 32 ? 0x12840000 : 0;
    return 0xcf ^ ((row >> (action * 4)) & 15);
}

// Top of WRAM used for the live guest stack. The split is aligned to
// both the wide row accesses and the DMA copy chunks.
constexpr U STACK_BASE = 0xdf80, STACK_BYTES = 0xe000 - STACK_BASE;
static_assert(!(STACK_BYTES & 15) && STACK_BASE >= 0xd800);
template <bool live> struct Bus {
    Device v;
    B *ram, *cart, *serial;
    Planes cold;
    B *io = ram + IO, *stack = ram + WRAM + (STACK_BASE - 0xc000);

    // Caller proves a canonical C000..DFFF address. Never form an
    // out-of-object pointer, even for the alternate (unselected) span.
    D B *work(U a) const {
        return a >= STACK_BASE ? stack + (a - STACK_BASE) : ram + WRAM + (a - 0xc000);
    }

    // The repeat detector stores offsets in the flat ABI image. Its one
    // undo byte can be in either staged range.
    D U saved_byte(U pos) const {
        return pos >= IO ? io[pos - IO] : *work(0xc000 + (pos - WRAM));
    }
    D const B *rom(const Hot &s, U a) const {
        U base = live ? 0 : s.rom0;
        return v.rom + (a < 0x4000 ? base : s.rom1) + (a & 16383);
    }
    D U read(Hot &s, U a) const {
        a = word(a);
        if (a >= 0xc000 && a < 0xfe00) return *work(0xc000 | (a & 8191));
        if (a >= 0xff80 && a < 0xffff) return io[lo(a)];
        if (a < 0x8000) {
            if constexpr (!live) {
                if (a < 256 && s.boot) return __ldg(v.boot + a);
            }
            return __ldg(rom(s, a));
        }
        if (a < 0xa000) return ram[a & 8191];
        // Never extrapolate a loop that can observe time or device state.
        if constexpr (live) s.trial_sp = 0;
        if (a < 0xc000) {
            if (!cold.at(offsetof(State, enabled)) || !v.cart_size) return 255;
            U sel = cold.at(offsetof(State, rtc_sel));
            if (sel >= 8 && sel <= 12) {
                Wide bits = cold.at(offsetof(State, latched)) ? cold.load64(offsetof(State, snapshot))
                            : !live && v.has_rtc              ? rtc_tick(cold, s.cycle_count)
                                                              : cold.load64(offsetof(State, live));
                return lo(bits >> (8 * (sel - 8)));
            }
            return cart[cold.at(offsetof(State, ram_off)) + (a & 8191)];
        }
        switch (a) {
        case 0xff04:
            return s.div >> 8;
        case 0xff05:
            return s.tima;
        case 0xff06:
            return s.tma;
        case 0xff07:
            return s.tac;
        case 0xff0f:
            return s.irq;
        case 0xff40:
            return s.lcdc;
        case 0xff41:
            return s.stat;
        case 0xff44:
            return s.ly;
        case 0xff45:
            return s.lyc;
        case 0xff4a:
            return s.wy;
        case 0xffff:
            return s.ie;
        default:
            return (a >= 0xff00 ? io : ram + OAM)[lo(a)];
        }
    }
    // Fetch opcode and operands together within a ROM bank or ordinary
    // HRAM. At boundaries and on the rest of the bus, read only required
    // bytes because a cartridge read may advance the RTC.
    D U instruction(Hot &s) const {
        U pc = s.pc;
        s.pc = word(pc + 1);
        if (pc < 0x8000 && (pc & 16383) <= 16381 && (live || pc >= 256 || !s.boot)) {
            if constexpr (live) {
                // Only offsets 2 and 3 span words. The bank guard above
                // guarantees the second aligned load is in bounds.
                U offset = pc & 3;
                // Form the aligned bank offset in 32 bits before adding the ROM base.
                U addr = (pc < 0x4000 ? 0u : s.rom1) + (pc & 0x3ffcu);
                const U *words = reinterpret_cast<const U *>(v.rom + addr);
                U first = __ldg(words), second = offset >= 2 ? __ldg(words + 1) : 0;
                return __funnelshift_rc(first, second, offset * 8) & 0xffffff;
            }
            const B *p = rom(s, pc);
            return __ldg(p) | (__ldg(p + 1) << 8) | (__ldg(p + 2) << 16);
        }
        if constexpr (live) s.trial_sp = 0;
        if (pc >= 0xff80 && pc <= 0xfffc) {
            const B *p = io + lo(pc);
            return p[0] | (p[1] << 8) | (p[2] << 16);
        }
        U bits = 0, length = 1;
#pragma unroll 1
        for (U i = 0; i < length; ++i) {
            U op = read(s, pc + i);
            bits |= op << (8 * i);
            if (!i) {
                if ((op & 0xcf) == 1 || op == 8 || (op & 0xe7) == 0xc2 || (op & 0xe7) == 0xc4 || op == 0xc3 ||
                    op == 0xcd || op == 0xea || op == 0xfa)
                    length = 3;
                else if ((op & 0xc7) == 6 || (op & 0xc7) == 0xc6 || op == 0x18 || (op & 0xe7) == 0x20 ||
                         op == 0xcb || (op & 0xe7) == 0xe0)
                    length = 2;
            }
        }
        return bits;
    }
    D void write(Hot &s, U a, U x) const {
        a = word(a);
        x = lo(x);
        if constexpr (live) {
            // The eight bytes below SP are compared in full, as is the
            // MBC3 low bank. Elsewhere allow one changed plain RAM byte
            // provided it returns to its old value. Reject all device writes.
            if (s.trial_sp && !(a >= 0x2000 && a < 0x4000) && !(a >= s.trial_sp - 8 && a < s.trial_sp)) {
                U pos = a >= 0xc000 && a < 0xe000 ? WRAM + (a & 8191)
                        : a >= 0xff80 && a < 0xffff ? IO + lo(a)
                                                   : 0;
                if (!pos)
                    s.trial_sp = 0;
                else if (pos != word(s.undo)) {
                    U old = saved_byte(pos);
                    if (old != x) {
                        if (s.undo)
                            s.trial_sp = 0;
                        else
                            s.undo = pos | (old << 16);
                    }
                }
            }
        }
        if (a >= 0xc000 && a < 0xfe00) {
            *work(0xc000 | (a & 8191)) = x;
            return;
        }
        if (a >= 0xff80 && a < 0xffff) {
            io[lo(a)] = x;
            return;
        }
        if (a < 0x8000) {
            mapper(s, v, cold, a, x);
            return;
        }
        if (a < 0xa000) {
            ram[a & 8191] = x;
            return;
        }
        if (a < 0xc000) {
            if (!cold.at(offsetof(State, enabled)) || !v.cart_size) return;
            U sel = cold.at(offsetof(State, rtc_sel));
            if (sel >= 8 && sel <= 12) {
                Wide bits = !live && v.has_rtc ? rtc_tick(cold, s.cycle_count)
                                                : cold.load64(offsetof(State, live));
                U shift = 8 * (sel - 8);
                cold.store64(offsetof(State, live), (bits & ~(Wide(255) << shift)) | (Wide(x) << shift));
            } else
                cart[cold.at(offsetof(State, ram_off)) + (a & 8191)] = x;
            return;
        }
        switch (a) {
        case 0xff00:
            s.select = x & 48;
            io[0] = joyp(s.action, s.select);
            break;
        case 0xff02:
            io[2] = x;
            if ((x & 129) == 129) {
                U &len = cold.at(offsetof(State, serial_len));
                if (len < SERIAL)
                    serial[len++] = io[1];
                else
                    cold.at(offsetof(State, overflow)) = 1;
                io[2] &= 127;
                s.irq |= 8;
            }
            break;
        case 0xff04:
        case 0xff05:
        case 0xff06:
        case 0xff07: {
            bool old = timer_input(s);
            if (a == 0xff04) s.div = 0;
            if (a == 0xff05) s.tima = x;
            if (a == 0xff06) s.tma = x;
            if (a == 0xff07) s.tac = x & 7;
            if (old && !timer_input(s)) inc_timer(s);
            break;
        }
        case 0xff0f:
            s.irq = x & 31;
            break;
        case 0xffff:
            s.ie = x & 31;
            break;
        case 0xff40:
            s.lcdc = x;
            s.next_dot = 0;
            break;
        case 0xff41:
            s.stat = x;
            s.next_dot = 0;
            break;
        case 0xff45:
            s.lyc = x;
            s.next_dot = 0;
            break;
        case 0xff4a:
            s.wy = x;
            break;
        case 0xff50:
            if (x) s.boot = 0;
            break;
        case 0xff46: {
            io[70] = x;
            if (x == 255) sync_io(s, io);
            // Warp copies the unbanked backing buffer, including the boot page.
            const B *src = x == 0                  ? v.boot
                           : (x >= 128 && x < 160) ? ram + (x - 128) * 256
                           : x >= 254              ? (x == 255 ? io : ram + OAM)
                                                   : nullptr;
            // Both pages are aligned for uint4. Source and destination can
            // coincide (FE) but otherwise never overlap.
#pragma unroll 2
            for (U i = 0; i < 10; ++i) {
                // The last WRAM source page can straddle the split.
                const B *chunk = x >= 192 && x < 224 ? work(x * 256 + i * 16)
                                 : src ? src + i * 16 : nullptr;
                reinterpret_cast<uint4 *>(ram + OAM)[i] =
                    chunk ? *reinterpret_cast<const uint4 *>(chunk) : uint4{};
            }
            break;
        }
        default:
            (a >= 0xff00 ? io : ram + OAM)[lo(a)] = x;
        }
    }
};

// A backward JR can be a wait for an interrupt, even across calls and
// bank switches. Execute the proposed period normally, then compare the
// entire state that the code could observe. No ROM-specific PCs or bytes.
D U stack_word(const B *p) {
    return p[0] | (U(p[1]) << 8) | (U(p[2]) << 16) | (U(p[3]) << 24);
}
D U repeat_trip(Hot &s, const Bus<true> &bus) {
    U afhl = (s.a << 24) | (s.f << 16) | s.hl;
    U tag = afhl ^ s.bcde ^ s.pc ^ (s.sp << 16);
    U prev = s.tag;
    s.tag = tag;
    if (tag != prev || !s.ime || s.ime_delay || (s.ie & s.irq & 31) || !(s.lcdc & 128) ||
        (s.stat & 120) || (s.tac & 4) || s.delay || !s.next_dot || bus.v.lines ||
        s.pc >= 0x8000 || s.sp < 0xc008 || s.sp > 0xe000) {
        s.trial_sp = 0;
        return 0;
    }
    // The current branch still owes 12 ticks. Only probe if at least
    // 512 further ticks are available to amortize the snapshot.
    U left = min(FRAME - s.frame_cycle, until_vblank(s));
    if (left <= 524) {
        s.trial_sp = 0;
        return 0;
    }
    // The lane owns its hot planes until hot<true> writes them back.
    // Leave the original instruction count intact for scheduling feedback.
    Planes scratch = bus.cold;
    if (s.sp > STACK_BASE && s.sp < STACK_BASE + 8) {
        s.trial_sp = 0;
        return 0;
    }
    const B *p = bus.work(s.sp - 8);
    U a = stack_word(p), b = stack_word(p + 4);
    U low = scratch.at(offsetof(State, lo)), offset = scratch.at(offsetof(State, ram_off));
#define SAVED(field) scratch.at(offsetof(State, field))
    if (s.trial_sp == s.sp && SAVED(pc) == s.pc && SAVED(a) == afhl && SAVED(b) == s.bcde &&
        SAVED(c) == s.rom1 && SAVED(d) == low && SAVED(e) == offset && SAVED(h) == a &&
        SAVED(l) == b && SAVED(irq) == s.irq && (!s.undo || bus.saved_byte(word(s.undo)) == (s.undo >> 16))) {
        U dt = s.frame_cycle - SAVED(frame_cycle);
        U count = U(s.instr_count) - SAVED(sp);
        if (dt && count <= 192) {
            U trips = (left - 13) / dt;
            if (trips) {
                s.instr_count += trips * count;
                s.trial_sp = 0;
                return trips * dt;
            }
        }
    }
    SAVED(pc) = s.pc;
    SAVED(a) = afhl;
    SAVED(b) = s.bcde;
    SAVED(c) = s.rom1;
    SAVED(d) = low;
    SAVED(e) = offset;
    SAVED(h) = a;
    SAVED(l) = b;
    SAVED(irq) = s.irq;
    SAVED(frame_cycle) = s.frame_cycle;
    SAVED(sp) = U(s.instr_count);
#undef SAVED
    s.trial_sp = s.sp;
    s.undo = 0;
    return 0;
}

D U hl(const Hot &s) {
    return s.hl;
}
D U pair(const Hot &s, U id, bool af = false) {
    U p = id & 1 ? s.bcde >> 16 : word(s.bcde);
    U last = af ? (s.a << 8) | s.f : s.sp;
    return id < 2 ? p : id == 2 ? s.hl : last;
}
D void set_pair(Hot &s, U id, U v, bool af = false) {
    v = word(v);
    U shift = (id & 1) << 4;
    U merged = (s.bcde & ~(65535u << shift)) | (v << shift);
    s.bcde = id < 2 ? merged : s.bcde;
    s.hl = id == 2 ? v : s.hl;
    if (af) {
        s.a = id == 3 ? v >> 8 : s.a;
        s.f = id == 3 ? v & 240 : s.f;
    } else
        s.sp = id == 3 ? v : s.sp;
}
D bool condition(const Hot &s, U id) {
    return bool(s.f & (id < 2 ? Z : C)) == bool(id & 1);
}
D U get(const Hot &s, U reg) {
    // Encoding order B,C,D,E,H,L,(HL),A. Flip the low bit to select
    // the high byte first in each pair. Code 6 uses the bus instead.
    U src = reg < 4 ? s.bcde : s.hl | (s.a << 16);
    return lo(src >> (((reg ^ 1) & 3) * 8));
}
D U live_operand(const Hot &s, U reg) {
    // For LD and ALU sources, select one byte from C B E D | L H A 0.
    // A is a byte, so selector 7 supplies three zero extension bytes.
    // The low selector flips the pair order. Code 6 reads memory instead.
    U high = __byte_perm(s.hl, s.a, 0x5410);
    return __byte_perm(s.bcde, high, 0x7771 ^ reg);
}
D void put(Hot &s, U reg, U v) {
    U shift = ((reg ^ 1) & 3) * 8;
    U mask = ~(255u << shift);
    s.bcde = reg < 4 ? (s.bcde & mask) | (v << shift) : s.bcde;
    s.hl = (reg & 6) == 4 ? (s.hl & mask) | (v << shift) : s.hl;
    s.a = reg == 7 ? v : s.a;
}
D void alu(Hot &s, U op, U v) {
    U a = s.a;
    // Only ADC and SBC consume carry. CP shares the subtraction flags.
    U carry = (op & 5) == 1 ? (s.f & C) >> 4 : 0;
    bool subtract = op >= 2;
    U sum = subtract ? a - v - carry : a + v + carry;
    // OR is the union of the XOR and AND bits. Mask off one term for
    // AND and XOR so the logical operations share a straight-line path.
    U logical = (op == 4 ? 0u : (a ^ v)) | (op == 5 ? 0u : (a & v));
    U flags = (subtract ? N : 0) | (((a ^ v ^ sum) & 16) << 1) | ((sum & 256) >> 4);
    bool math = op < 4 || op == 7;
    U result = math ? lo(sum) : logical;
    s.f = zflag(result) | (math ? flags : op == 4 ? H : 0);
    s.a = op == 7 ? a : result;
}
D U rotate(Hot &s, U op, U v) {
    U old = (s.f >> 4) & 1, low = v & 1, high = v >> 7;
    U result = lo(op == 0   ? (v << 1) | high
                  : op == 1 ? (v >> 1) | (low << 7)
                  : op == 2 ? (v << 1) | old
                  : op == 3 ? (v >> 1) | (old << 7)
                  : op == 4 ? v << 1
                  : op == 5 ? (v >> 1) | (v & 128)
                  : op == 6 ? (v >> 4) | (v << 4)
                            : v >> 1);
    s.f = zflag(result) | ((op == 6 ? 0 : op & 1 ? low : high) << 4);
    return result;
}
D void misc(Hot &s, U op) {
    if (op < 4) {
        s.a = rotate(s, op, s.a);
        s.f &= C;
    } else if (op == 4) {
        bool sub = s.f & N, low = (s.f & H) || (!sub && (s.a & 15) > 9);
        bool high = (s.f & C) || (!sub && s.a > 0x99);
        U adj = (low ? 6 : 0) | (high ? 0x60 : 0);
        s.a = lo(sub ? s.a - adj : s.a + adj);
        s.f = zflag(s.a) | (s.f & N) | (high ? C : 0);
    } else if (op == 5) {
        s.a ^= 255;
        s.f |= N | H;
    } else if (op == 6)
        s.f = (s.f & Z) | C;
    else
        s.f = (s.f & Z) | ((s.f ^ C) & C);
}

// Funnel stores through a single IO/mapper decoder. PUSH writes high first,
// LD (a16),SP low first, including at the address-space wrap.
struct Store {
    U addr, data, count = 0, step = 1;
    D void byte(U a, U x) {
        addr = a;
        data = x;
        count = 1;
    }
    D void push(Hot &s, U x) {
        s.sp = word(s.sp - 2);
        addr = s.sp + 1;
        data = (x >> 8) | (x << 8);
        count = 2;
        step = ~0u;
    }
    template <bool live> D void commit(Hot &s, const Bus<live> &bus) {
#pragma unroll 1
        while (count) {
            bus.write(s, addr, data);
            --count;
            addr += step;
            data >>= 8;
        }
    }
};

// Stop strictly before the instruction which might trigger an event.
// A zero next_dot invalidates the cached LCD mode until the next tick.
D U budget(const Hot &s) {
    // These loops cannot HALT or enable interrupts. With IME clear, an
    // already pending IRQ stays pending and has no observable effect.
    if (s.delay || s.ime_delay || (s.ime && (s.ie & s.irq & 31))) return 0;
    U left = FRAME - s.frame_cycle;
    if (s.tac & 4) left = min(left, edge(s));
    if (s.lcdc & 128) {
        if (s.next_dot <= s.dot) return 0;
        left = min(left, s.next_dot - s.dot);
    }
    return left;
}

D void dec_flags(Hot &s, U result) {
    // Only taken iterations are folded, so Z is always clear.
    s.f = (s.f & C) | N | ((result & 15) == 15 ? H : 0);
}

// DEC r / JR NZ,-3 in HRAM. The last branch falls through, so leave
// that iteration (and every event crossing) to the interpreter.
D U countdown(Hot &s, U reg) {
    U left = budget(s);
    if (left <= 16) return 0;
    U v = get(s, reg), n = min(lo(v - 1), (left - 1) >> 4);
    if (!n) return 0;
    U result = lo(v - n);
    put(s, reg, result);
    dec_flags(s, result);
    s.instr_count += 2 * n - 1;
    --s.pc;
    return n * 16;
}

// After a taken JR NZ in immutable ROM, recognize two descending fills.
// Every destination must belong to a single plain, contiguous RAM region.
// Keep the final untaken trip scalar so flags and exit timing stay exact.
template <bool live> D U fill(Hot &s, const Bus<live> &bus, U off) {
    bool small = off == 0xfc;
    if ((!small && off != 0xf8) || s.pc < 256 || s.pc >= 0x8000 || (s.pc & 16383) + (256 - off) > 16384)
        return 0;
    const B *p = bus.rom(s, s.pc);
    U count, value;
    if (small) {
        // LD (HL-),A / DEC B / JR NZ
        if (__ldg(p) != 0x32 || __ldg(p + 1) != 0x05) return 0;
        count = lo(get(s, 0) - 1);
        value = s.a;
    } else {
        // LD A,d8 / LD (HL-),A / DEC BC / LD A,B / OR C / JR NZ
        if (__ldg(p) != 0x3e || __ldg(p + 2) != 0x32 || __ldg(p + 3) != 0x0b || __ldg(p + 4) != 0x78 ||
            __ldg(p + 5) != 0xb1)
            return 0;
        count = word(pair(s, 0) - 1);
        value = __ldg(p + 1);
    }
    // The caller hasn't retired the initial taken JR (12 cycles) yet.
    U left = budget(s);
    if (left <= 12) return 0;
    count = min(count, small ? (left - 13) / 24 : (left - 13) / 44);
    U addr = hl(s), at, room;
    if (addr >= 0x8000 && addr < 0xa000) {
        at = addr & 8191;
        room = at + 1;
    } else if (addr >= 0xc000 && addr < 0xfe00) {
        at = WRAM + (addr & 8191);
        room = (addr & 8191) + 1;
    } else if (addr >= 0xfe00 && addr < 0xff00) {
        at = OAM + lo(addr);
        room = lo(addr) + 1;
    } else if (addr >= 0xff80 && addr < 0xffff) {
        at = IO + lo(addr);
        room = addr - 0xff80 + 1;
    } else
        return 0;
    count = min(count, room);
    if (!count) return 0;
    // Stores within this region are independent. Use aligned vector stores
    // for the interior, and preserve bytes outside the two partial vectors.
    U first = at + 1 - count, end = at + 1;
    while (first < end && (first & 15)) bus.ram[first++] = value;
    U x = value * 0x01010101u;
#pragma unroll 1
    while (first + 16 <= end) {
        *reinterpret_cast<uint4 *>(bus.ram + first) = {x, x, x, x};
        first += 16;
    }
    while (first < end) bus.ram[first++] = value;
    set_pair(s, 2, addr - count);
    if (small) {
        put(s, 0, lo(get(s, 0) - count));
        dec_flags(s, get(s, 0));
        s.instr_count += 3 * count;
        return 24 * count;
    }
    set_pair(s, 0, pair(s, 0) - count);
    s.a = get(s, 0) | get(s, 1);
    s.f = 0;
    s.instr_count += 6 * count;
    return 44 * count;
}

// LDH A,(LY) / CP d8 or LDH A,(STAT) / AND d8, then JR NZ,-6.
// LY and STAT are stable until the next LCD boundary.
template <bool live> D U lcd_poll(Hot &s, const Bus<live> &bus, U port) {
    if (s.pc < 258 || s.pc >= 0x8000 || (s.pc & 16383) < 2 || (s.pc & 16383) > 16380 || !s.next_dot) return 0;
    const B *p = bus.rom(s, s.pc);
    if (__ldg(p) != (port == 68 ? 0xfe : 0xe6) || __ldg(p + 2) != 0x20 || __ldg(p + 3) != 0xfa) return 0;
    U x = __ldg(p + 1);
    if (port == 68 ? s.a == x : !(s.a & x)) return 0;
    U left = budget(s);
    if (left <= 32) return 0;
    U trips = (left - 1) / 32;
    alu(s, port == 68 ? 7 : 4, x);
    s.instr_count += 3 * trips - 1;
    s.pc -= 2;
    return 32 * trips;
}

// With STAT sources off, plain RAM reads can span complete scanlines.
// Stop before the first timer edge, VBlank or frame boundary.
D U poll_window(const Hot &s) {
    U wait = FRAME - s.frame_cycle;
    if (s.lcdc & 128) wait = min(wait, until_vblank(s));
    if (s.tac & 4) wait = min(wait, edge(s));
    return wait;
}

// Skip complete, side-effect-free HRAM polling trips only. A trip that
// could retire an interrupt, timer edge or frame is decoded normally.
template <bool live> D U poll(Hot &s, const Bus<live> &bus, U port) {
    if (port == 68 || port == 65) return lcd_poll(s, bus, port);
    if (port < 128 || port == 255 || s.pc < 258 || s.pc >= 0x8000 || (s.pc & 16383) < 2 ||
        (s.pc & 16383) > 16381 || (s.stat & 120) || s.delay || s.ime_delay || (s.ie & s.irq & 31))
        return 0;
    const B *p = bus.rom(s, s.pc);
    U test = __ldg(p), branch = __ldg(p + 1);
    if ((test != 0xa7 && test != 0xb7) || (branch != 0x20 && branch != 0x28) || __ldg(p + 2) != 0xfb ||
        (s.a == 0) != (branch == 0x28))
        return 0;
    U trips = (poll_window(s) - 1) / 28;
    if (!trips) return 0;
    s.f = zflag(s.a) | (test == 0xa7 ? H : 0);
    s.instr_count += 3 * trips - 1;
    s.pc -= 2;
    return 28 * trips;
}

// LD HL,d16 / XOR A / (OR (HL) or INC HL)... / JR NZ back.
// A trip reinitializes A and HL. The only reads are from plain WRAM,
// which is stable until an interrupt. The taken JR still costs 12 ticks.
template <bool live> D U wram_poll(Hot &s, const Bus<live> &bus, U off) {
    // Six fixed bytes and one to sixteen one-byte operations. Require
    // the entire loop, including the taken branch, in one immutable bank.
    U length = 256 - off;
    if (length < 7 || length > 22 || s.pc < 256 || s.pc >= 0x8000 || (s.pc & 16383) + length > 16384 ||
        (s.stat & 120) || s.delay || s.ime_delay || (s.ie & s.irq & 31))
        return 0;
    const B *p = bus.rom(s, s.pc);
    if (__ldg(p) != 0x21 || __ldg(p + 3) != 0xaf) return 0;
    U n = length - 6, cost = 28 + n * 8;
    U left = poll_window(s);
    if (left <= 12 + cost) return 0;
    U addr = __ldg(p + 1) | (__ldg(p + 2) << 8), value = 0;
    if (addr < 0xc000 || addr + n > 0xe000) return 0;
#pragma unroll 1
    for (U i = 0; i < n; ++i) {
        U op = __ldg(p + 4 + i);
        if (op == 0xb6)
            value |= *bus.work(0xc000 | (addr & 8191));
        else if (op == 0x23)
            ++addr;
        else
            return 0;
    }
    // The caller can jump straight to JR NZ with arbitrary A and F.
    // Recompute the OR instead of assuming the body ran. A nonzero OR
    // clears all flags and any trailing INC HL leaves them unchanged.
    if (!value) return 0;
    U trips = (left - 13) / cost;
    set_pair(s, 2, addr);
    s.a = value;
    s.f = 0;
    s.instr_count += trips * (3 + n);
    return trips * cost;
}

// Like Blood's repeat_arithmetic, fold a straight-line INC/DEC/ADD/SUB
// loop. Packed byte deltas avoid a dynamically indexed local register file.
// Leave a complete trip before the next event to publish the final flags.
template <bool live> D U arithmetic(Hot &s, const Bus<live> &bus, U off) {
    if (off < 238 || off >= 254 || s.pc < 256 || s.pc >= 0x8000 || (s.lcdc & 128) || (s.tac & 4) || s.delay ||
        s.ime_delay || (s.ie & s.irq & 31))
        return 0;
    U len = 254 - off, cost = 4 * len + 12;
    U budget = FRAME - s.frame_cycle;
    if ((s.pc & 16383) + len + 2 > 16384 || budget <= 12 + 2 * cost) return 0;
    const B *p = bus.rom(s, s.pc);
    Wide delta = 0, weight = 0;
    U inc = 0;
#pragma unroll 1
    for (U i = 0; i < len; ++i) {
        U op = __ldg(p + i);
        if (op < 64 && (op & 6) == 4 && (op >> 3) != 6) {
            U shift = op & 56;
            U change = (op & 1) ? ~0u : 1;
            if (shift == 56)
                inc += change;
            else {
                U byte = lo((delta >> shift) + change);
                delta = (delta & ~(Wide(255) << shift)) | (Wide(byte) << shift);
            }
        } else if ((op & 0xe8) == 0x80 && (op & 7) < 6) {
            U reg = op & 7, shift = 8 * reg;
            U v = get(s, reg) + lo(delta >> shift);
            inc += op & 16 ? -v : v;
            U byte = lo((weight >> shift) + ((op & 16) ? ~0u : 1));
            weight = (weight & ~(Wide(255) << shift)) | (Wide(byte) << shift);
        } else
            return 0;
    }
    U n = (budget - 13) / cost - 1;
    U slope = 0;
#pragma unroll
    for (U i = 0; i < 6; ++i) {
        U d = lo(delta >> (8 * i));
        slope += d * lo(weight >> (8 * i));
        put(s, i, lo(get(s, i) + n * d));
    }
    s.a = lo(s.a + n * inc + ((n * (n - 1)) >> 1) * slope);
    s.instr_count += n * (len + 1);
    return n * cost;
}

// Route data loads through one copy of the bus decoder. Fetch both
// stack bytes in order, and never read memory on HALT or an untaken RET.
// In the generic emulator even a discarded read can advance the RTC.
D U pre_read(Hot &s, const Bus<true> &bus, U op, U imm) {
    U addr, count = 1;
    if ((op >= 0x40 && op < 0xc0 && (op & 7) == 6 && op != 0x76) ||
        (op & 0xfe) == 0x34 || (op == 0xcb && (imm & 7) == 6))
        addr = hl(s);
    else if ((op & 0xcf) == 0x0a) {
        U p = op >> 4;
        addr = p < 2 ? pair(s, p) : hl(s);
    } else if ((op & 0xcf) == 0xc1 || (op & 0xef) == 0xc9 ||
               ((op & 0xe7) == 0xc0 && condition(s, (op >> 3) & 3))) {
        addr = s.sp;
        count = 2;
    } else if (op == 0xf0 || op == 0xf2 || op == 0xfa)
        addr = op == 0xfa ? imm : 0xff00 + (op == 0xf0 ? lo(imm) : get(s, 1));
    else
        return 0;
    U data = 0;
#pragma unroll 1
    for (U i = 0; i < count; ++i) data |= bus.read(s, addr + i) << (i * 8);
    return data;
}

// SM83 x/y/z decode. Read operands only when the instruction calls for
// them, since banked reads can themselves materialize the emulated RTC.
template <bool live> D U execute(Hot &s, const Bus<live> &bus, U op, U imm, Store &store) {
    // The opcode fetch advanced PC by one. Only consume the operand
    // bytes required by this encoding.
    auto byte = [&]() {
        s.pc = word(s.pc + 1);
        return lo(imm);
    };
    auto half = [&]() {
        s.pc = word(s.pc + 2);
        return imm;
    };
    U y = (op >> 3) & 7, z = op & 7, p = y >> 1, q = y & 1;
    U data = 0;
    if constexpr (live) data = pre_read(s, bus, op, imm);
    auto read = [&](U addr) {
        if constexpr (live) return data;
        return bus.read(s, addr);
    };
    if (op >= 0x40 && op < 0xc0) {
        if (op == 0x76) {
            if constexpr (live) s.trial_sp = 0;
            s.halted = 1;
            return 4;
        }
        U v = z == 6 ? read(hl(s)) : (live ? live_operand(s, z) : get(s, z));
        if (op >= 128)
            alu(s, y, v);
        else if (y == 6)
            store.byte(hl(s), v);
        else
            put(s, y, v);
        return z == 6 || (op < 128 && y == 6) ? 8 : 4;
    }
    if (op < 64) {
        switch (z) {
        case 0: {
            if (y == 0) return 4;
            if (y == 1) {
                store = {half(), s.sp, 2, 1};
                return 20;
            }
            if (y == 2) return 0; // STOP traps in ABI v7
            U off = byte();
            if (y != 3 && !condition(s, y & 3)) return 8;
            s.pc = relative(s.pc, off);
            U extra = 0;
            if (y == 4) {
                if constexpr (!live) extra = fill(s, bus, off);
                if (!extra) extra = wram_poll(s, bus, off);
            } else if (y == 3)
                extra = arithmetic(s, bus, off);
            if constexpr (live) {
                if (extra)
                    s.trial_sp = 0;
                else if (off & 128)
                    extra = repeat_trip(s, bus);
            }
            return 12 + extra;
        }
        case 1: {
            if (!q) {
                set_pair(s, p, half());
                return 12;
            }
            U h = hl(s), v = pair(s, p), sum = h + v;
            s.f = (s.f & Z) | (sum > 65535 ? C : 0) | (((h ^ v ^ sum) & 4096) >> 7);
            set_pair(s, 2, sum);
            return 8;
        }
        case 2: {
            U addr = p < 2 ? pair(s, p) : hl(s);
            if (q)
                s.a = read(addr);
            else
                store.byte(addr, s.a);
            if (p >= 2) set_pair(s, 2, p == 2 ? addr + 1 : addr - 1);
            return 8;
        }
        case 3:
            set_pair(s, p, pair(s, p) + (q ? ~0u : 1));
            return 8;
        case 4:
        case 5:
        case 6: {
            if (z == 5 && y != 6 && s.pc >= 0xff81 && s.pc <= 0xfffd && imm == 0xfd20) {
                U dt = countdown(s, y);
                if (dt) return dt;
            }
            U value;
            if (z == 6)
                value = byte();
            else {
                U v = y == 6 ? read(hl(s)) : get(s, y);
                value = lo(z == 5 ? v - 1 : v + 1);
                s.f = (s.f & C) | (z == 5 ? N : 0) | (((v ^ value) & 16) << 1) | zflag(value);
            }
            if (y == 6)
                store.byte(hl(s), value);
            else
                put(s, y, value);
            return y == 6 ? 12 : z == 6 ? 8 : 4;
        }
        default:
            misc(s, y);
            return 4;
        }
    }
    if ((z == 0 && y < 4) || (z == 1 && (!q || p < 2))) {
        if (!z && !condition(s, y)) return 8;
        U v = read(s.sp);
        if constexpr (!live) v |= bus.read(s, s.sp + 1) << 8;
        s.sp = word(s.sp + 2);
        if (z && !q) {
            set_pair(s, p, v, true);
            return 12;
        }
        s.pc = v;
        if (op == 0xd9) {
            if constexpr (live) s.trial_sp = 0;
            s.ime = 1;
        }
        return z ? 16 : 20;
    }
    if (op == 0xc3 || (z == 2 && y < 4) || (z == 4 && y < 4) || op == 0xcd) {
        U target = half();
        if (op != 0xc3 && op != 0xcd && !condition(s, y)) return 12;
        bool call = z >= 4;
        if (call) store.push(s, s.pc);
        s.pc = target;
        return call ? 24 : 16;
    }
    if ((z == 0 && !q) || z == 2) {
        U addr = z == 0 ? 0xff00 + byte() : q ? half() : 0xff00 + get(s, 1);
        if (p == 2)
            store.byte(addr, s.a);
        else {
            s.a = read(addr);
            if constexpr (!live) {
                if (op == 0xf0) {
                    U skipped = poll(s, bus, lo(addr));
                    if (skipped) return skipped;
                }
            }
        }
        return !z ? 12 : q ? 16 : 8;
    }
    switch (z) {
    case 0: {
        U off = byte(), carries = s.sp ^ off ^ (s.sp + off);
        s.f = ((carries & 16) << 1) | ((carries & 256) >> 4);
        U result = relative(s.sp, off);
        if (y == 5) {
            s.sp = result;
            return 16;
        }
        set_pair(s, 2, result);
        return 12;
    }
    case 1:
        if (p == 2) {
            s.pc = hl(s);
            return 4;
        }
        s.sp = hl(s);
        return 8;
    case 3: {
        if (y == 6 || y == 7) {
            if constexpr (live) s.trial_sp = 0;
            s.ime = y == 7;
            s.ime_delay = 0;
            return 4;
        }
        if (y != 1) return 0;
        U cb = byte(), reg = cb & 7, bit = (cb >> 3) & 7;
        U v = reg == 6 ? read(hl(s)) : get(s, reg);
        if (cb < 64)
            v = rotate(s, bit, v);
        else if (cb < 128) {
            s.f = (s.f & C) | H | zflag(v & (1u << bit));
            return reg == 6 ? 12 : 8;
        } else
            v = cb < 192 ? v & ~(1u << bit) : v | (1u << bit);
        if (reg == 6)
            store.byte(hl(s), v);
        else
            put(s, reg, v);
        return reg == 6 ? 16 : 8;
    }
    case 5:
        if (q) return 0;
        store.push(s, pair(s, p, true));
        return 16;
    case 6:
        alu(s, y, byte());
        return 8;
    case 7:
        store.push(s, s.pc);
        s.pc = y << 3;
        return 16;
    default:
        return 0;
    }
}

D float norm(U x) {
    return float(lo(x)) / 255.0f;
}
D void observe(const Hot &s, const B *w, float *out, GbSchedule plan) {
    if (plan.observe) {
        out[0] = float(s.pc) / 65535.f;
        out[1] = float(s.sp) / 65535.f;
        out[2] = norm(s.a);
        out[3] = norm(s.f & 240);
        out[4] = norm(get(s, 0));
        out[5] = norm(get(s, 1));
        out[6] = norm(get(s, 2));
        out[7] = norm(get(s, 3));
        out[8] = norm(get(s, 4));
        out[9] = norm(get(s, 5));
#pragma unroll
        for (int j = 0; j < 16; ++j) out[j + 10] = norm(w[j]);
        out[26] = norm(w[0] ^ w[1]);
        out[27] = norm(w[2] + w[3] * 5);
        out[28] = norm(w[4] ^ s.a);
        out[29] = norm(w[5] + get(s, 0));
        out[30] = norm(w[6] ^ get(s, 1));
        out[31] = norm(w[7] + get(s, 2));
    }
    if (plan.reward) out[32] = norm((w[0] + w[1] * 3) ^ s.a);
}

#if GBXCULE_STATIC_RECOMPILER && defined(GBXCULE_RL)
#include "sm83_red_compiled.cuh"
#endif

#if GBXCULE_SM83_PROFILE
// Diagnostic builds only. Keep the two ROM windows distinct even when
// ROMX maps bank zero. Rows are scalar samples, clocks, then compiled
// samples and clocks. Read only after a complete, synchronized trace.
__device__ unsigned long long red_samples[4][0x110000];
#endif

#if GBXCULE_SM83_WARPS
// Diagnostic launches only. Read after each decision, with no concurrent
// launches. Slot order is physical, id is the logical environment index.
struct WarpSample {
    Wide start, end;
    U sm, warp, id, scalar, prefixes, sleeps;
};
__device__ WarpSample red_warps[65536];
D Wide timestamp_ns() {
    Wide time;
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(time));
    return time;
}
#endif

template <bool live = false, bool compiled = false>
__global__ void emulate(Device v, const B *actions, GbSchedule plan, const U *order, U lanes = 32) {
    U id = blockIdx.x * blockDim.x + threadIdx.x;
    if constexpr (live) {
        U lane = id & 31;
#if GBXCULE_STATIC_RECOMPILER && defined(GBXCULE_RL)
        if constexpr (compiled) {
            // Sample the same 32 adjacent pairs in every full warp before
            // masking. Stable sorting leaves long runs of nearby logical
            // IDs when many machines share a key. Use narrower warps then
            // to limit the cost of an occasional divergent lane. All warps
            // read only the immutable permutation, so they agree on stride.
            if (order && v.count >= 64) {
                U j = lane * (v.count >> 5);
                U nearby = __ballot_sync(0xffffffff, order[j + 1] - order[j] < (v.count >> 6));
                if (__popc(nearby) < 16) lanes = min(16u, (v.count + 2047) / 2048);
            }
        }
#endif
        if (lane >= lanes) return;
        id = (id >> 5) * lanes + lane;
    }
    if (id >= v.count) return;
    if constexpr (live) {
        if (order) id = order[id];
        // The live bridge validates a post-boot MBC3 image with no RTC.
        // Make this visible to the compiler inside the instruction loop.
        v.kind = 3;
        v.has_rtc = 0;
        v.cart_size = 32768;
    }
#if GBXCULE_SM83_WARPS
    U scalar = 0, prefixes = 0, sleeps = 0;
    Wide start = timestamp_ns();
#endif
    Hot s;
    Planes cold{v.planes + id, v.count};
    cold.hot<false>(s);
    if constexpr (live) {
        s.boot = 0;
        s.rom0 = 0;
    }
    Bus<live> bus{v, v.ram + size_t(id) * RAM, v.cart_size ? v.cart + size_t(id) * v.cart_size : nullptr,
            v.serial + size_t(id) * SERIAL, cold};
    // Stage the guest stack and FF00..FFFF once per decision. CUDA
    // interleaves thread-local words across lanes, so repeated accesses
    // to the same port or HRAM slot no longer stride by the full image.
    // Only live launches without a scanline recorder use this path.
    uint4 page[16], stack[STACK_BYTES / 16];
    if constexpr (compiled) {
        bus.io = reinterpret_cast<B *>(page);
        bus.stack = reinterpret_cast<B *>(stack);
#pragma unroll 4
        for (U j = 0; j < STACK_BYTES / 16; ++j)
            stack[j] = reinterpret_cast<const uint4 *>(bus.ram + OAM - STACK_BYTES)[j];
#pragma unroll 2
        for (U j = 0; j < 16; ++j)
            page[j] = reinterpret_cast<const uint4 *>(bus.ram + IO)[j];
    }
    Line *lines = id == 0 && plan.bg ? v.lines : nullptr;
    s.action = plan.release ? actions[live ? id : order[id]] : 0;
#if GBXCULE_SM83_PROFILE
    U phase = ((blockIdx.x * blockDim.x + threadIdx.x) >> 5) * 2753;
#endif
    U done = 0, halts = 0;
    if (cold.at(offsetof(State, trap))) done = plan.frames;
    // A frame boundary may cut across unrelated instructions. Resume a
    // live warp together at the VBlank vector instead, after retiring the
    // interrupt and any simultaneous frame boundary. Synchronization is
    // only a scheduling hint: partial warps, traps and machines that never
    // take VBlank need not visit the same number of interrupt handlers.
    while (done < plan.frames) {
        if constexpr (live) __syncwarp(__activemask());
        for (;;) {
            U on = s.lcdc & 128, was_halted = s.halted, op = 0, cycles = 0;
#if GBXCULE_SM83_PROFILE
            U offset = s.pc < 0x4000 ? s.pc : s.pc < 0x8000 ? s.rom1 + s.pc : 0x100000 + s.pc;
            U begin = clock();
#endif
#if GBXCULE_STATIC_RECOMPILER && defined(GBXCULE_RL)
            if constexpr (compiled) {
                // With no action change or host observation, a prefix may
                // straddle one accounting boundary. Its strict LCD deadline
                // caps it at less than FRAME. Retirement below counts the wrap.
                if (!was_halted && red_candidate(s.pc)) {
                    cycles = red_step(s, bus, done + 1 < plan.frames && done + 1 != plan.release);
                    halts += s.halted != 0;
                    // The tag alone is just a filter. Preserve it across calls
                    // so a scalar wait can still start a trial on its next JR.
                    if (cycles && s.trial_sp) s.trial_sp = s.tag = 0;
                }
            }
#endif
#if GBXCULE_SM83_PROFILE
            U row = cycles ? 2 : 0;
#endif
#if GBXCULE_SM83_WARPS
            if constexpr (compiled) {
                scalar += !was_halted && !cycles;
                prefixes += cycles != 0;
                sleeps += was_halted;
            }
#endif
            if (was_halted)
                cycles = sleep_ticks(s);
            else if (!cycles) {
                U code = bus.instruction(s);
                op = lo(code);
                if constexpr (live) halts += op == 0x76;
                Store store;
                cycles = execute(s, bus, op, code >> 8, store);
                if (!cycles) {
                    s.pc = word(s.pc - 1);
                    done = plan.frames;
                    cold.at(offsetof(State, trap)) = 1;
                    cold.at(offsetof(State, trap_opcode)) = op;
                    atomicAdd(v.trapped, 1u);
                    break;
                }
                store.commit(s, bus);
                if (s.ime_delay) {
                    s.ime = 1;
                    s.ime_delay = 0;
                }
                ++s.instr_count;
            }
#if GBXCULE_SM83_PROFILE
            if constexpr (compiled) {
                U elapsed = U(clock()) - begin;
                if (!(++phase & 255) && !was_halted) {
                    atomicAdd(&red_samples[row][offset], 1ull);
                    atomicAdd(&red_samples[row + 1][offset], (unsigned long long)elapsed);
                }
            }
#endif
            // Inside the current LCD mode with the timer stopped, no event
            // can occur. FF40/FF41/FF45 writes invalidate next_dot.
            if (!(s.tac & 4) && !s.delay && on && (s.lcdc & 128) && s.dot + cycles < s.next_dot &&
                s.frame_cycle + cycles < FRAME && !(s.ie & s.irq & 31)) {
                s.div = word(s.div + cycles);
                s.dot += cycles;
                s.frame_cycle += cycles;
                s.cycle_count += cycles;
                continue;
            }
            tick(s, cycles, bus.ram, lines);
            bool vblank = false;
            U pending = s.ie & s.irq & 31;
            if (pending) {
                s.halted = 0;
                if (s.ime) {
                    if constexpr (live) s.trial_sp = s.tag = 0;
                    U bit = pending & -pending;
                    s.irq ^= bit;
                    s.ime = 0;
                    Store irq;
                    irq.push(s, s.pc);
                    irq.commit(s, bus);
                    s.pc = 0x40 + 8 * (__ffs(bit) - 1);
                    tick(s, 20, bus.ram, lines);
                    cycles += 20;
                    if constexpr (live) vblank = bit == 1;
                } else if (was_halted)
                    s.pc = word(s.pc + 1);
            }
            s.cycle_count += cycles;
            s.frame_cycle += cycles;
            if (on != (s.lcdc & 128)) {
                if (!on) {
                    s.ly = s.dot = s.window = s.frame_cycle = 0;
                    status(s, 2);
                } else
                    s.frame_cycle = was_halted ? 0 : op == 0xe0 ? cycles - 4 : cycles;
            } else if (s.frame_cycle >= FRAME)
                s.frame_cycle -= FRAME;
            else {
                if (vblank) break;
                continue;
            }
            if constexpr (live) s.trial_sp = s.tag = 0;
            if (++done == plan.release) s.action = 0;
            if (vblank || done == plan.frames) break;
        }
    }
    if (v.has_rtc) rtc_tick(cold, s.cycle_count);
    sync_io(s, bus.io);
    if constexpr (compiled) {
#pragma unroll 4
        for (U j = 0; j < STACK_BYTES / 16; ++j)
            reinterpret_cast<uint4 *>(bus.ram + OAM - STACK_BYTES)[j] = stack[j];
#pragma unroll 2
        for (U j = 0; j < 16; ++j)
            reinterpret_cast<uint4 *>(bus.ram + IO)[j] = page[j];
    }
#ifdef GBXCULE_RL
    if constexpr (live) {
        if (v.history) {
            // The old counter is still in the planes. Its low word suffices
            // for the delta, including across a 32-bit wrap. These saturated
            // bins only guide scheduling and never enter the machine image.
            U work = U(s.instr_count) - cold.at(offsetof(State, instr_count));
            v.history[id] = (min(halts, 31u) << 8) | min(work >> 10, 255u);
        }
    }
#endif
    cold.hot<true>(s);
#if GBXCULE_SM83_WARPS
    if constexpr (compiled) {
        U sm, warp = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
        asm volatile("mov.u32 %0, %%smid;" : "=r"(sm));
        U slot = warp * lanes + (threadIdx.x & 31);
        if (slot < 65536) red_warps[slot] = {start, timestamp_ns(), sm, warp, id, scalar, prefixes, sleeps};
    }
#endif
    if constexpr (!live) observe(s, bus.ram + WRAM, v.out + id * 33, plan);
}

D U color(U bits, U bit) {
    return ((bits >> bit) & 1) | ((bits >> (bit + 7)) & 2);
}
D U tile_row(const B *ram, U tile, U row) {
    U at = tile * 16 + row * 2;
    return ram[at] | (ram[at + 1] << 8);
}
D U background(Line l, const B *ram, U x, U y) {
    if (!(l.lcdc & 1)) return 0;
    bool win = (l.lcdc & 32) && y >= l.wy && x + 7 >= l.wx;
    U sx = lo(win ? x + 7 - l.wx : x + l.scx);
    U sy = win ? l.window : lo(y + l.scy);
    U map = l.lcdc & (win ? 64 : 8) ? 0x1c00 : 0x1800;
    U tile = ram[map + (sy >> 3) * 32 + (sx >> 3)];
    if (!(l.lcdc & 16) && tile < 128) tile += 256;
    return color(tile_row(ram, tile, sy & 7), 7 - (sx & 7));
}

// One warp per scanline. Ballot the 40 sprites in OAM order, retain at
// most ten rows in lanes 0..9, then broadcast those rows with shuffles.
template <bool packed> __global__ void render(Device v) {
    constexpr U mask = 0xffffffff, rows = packed ? 72 : 144;
    U line = (blockIdx.x * blockDim.x + threadIdx.x) >> 5, lane = threadIdx.x & 31;
    U id = line / rows, y = (line % rows) * (packed ? 2 : 1);
    if (id >= (packed ? v.count : 1)) return;
    const B *ram = v.ram + size_t(id) * RAM;
    Line l;
    if constexpr (packed) {
        const B *p = ram + IO;
        l = {p[64], p[67], p[66], p[71], p[75], p[74], B(y - p[74]), p[72], p[73]};
    } else
        l = v.lines[y];
    U height = l.lcdc & 4 ? 16 : 8;
    U count = 0, sprite = 0;
    if (l.lcdc & 2) {
#pragma unroll
        for (U i = 0; i < 40; i += 32) {
            U obj = i + lane < 40 ? reinterpret_cast<const U *>(ram + OAM)[i + lane] : 0;
            U sy = lo(obj), sx = lo(obj >> 8);
            U bits = __ballot_sync(mask, sy && sy < 160 && sx && sx < 168 && y + 16 - sy < height);
            U before = count;
            count = min(10u, count + __popc(bits));
            U pick = bits;
            for (U j = before; j < lane && pick; ++j) pick &= pick - 1;
            U row = __shfl_sync(mask, obj, max(0, __ffs(pick) - 1));
            if (lane >= before && lane < count) sprite = row;
        }
        if (lane < count) {
            U row = y + 16 - lo(sprite), tile = lo(sprite >> 16);
            if (sprite & (64u << 24)) row = height - 1 - row;
            if (height == 16) tile &= 254;
            sprite = (sprite & 0xff000000) | (lo(sprite >> 8) << 16) | tile_row(ram, tile, row);
        }
    }
    if constexpr (packed) {
        U x = lane * 8, shade[4], best[4], bg[4];
        // The four samples span at most two background tiles. Lane
        // 20 supplies lane 19's neighbor across a horizontal scroll.
        // Keep the per-pixel calculation when a window can split a tile.
        U bits = 0;
        bool window = (l.lcdc & 32) && y >= l.wy && l.wx <= 165;
        if (!window && (l.lcdc & 1)) {
            U sy = lo(y + l.scy), sx = lo(x + l.scx);
            U map = (l.lcdc & 8 ? 0x1c00 : 0x1800) + (sy >> 3) * 32;
            U tile = ram[map + (sx >> 3)];
            if (!(l.lcdc & 16) && tile < 128) tile += 256;
            bits = reinterpret_cast<const uint16_t *>(ram)[tile * 8 + (sy & 7)];
            U next = __shfl_down_sync(mask, bits, 1);
            U shift = l.scx & 7;
            bits = ((bits << shift) & (0x0101u * lo(255 << shift))) |
                   ((next >> (8 - shift)) & (0x0101u * ((1 << shift) - 1)));
        }
#pragma unroll
        for (U i = 0; i < 4; ++i) {
            bg[i] = window ? background(l, ram, x + 2 * i, y) : color(bits, 7 - 2 * i);
            shade[i] = l.lcdc & 1 ? (l.bgp >> (2 * bg[i])) & 3 : 0;
            best[i] = 255;
        }
        // Broadcast each sprite once. A nontransparent pixel wins
        // priority even if its behind-BG flag then hides its color.
        for (U j = 0; j < count; ++j) {
            U obj = __shfl_sync(mask, sprite, j);
            U sx = lo(obj >> 16), attr = obj >> 24;
            if (sx - x - 1 >= 14) continue; // sx is the right edge, exclusive
            U palette = attr & 16 ? l.obp1 : l.obp0;
#pragma unroll
            for (U i = 0; i < 4; ++i) {
                U px = x + 2 * i + 8 - sx;
                U c = color(obj, (px & 7) ^ (attr & 32 ? 0 : 7));
                if (px < 8 && sx < best[i] && c) {
                    best[i] = sx;
                    U base = (l.bgp >> (2 * bg[i])) & 3;
                    shade[i] = (attr & 128) && bg[i] ? base : (palette >> (2 * c)) & 3;
                }
            }
        }
        if (lane < 20)
            v.packed[line * 20 + lane] = shade[0] | (shade[1] << 2) | (shade[2] << 4) | (shade[3] << 6);
    } else {
#pragma unroll
        for (U i = 0; i < 5; ++i) {
            U x = lane + i * 32;
            U bg = background(l, ram, x, y);
            U base = l.lcdc & 1 ? (l.bgp >> (2 * bg)) & 3 : 0;
            U shade = base, best = 255;
            for (U j = 0; j < count; ++j) {
                U obj = __shfl_sync(mask, sprite, j);
                U sx = lo(obj >> 16), attr = obj >> 24, px = x + 8 - sx;
                if (px < 8 && sx < best) {
                    U c = color(obj, attr & 32 ? px : 7 - px);
                    if (c) {
                        best = sx;
                        U palette = attr & 16 ? l.obp1 : l.obp0;
                        shade = (attr & 128) && bg ? base : (palette >> (2 * c)) & 3;
                    }
                }
            }
            v.frame[y * 160 + x] = shade;
        }
    }
}

D void copy128(B *dst, const B *src, U bytes) {
    for (U j = threadIdx.x; j < bytes / 16; j += blockDim.x)
        reinterpret_cast<uint4 *>(dst)[j] = reinterpret_cast<const uint4 *>(src)[j];
}

// The snapshot is itself a one-environment vector. Use the same copy for
// capture, initial broadcast and a complete masked restore, including IO.
__global__ void reset(Device dst, Device src, U source, const B *mask, const U *order = nullptr) {
    U id = blockIdx.x;
    if (mask && !mask[order ? order[id] : id]) return;
    U t = threadIdx.x;
    if (t < WORDS) {
        U &word = dst.planes[t * dst.count + id];
        U value = src.planes[t * src.count + source];
        // Maintain a count so restoring a subset neither hides an unmasked
        // trap nor leaves a stale batch error after the last one is cleared.
        if (t == offsetof(State, trap) / sizeof(U) && word != value)
            atomicAdd(dst.trapped, value - word);
        word = value;
    }
    if (dst.out && t < 33) dst.out[33 * id + t] = src.out[33 * source + t];
    copy128(dst.ram + size_t(id) * RAM, src.ram + size_t(source) * RAM, RAM);
    copy128(dst.serial + size_t(id) * SERIAL, src.serial + size_t(source) * SERIAL, SERIAL);
    copy128(dst.packed + size_t(id) * PACKED, src.packed + size_t(source) * PACKED, PACKED);
    if (dst.cart_size)
        copy128(dst.cart + size_t(id) * dst.cart_size, src.cart + size_t(source) * dst.cart_size,
                dst.cart_size);
    if (dst.frame && !id && !source) {
        copy128(dst.frame, src.frame, SCREEN);
        copy128(reinterpret_cast<B *>(dst.lines), reinterpret_cast<const B *>(src.lines), sizeof(Line) * 144);
    }
}

__global__ void reconstruct(Device cache) {
    U y = threadIdx.x;
    if (y < 144) {
        const B *p = cache.ram + IO;
        cache.lines[y] = {p[64], p[67], p[66], p[71], p[75], p[74], B(y > p[74] ? y - p[74] : 0),
                          p[72], p[73]};
    }
}
__global__ void gather(Device v, U index, U *words) {
    U t = threadIdx.x;
    if (t < WORDS) words[t] = v.planes[t * v.count + index];
}

#define CHECK(expr)                                                                                          \
    do {                                                                                                     \
        cudaError_t code = (expr);                                                                           \
        if (code != cudaSuccess) return code;                                                                \
    } while (0)
struct Context {
    cudaStream_t stream{};
    Device env{}, cache{};
    U block{}, capacity{}, uploaded{}, *scratch{}, *order{};
    B *actions{}, *rom{}, *boot{};
    void *storage{}, *image{};
    // Device order maps slot -> logical id. Its host inverse points
    // into one of the two radix buffers after the first nonempty upload.
    std::unique_ptr<U[]> indices;
    U *slots = nullptr;

    U slot(U id) const {
        return slots ? slots[id] : id;
    }

    cudaError_t allocate(Device &v, void *&base, U n, const GbConfig &cfg, U banks, U size) {
        // One allocation per vector, including all outputs and the error flag.
        size_t offset = 0;
        auto region = [&](size_t bytes) {
            size_t at = offset;
            offset += (bytes + 127) & ~size_t(127);
            return at;
        };
        size_t planes = region(sizeof(State) * n), ram = region(size_t(RAM) * n);
        size_t cart = region(size_t(size) * n), serial = region(size_t(SERIAL) * n);
        size_t packed = region(size_t(PACKED) * n), frame = region(SCREEN);
        size_t lines = region(sizeof(Line) * 144), out = region(33 * sizeof(float) * n);
        size_t trapped = region(sizeof(U));
        CHECK(cudaMalloc(&base, offset));
        CHECK(cudaMemsetAsync(base, 0, offset, stream));
        auto b = static_cast<B *>(base);
        v = {rom,
             boot,
             banks,
             cfg.kind,
             cfg.has_rtc,
             size,
             n,
             reinterpret_cast<U *>(b + planes),
             reinterpret_cast<U *>(b + trapped),
             b + ram,
             size ? b + cart : nullptr,
             b + serial,
             b + packed,
             b + frame,
             reinterpret_cast<Line *>(b + lines),
             reinterpret_cast<float *>(b + out)};
        return cudaSuccess;
    }
    ~Context() {
        if (stream) cudaStreamSynchronize(stream);
        cudaFree(storage);
        cudaFree(image);
        cudaFree(rom);
        cudaFree(boot);
        cudaFree(actions);
        cudaFree(scratch);
        cudaFree(order);
        if (stream) cudaStreamDestroy(stream);
    }
};
Context *context(Wide h) {
    return reinterpret_cast<Context *>(h);
}
constexpr auto H2D = cudaMemcpyHostToDevice, D2H = cudaMemcpyDeviceToHost;
} // namespace

extern "C" int gb_create(Wide *h, const GbConfig *cfg, const State *s, const B *rom, size_t nr, const B *boot,
                         size_t nb, const B *ram, size_t nm, const B *cart, size_t nc, const B *serial,
                         size_t ns, const B *lines, size_t nl, const float *obs, size_t no, float reward) {
    *h = 0;
    U n = cfg->count;
    if (!n || n > (1u << 24) || !cfg->capacity || nr < 32768 || nr % 16384 || nb != 256 || nm != RAM ||
        ns != SERIAL || nl != 144 * sizeof(Line) || no != 32 || nc % 8192 || nc > 131072 ||
        (cfg->block_size != 64 && cfg->block_size != 128 && cfg->block_size != 256))
        return cudaErrorInvalidValue;
    if (size_t(s->rom0) + 16384 > nr || size_t(s->rom1) + 16384 > nr ||
        (nc && size_t(s->ram_off) + 8192 > nc) || s->serial_len > SERIAL || s->frame_cycle >= FRAME ||
        s->dot >= 456 || s->ly >= 154 || s->pc > 65535)
        return cudaErrorInvalidValue;
    auto c = new (std::nothrow) Context;
    if (!c) return cudaErrorMemoryAllocation;
    // Even on a partial initialization failure the owner can release the handle.
    *h = reinterpret_cast<Wide>(c);
    c->block = cfg->block_size;
    c->capacity = cfg->capacity;
    CHECK(cudaStreamCreateWithFlags(&c->stream, cudaStreamNonBlocking));
    CHECK(cudaMalloc(&c->rom, nr));
    CHECK(cudaMalloc(&c->boot, nb));
    CHECK(cudaMalloc(&c->actions, size_t(n) * c->capacity));
    CHECK(cudaMalloc(&c->scratch, sizeof(State)));
    CHECK(cudaMalloc(&c->order, n * sizeof(U)));
    c->indices.reset(new (std::nothrow) U[2 * n]);
    if (!c->indices) return cudaErrorMemoryAllocation;
    CHECK(c->allocate(c->env, c->storage, n, *cfg, nr / 16384, nc));
    CHECK(c->allocate(c->cache, c->image, 1, *cfg, nr / 16384, nc));
    Device v = c->cache;
    CHECK(cudaMemcpyAsync(c->rom, rom, nr, H2D, c->stream));
    CHECK(cudaMemcpyAsync(c->boot, boot, nb, H2D, c->stream));
    CHECK(cudaMemcpyAsync(v.planes, s, sizeof(State), H2D, c->stream));
    if (s->trap) CHECK(cudaMemcpyAsync(v.trapped, &s->trap, sizeof(U), H2D, c->stream));
    CHECK(cudaMemcpyAsync(v.ram, ram, nm, H2D, c->stream));
    if (nc) CHECK(cudaMemcpyAsync(v.cart, cart, nc, H2D, c->stream));
    CHECK(cudaMemcpyAsync(v.serial, serial, ns, H2D, c->stream));
    CHECK(cudaMemcpyAsync(v.lines, lines, nl, H2D, c->stream));
    CHECK(cudaMemcpyAsync(v.out, obs, 32 * sizeof(float), H2D, c->stream));
    CHECK(cudaMemcpyAsync(v.out + 32, &reward, sizeof(float), H2D, c->stream));
    reset<<<n, 128, 0, c->stream>>>(c->env, v, 0, nullptr);
    CHECK(cudaGetLastError());
    return cudaStreamSynchronize(c->stream);
}

extern "C" void gb_destroy(Wide h) {
    delete context(h);
}
extern "C" int gb_upload(Wide h, const B *data, size_t bytes) {
    auto c = context(h);
    U n = c->env.count;
    if (bytes % n || bytes / n > c->capacity) return cudaErrorInvalidValue;
    if (!c->slots && bytes) {
        // All slots still hold the broadcast state. Group common action
        // prefixes once, keeping adjacent lanes in adjacent state planes.
        // Later uploads and masks use the same mapping without moving RAM.
        // Up to four eight-way actions distinguish 4096 prefixes.
        U *order = c->indices.get(), *next = order + n;
        for (U j = 0; j < n; ++j) order[j] = j;
        for (U i = std::min(U(bytes / n), 4u); i; --i) {
            const B *row = data + size_t(i - 1) * n;
            // XOR makes environment zero's digit the first bucket.
            // Stability keeps its historical scanline latches in slot 0.
            U offsets[256]{};
            for (U j = 0; j < n; ++j) ++offsets[row[j] ^ row[0]];
            U end = 0;
            for (U &offset : offsets) {
                U count = offset;
                offset = end;
                end += count;
            }
            for (U j = 0; j < n; ++j) {
                U id = order[j];
                next[offsets[row[id] ^ row[0]]++] = id;
            }
            std::swap(order, next);
        }
        CHECK(cudaMemcpyAsync(c->order, order, n * sizeof(U), H2D, c->stream));
        for (U i = 0; i < n; ++i) next[order[i]] = i;
        c->slots = next;
    }
    CHECK(cudaMemcpyAsync(c->actions, data, bytes, H2D, c->stream));
    CHECK(cudaStreamSynchronize(c->stream));
    c->uploaded = bytes / n;
    return cudaSuccess;
}
extern "C" int gb_step_batch(Wide h, const GbSchedule *plan, U first, U steps) {
    auto c = context(h);
    Device v = c->env;
    if (first > c->uploaded || steps > c->uploaded - first) return cudaErrorInvalidValue;
    for (U i = 0; i < steps; ++i) {
        emulate<<<(v.count + c->block - 1) / c->block, c->block, 0, c->stream>>>(
            v, c->actions + size_t(first + i) * v.count, *plan, c->order);
        if (plan->packed) render<true><<<v.count * 18, 128, 0, c->stream>>>(v);
        if (plan->bg) render<false><<<36, 128, 0, c->stream>>>(v);
    }
    return cudaGetLastError();
}
extern "C" int gb_sync(Wide h, U *trapped) {
    auto c = context(h);
    CHECK(cudaMemcpyAsync(trapped, c->env.trapped, sizeof(U), D2H, c->stream));
    return cudaStreamSynchronize(c->stream);
}
extern "C" int gb_capture(Wide h, U source) {
    auto c = context(h);
    if (source >= c->env.count) return cudaErrorInvalidValue;
    source = c->slot(source);
    reset<<<1, 128, 0, c->stream>>>(c->cache, c->env, source, nullptr);
    if (source) {
        reconstruct<<<1, 160, 0, c->stream>>>(c->cache);
        render<false><<<36, 128, 0, c->stream>>>(c->cache);
    }
    return cudaGetLastError();
}
extern "C" int gb_restore(Wide h, U row, U times) {
    auto c = context(h);
    if (row >= c->uploaded) return cudaErrorInvalidValue;
    for (U i = 0; i < times; ++i)
        reset<<<c->env.count, 128, 0, c->stream>>>(c->env, c->cache, 0,
                                                   c->actions + size_t(row) * c->env.count, c->order);
    return cudaGetLastError();
}
extern "C" int gb_read(Wide h, U id, State *state, B *ram, size_t nm, B *cart, size_t nc, B *serial,
                       size_t ns, B *lines, size_t nl, float *obs, size_t no, float *reward, B *packed,
                       size_t np, B *frame, size_t nf) {
    auto c = context(h);
    Device v = c->env;
    if (id >= v.count || nm != RAM || nc != v.cart_size || ns != SERIAL || no != 32 || np != PACKED ||
        nl != (id ? 0 : sizeof(Line) * 144) || nf != (id ? 0 : SCREEN))
        return cudaErrorInvalidValue;
    id = c->slot(id);
    gather<<<1, 64, 0, c->stream>>>(v, id, c->scratch);
    CHECK(cudaGetLastError());
    CHECK(cudaMemcpyAsync(state, c->scratch, sizeof(State), D2H, c->stream));
    CHECK(cudaMemcpyAsync(ram, v.ram + size_t(id) * nm, nm, D2H, c->stream));
    if (nc) CHECK(cudaMemcpyAsync(cart, v.cart + size_t(id) * nc, nc, D2H, c->stream));
    CHECK(cudaMemcpyAsync(serial, v.serial + size_t(id) * ns, ns, D2H, c->stream));
    if (!id) {
        CHECK(cudaMemcpyAsync(lines, v.lines, nl, D2H, c->stream));
        CHECK(cudaMemcpyAsync(frame, v.frame, nf, D2H, c->stream));
    }
    CHECK(cudaMemcpyAsync(obs, v.out + 33 * id, 32 * sizeof(float), D2H, c->stream));
    CHECK(cudaMemcpyAsync(reward, v.out + 33 * id + 32, sizeof(float), D2H, c->stream));
    CHECK(cudaMemcpyAsync(packed, v.packed + size_t(id) * np, np, D2H, c->stream));
    return cudaStreamSynchronize(c->stream);
}

#ifdef GBXCULE_RL
// Borrow a PyTorch-owned Red (MBC3, no RTC) vector. The live path never
// uploads actions or reorders state. Optional scheduling indices map work
// threads to environments, and every input/output remains in logical order.
struct RlMachine {
    U count, banks;
    B *rom, *ram, *cart, *serial;
    U *planes, *trapped;

    Device view(B *pixels = nullptr) const {
        return {rom, nullptr, banks, 3, 0, 32768, count, planes, trapped, ram, cart, serial,
                pixels, nullptr, nullptr, nullptr};
    }
};

template <bool compiled>
static int launch_live(cudaStream_t stream, const RlMachine *m, const B *actions, const U *order,
                       U frames, U release, U *history) {
    GbSchedule plan{frames, release, 0, 0, 0, 0};
    // Size the grid for the narrower stride. When compiled warps
    // widen on device, surplus warps return before reading the order.
    U lanes = compiled ? std::min(8u, (m->count + 2047) / 2048)
                       : std::min(32u, (m->count + 1023) / 1024);
    U blocks = (m->count + 2 * lanes - 1) / (2 * lanes);
    Device v = m->view();
    v.history = history;
    emulate<true, compiled><<<blocks, 64, 0, stream>>>(v, actions, plan, order, lanes);
    return cudaGetLastError();
}
extern "C" int rl_emulate_grouped(cudaStream_t stream, const RlMachine *m, const B *actions, const U *order,
                                  U frames, U release, U *history) {
    return launch_live<false>(stream, m, actions, order, frames, release, history);
}
#if GBXCULE_STATIC_RECOMPILER
// Optional ABI extension. Only the host loader that checked this digest
// and owns the immutable ROM allocation may select the Red entry point.
extern "C" const char *rl_red_sha256() { return RED_SHA256; }
#if GBXCULE_SM83_PROFILE
extern "C" int rl_sm83_profile(void *out, size_t bytes) {
    if (bytes != sizeof(red_samples)) return cudaErrorInvalidValue;
    return cudaMemcpyFromSymbol(out, red_samples, bytes);
}
#endif
#if GBXCULE_SM83_WARPS
extern "C" int rl_sm83_warps(void *out, size_t bytes) {
    if (bytes > sizeof(red_warps)) return cudaErrorInvalidValue;
    return cudaMemcpyFromSymbol(out, red_warps, bytes);
}
#endif
extern "C" int rl_emulate_red(cudaStream_t stream, const RlMachine *m, const B *actions, const U *order,
                              U frames, U release, U *history) {
    if (m->banks != 64) return cudaErrorInvalidValue;
    return launch_live<true>(stream, m, actions, order, frames, release, history);
}
#endif
extern "C" int rl_emulate(cudaStream_t stream, const RlMachine *m, const B *actions, const U *order,
                          U frames, U release) {
    return rl_emulate_grouped(stream, m, actions, order, frames, release, nullptr);
}
extern "C" int rl_render(cudaStream_t stream, const RlMachine *m, B *pixels) {
    render<true><<<18 * m->count, 128, 0, stream>>>(m->view(pixels));
    return cudaGetLastError();
}
// Optional single-machine scanline capture. The same live emulator executes
// each subinterval. No second simulation or substitution of policy inputs.
extern "C" int rl_frame(cudaStream_t stream, const RlMachine *m, const B *actions,
                        B *lines, B *frame, U frames, U release) {
    if (m->count != 1 || release > frames) return cudaErrorInvalidValue;
    Device v = m->view();
    v.lines = reinterpret_cast<Line *>(lines);
    v.frame = frame;
    if (!frames)
        reconstruct<<<1, 160, 0, stream>>>(v);
    else {
        GbSchedule plan{frames, release, 0, 0, 0, 1};
        emulate<true><<<1, 32, 0, stream>>>(v, actions, plan, nullptr, 1);
    }
    render<false><<<36, 128, 0, stream>>>(v);
    return cudaGetLastError();
}
extern "C" int rl_restore(cudaStream_t stream, const RlMachine *m, const RlMachine *initial,
                          B *pixels, B *start, const B *mask) {
    reset<<<m->count, 128, 0, stream>>>(m->view(pixels), initial->view(start), 0, mask);
    return cudaGetLastError();
}
#endif
