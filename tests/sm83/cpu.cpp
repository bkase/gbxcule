// Use the same templated decoder, bus, timer and PPU as the production
// kernel. Only CUDA intrinsics and launch dimensions have host stand-ins.
#include <algorithm>
#include <cassert>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
using std::max;
using std::min;
#define __device__
#define __global__
#define __forceinline__ inline
#define __ldg(p) (*(p))
#define __ffs __builtin_ffs
#define __popc __builtin_popcount
#define __clz __builtin_clz
#define __syncwarp(x)
#define __ballot_sync(mask, pred) unsigned(pred)
#define atomicAdd(p, v) (*(p) += (v))
struct {
    unsigned x = 0;
} blockDim, blockIdx, threadIdx;
struct alignas(16) uint4 {
    unsigned x, y, z, w;
};
unsigned __funnelshift_rc(unsigned x, unsigned y, unsigned n) { return (x | (uint64_t(y) << 32)) >> n; }
unsigned __byte_perm(unsigned a, unsigned b, unsigned s) {
    unsigned v = 0;
    for (unsigned i = 0; i < 4; ++i)
        v |= (((a | (uint64_t(b) << 32)) >> ((s >> (4 * i) & 7) * 8)) & 255) << (8 * i);
    return v;
}
unsigned poison;
#define RED_POISON(bits) s.f = (s.f & ~(bits)) | (poison & (bits))
#include "emulator.hpp"
#include "cases.hpp"

alignas(16) B rom[1 << 20];
struct Image {
    U planes[WORDS]{};
    alignas(16) B ram[RAM]{}, cart[32768]{}, serial[SERIAL]{};
    U traps{};
    Device device() { return {rom, nullptr, 64, 3, 0, 32768, 1, planes, &traps, ram, cart, serial}; }
    Bus<true> bus() { return {device(), ram, cart, serial, {planes, 1}}; }
};

static unsigned tests, hits;
static std::mt19937 rng(0x5eed);
Hot initial(U pc) {
    Hot s{};
    s.pc = pc;
    s.sp = 0xdfed;
    s.hl = 0xc380;
    s.bcde = rng();
    s.f = rng() & 240;
    s.a = lo(rng());
    s.lcdc = 0xb1;
    s.ly = 144;
    s.wy = 3;
    s.lyc = 1;
    status(s, 1);
    s.instr_count = ~Wide(24);
    s.cycle_count = ~Wide(180);
    s.rom1 = 0x4000;
    s.div = 0xfff0;
    return s;
}
void advance(Hot &s, const Bus<true> &bus, U dt) {
    tick(s, dt, bus.ram, nullptr);
    s.cycle_count += dt;
    s.frame_cycle += dt;
}
// Execute a generated prefix and replay exactly its retirement count
// through the unmodified interpreter. No device event is admissible.
U check(Hot s, const Image &input, bool intermediate = false, Hot *exit = nullptr) {
    ++tests;
    Image actual = input, expected = input;
    auto bus = actual.bus(), ref = expected.bus();
    Hot t = s;
    U entry = t.pc;
    U dt = red_step(s, bus, intermediate);
    if (exit)
        *exit = s;
    if (!dt) {
        assert(memcmp(&s, &t, sizeof s) == 0 && memcmp(&actual, &input, sizeof input) == 0);
        return 0;
    }
    assert(red_candidate(entry));
    ++hits;
    U limit = intermediate ? FRAME : FRAME - t.frame_cycle;
    if (t.lcdc & 128)
        limit = min(limit, (t.tac || (t.stat & 120)) ? t.next_dot - t.dot : until_vblank(t));
    assert(dt < limit);
    advance(s, bus, dt);
    U n = s.instr_count - t.instr_count;
    assert(n && n < FRAME / 4);
    U retired = 0;
    while (t.instr_count != s.instr_count) {
        assert(++retired <= n);
        t.trial_sp = t.tag = 0;
        U code = ref.instruction(t);
        Store store;
        U cycles = execute(t, ref, lo(code), code >> 8, store);
        assert(cycles);
        store.commit(t, ref);
        ++t.instr_count;
        advance(t, ref, cycles);
    }
    bus.cold.hot<true>(s);
    ref.cold.hot<true>(t);
    if (memcmp(&actual, &expected, sizeof actual)) {
        for (size_t k = 0; k < sizeof actual; ++k) {
            auto a = reinterpret_cast<B *>(&actual)[k], b = reinterpret_cast<B *>(&expected)[k];
            if (a != b) {
                fprintf(stderr, "case %u entry %04x dt=%u retired=%u exit %04x/%04x byte %zu: %02x != %02x\n", tests, entry,
                        dt, n, s.pc, t.pc, k, a, b);
                abort();
            }
        }
    }
    return dt;
}

void decoder() {
    // Exhaust the 256 base and 256 CB slots with all flag inputs, against
    // the original execute(). CB 00 appears both in the base and CB sets.
    Image image;
    auto bus = image.bus();
    for (U j = 0; j < 512; ++j)
        for (U f = 0; f <= 240; f += 16) {
            U op = j < 256 ? j : 0xcb, imm = j < 256 ? 0 : j - 256;
            Hot s = initial(0x201);
            s.f = f;
            s.a = 0x99;
            s.hl = 0xc000;
            s.bcde = 0xc100c200;
            Store st;
            U dt = execute(s, bus, op, imm, st);
            auto [length, cycles, taken, use, def, conditional, linear] = encodings[j];
            bool arm = conditional && bool(f & use) == bool(op & 8);
            assert(dt == (arm ? taken : cycles));
            if (linear || (conditional && !arm))
                assert(s.pc == 0x200 + length);
            assert(!((s.f ^ f) & ~def));
        }
}
void countdown_tests(Image &image) {
    B *w = image.ram + WRAM, *io = image.ram + IO;
    Hot base = initial(0x3872);
    w[0x109b] = w[0xd6b] = w[0x1730] = w[0x112b] = 0;
    w[0x4f2] = 0xee;
    io[0xb7] = 0;
    io[0xd5] = 1;
    io[0xb1] = io[0xf8] = 0x40;
    for (U bank : {0, 1, 63, 64, 127, 128, 255})
        for (U count : {0, 1, 2, 15, 16, 17, 255}) {
            io[0xb8] = bank;
            io[0x8b] = count;
            for (U room : {1360, 1364, 1368, 2724, 2728, 2732, 65200}) {
                Hot s = base;
                s.a = lo(rng());
                s.bcde = rng();
                s.hl = word(rng());
                s.f = rng() & 240;
                s.frame_cycle = FRAME - room;
                U n = count > 1 ? min(count - 1, (room - 1) / 1364) : 0;
                assert(check(s, image) == n * 1364);
            }
        }
    for (U arrow : {0xee, 0x7f})
        for (U repeat : {0, 1, 255}) {
            w[0x4f2] = arrow;
            io[0xb7] = repeat;
            U ticks = 1364 + 16 * (arrow != 0xee) + 8 * (repeat != 0);
            for (U room : {ticks, ticks + 1, 2 * ticks, 2 * ticks + 1}) {
                Hot t = base;
                t.frame_cycle = FRAME - room;
                assert(check(t, image) == ((room - 1) / ticks) * ticks);
            }
        }
    w[0x4f2] = 0xee;
    io[0xb7] = 0;
    for (U repeat : {0, 1, 255}) {
        io[0xb7] = repeat;
        io[0x8b] = 0;
        w[0x4f2] = 0x7f;
        U step = 1356 + 8 * (repeat != 0);
        for (U room : {step, step + 1, 2 * step, 2 * step + 1, 65000u}) {
            Hot t = base;
            t.frame_cycle = FRAME - room;
            t.sp = STACK_BASE + 8;
            assert(check(t, image) == ((room - 1) / step) * step);
        }
    }
    w[0x4f2] = 0xee;
    io[0x8b] = 255;
    io[0xb7] = 0;
    Hot trial = base;
    trial.trial_sp = trial.sp;
    assert(check(trial, image) > 0);
    for (U sp : {0xc4f4, 0xd09c, 0xd12d, 0xd730, 0xd807, 0xe001, 0xffff, 0}) {
        Hot s = base;
        s.sp = sp;
        assert(!check(s, image));
    }
    for (U pos :
         {WRAM + 0x109b, WRAM + 0xd6b, WRAM + 0x1730, IO + 0xb1, IO + 0xf8}) {
        image.ram[pos] ^= 32;
        assert(!check(base, image));
        image.ram[pos] ^= 32;
    }
    for (U mode : {2, 3, 5}) {
        w[0x112b] = mode;
        assert(!check(base, image));
    }
    w[0x112b] = 0;
    io[0xd5] = 0;
    assert(!check(base, image));
}

void map_tests(Image &image) {
    B *w = image.ram + WRAM;
    for (U j = 0; j < 512; ++j) {
        w[0x152c] = j % 8 ? 0 : 3;
        w[0x152d] = j % 7 ? 0x40 : 0x7f;
        for (U k = 0; k < 6; ++k)
            w[0x600 + k] = lo(rng());
        Hot s = initial(0xcc6);
        s.bcde = 0xc6000406;
        s.hl = 0xc508;
        if (j & 2)
            s.lcdc = 0;
        s.frame_cycle = FRAME - (1 + rng() % 16000);
        check(s, image);
        s.pc = 0xd0e;
        s.hl += j % 4;
        s.bcde = 0xc3a012fe;
        check(s, image);
    }
}

void text_and_input_tests() {
    Image image;
    B *w = image.ram + WRAM, *io = image.ram + IO;
    for (U value = 0; value < 256; ++value) {
        // Exhaust the printable guard with the source and destination aliased.
        Hot t = initial(0x1956);
        w[0x380] = value;
        t.bcde = 0xc3800000;
        assert(bool(check(t, image)) == (value >= 0x60));
        for (U mask : {0, 255}) {
            w[0xd6b] = mask;
            w[0x1730] = value;
            io[0xb7] = value & 1;
            io[0xb8] = value;
            io[0xb1] = value ^ 0xa5;
            io[0xf8] = value;
            io[0xd5] = value & 2;
            Hot s = initial(0x3831);
            Hot result;
            w[s.sp - 0xc000 + 1] = 0x12;
            assert(check(s, image, false, &result));
            assert(result.pc == (value == 15 ? 0x403c : 0x1200));
        }
    }
}

void audio_tests() {
    Image image;
    B *w = image.ram + WRAM;
    // Sweep every multiplier, including zero, and vary all four channels,
    // sign shifts, register masks, frequency rounding and the wave lookup.
    for (U bank : {2, 8, 31})
        for (U j = 0; j < 256; ++j) {
            U c = j & 3, pc = bank == 2 ? 0x550a : bank == 8 ? 0x5c8b : 0x557e;
            Hot t = initial(pc);
            t.rom1 = bank << 14;
            t.bcde = (j << 24) | c;
            w[0xc6 + c] = j;
            w[0xd6 + c] = (j >> 2) & 7;
            w[0xe6] = j % 5;
            w[0xe8] = 255;
            w[0xe9] = lo(~j);
            w[0xce + c] = j;
            w[0x2e + c] = (j >> 2) & 1;
            w[0x36 + c] = (j >> 3) & 1;
            w[0xde + c] = j;
            w[0x3e + c] = j & 192;
            poison = j & 240;
            U dt = check(t, image);
            assert(dt);
            t.frame_cycle = FRAME - 2000;
            assert(!check(t, image));
            t.frame_cycle--;
            assert(check(t, image));
            t.frame_cycle = 0;
            t.rom1 = 1 << 14;
            assert(!check(t, image));
        }
}

// Valid commands must retire to the same PC with exactly the same
// nested CALL residue, including the two branches around IsCry.
void command_tests() {
    Image image;
    B *w = image.ram + WRAM;
    for (U bank : {2, 8, 31}) {
        U pc = bank == 2 ? 0x51e6 : bank == 8 ? 0x5967 : 0x525a;
        U caller = bank == 2 ? 0x5131 : bank == 8 ? 0x58a7 : 0x51a5;
        for (U j = 0; j < 256; ++j) {
            constexpr B ids[] = {0, 19, 20, 133, 134, 135};
            U ptr = std::find(rom, rom + 0x4000, B(j)) - rom;
            assert(ptr < 0x4000);
            for (U c : {0, 1, 2, 3, 4, 7}) {
                Hot t = initial(pc);
                t.rom1 = bank << 14;
                t.bcde = (rng() & ~255u) | c;
                t.sp = j & 1 ? STACK_BASE + 8 : 0xdffb;
                B *sp = w + (t.sp - 0xc000);
                sp[0] = lo(pc - 1);
                sp[1] = (pc - 1) >> 8;
                sp[2] = lo(caller);
                sp[3] = caller >> 8;
                w[6 + c * 2] = lo(ptr);
                w[7 + c * 2] = ptr >> 8;
                w[0xc6 + c] = j;
                w[0xd6 + c] = j & 7;
                w[0xe8] = 255;
                w[0xe9] = lo(~j);
                w[0x2a] = ids[j % 6];
                w[0x36 + c] = j & 1;
                w[0x2e + c] = j & 5;
                poison = j & 240;
                U dt = check(t, image);
                if (c < 3 && j < 0xd0)
                    assert(dt);
                t.frame_cycle = FRAME - 800;
                assert(!check(t, image));
                t.frame_cycle--;
                check(t, image);
                t.frame_cycle = FRAME - 2733;
                check(t, image);
                t.frame_cycle = 0;
                w[7 + c * 2] = 0x80;
                assert(!check(t, image));
            }
        }
    }
}

void sound_tests() {
    Image image;
    B *w = image.ram + WRAM;
    for (U bank : {2, 8, 31}) {
        U offset = bank == 2 ? 0 : bank == 8 ? 0x7bf : 0x74;
        for (U j = 0; j < 256; ++j) {
            memset(w, ~j, 256);
            Hot t = initial(0x59a3 + offset);
            t.rom1 = bank << 14;
            t.sp = j & 1 ? STACK_BASE + 6 : 0xe000;
            t.bcde = (j << 16) | word(rng());
            assert(bool(check(t, image)) == (j < 8));
            w[1] = j;
            t.pc = 0x5a8f + offset;
            assert(check(t, image));
            t.pc = 0x5ab1 + offset;
            t.a = j & 7;
            t.hl = 0xc006;
            t.bcde = ((0x3fff + (j % 4)) << 16) | ((j % 5) << 8);
            assert(check(t, image));
            t.frame_cycle = FRAME - j * 4;
            check(t, image);
            t.frame_cycle = 0;
            t.hl = 0xd7ff;
            assert(!check(t, image));
        }
    }
}

void column_tests() {
    Image image;
    image.bus().cold.at(offsetof(State, enabled)) = 1;
    B *p = image.ram + WRAM + 0x10a0;
    for (U j = 0; j < 8192; ++j)
        image.cart[j] = lo(rng());
    for (U start : {0xa000, 0xa0ff, 0xbffe, 0xbfff})
        for (U dst : {0xa000, 0xa001, 0xa101, 0xbfff})
            for (U n : {0, 1, 17, 255}) {
                Hot t = initial(0x16cf);
                t.hl = dst;
                t.bcde = (start << 16) | 0x5a00 | n;
                assert(check(t, image));
                t.frame_cycle = FRAME - 97;
                check(t, image);
            }
    for (U width : {8, 16, 56})
        for (U height : {1, 2, 13})
            for (U flip : {0, 1}) {
                p[1] = p[2] = 0;
                p[3] = width;
                p[4] = height;
                p[10] = flip;
                p[13] = p[15] = 0xff;
                p[14] = p[16] = 0xa0;
                p[17] = 0xa7;
                p[18] = 0x27;
                p[19] = 0xaf;
                p[20] = 0x27;
                Hot t = initial(0x2704);
                t.sp = STACK_BASE + 8;
                for (U room : {1200, 1600, 4000, 12000, 65000}) {
                    t.frame_cycle = FRAME - room;
                    check(t, image);
                }
            }
}

void bit_count_tests() {
    Image image;
    B *w = image.ram + WRAM;
    for (U byte = 0; byte < 256; ++byte) {
        Hot s = initial(0x2b81);
        s.hl = STACK_BASE - 1;
        w[s.hl - 0xc000] = byte;
        for (U n : {0, 1, 2, 17}) {
            s.bcde = 0x12340000 | (n << 8) | lo(-__popc(byte));
            s.frame_cycle = FRAME - (n ? 20000 : 1200);
            assert(check(s, image));
        }
        s = initial(0x5004);
        s.rom1 = 16 << 14;
        s.bcde = (byte << 8) | 254;
        for (U src : {0x4000, 0x7ffe, 0x7fff}) {
            s.hl = src;
            assert(check(s, image));
        }
    }
}

void unpack_tests(Image &image) {
    B *p = image.ram + WRAM + 0x10a0;
    auto bus = image.bus();
    bus.cold.at(offsetof(State, enabled)) = 1;
    for (U j = 0; j < 2048; ++j) {
        Hot s = initial(j % 3 == 0 ? 0x2580 : j % 3 == 1 ? 0x25c4 : 0x2670);
        p[2] = j % 32;
        p[4] = 32;
        p[5] = lo(rng());
        p[6] = j % 9;
        p[7] = j % 4;
        p[11] = lo(rng());
        p[12] = j % 4 == 1 ? 127 : 65;
        p[13] = lo(rng());
        p[14] = j % 5 ? 0xa0 : 0xbf;
        p[1] = 0;
        p[3] = 56;
        p[10] = j % 3;
        p[17] = 0xa7;
        p[18] = 0x27;
        p[19] = 0xaf;
        p[20] = 0x27;
        if (j % 4 == 2)
            s.pc = 0x2704;
        s.bcde = (j % 22 << 16) | word(rng());
        if (j % 7 == 0 || j % 7 == 1) {
            s.pc = j % 7 == 1 ? 0x16fc : 0x27ef;
            s.bcde = 0xa30fa187;
            s.hl = 0xa497;
            image.ram[IO + 0x8b] = lo(rng());
        }
        image.cart[(p[14] - 160) * 256 + p[13]] = lo(rng());

        s.frame_cycle = FRAME - 1 - rng() % 15000;
        check(s, image);
    }
    bus.cold.at(offsetof(State, enabled)) = 0;
}

void menu_tests(Image &image) {
    B *io = image.ram + IO, *w = image.ram + WRAM;
    w[0x48e] = 0x7f;
    io[0xd5] = 4;
    io[0x8b] = 0;
    for (U j : {0, 1, 2, 16, 254, 255})
        for (U rep : {0, 1}) {
            w[0xc34] = j;
            io[0xb7] = rep;
            Hot next;
            assert(check(initial(0x3ad9), image, false, &next));
            assert((next.pc == 0x3ad9) == (j != 1));
            io[0xb8] = 16;
            Hot t = initial(0x4423);
            t.rom1 = 16 << 14;
            t.frame_cycle = FRAME - 1000 - j * 128;
            check(t, image);
        }
}

void handler_tests() {
    Image image;
    B *io = image.ram + IO, *w = image.ram + WRAM;
    memcpy(io + 128, rom + 0x4bfb, 10);
    w[0xfcb] = 1;
    io[0xbd] = 0x98;
    io[0xb8] = 1;
    for (U bank : {2, 8, 31})
        for (U mode = 0; mode < 12; ++mode) {
            w[0xef] = bank;
            io[0xba] = mode & 1;
            io[0xbb] = mode % 3;
            io[0xf9] = mode & 2;
            io[0xd7] = mode % 3;
            io[0xd8] = mode;
            w[0x1085] = mode;
            Hot t = initial(0x40), result;
            t.frame_cycle = FRAME - 32;
            t.div = word(65536 - 137 * mode);
            t.action = mode;
            w[t.sp - 0xc000] = 0x34;
            w[t.sp - 0xc000 + 1] = 0x12;
            U dt = check(t, image, true, &result);
            if (result.pc != 0x1234 || !result.ime) {
                fprintf(stderr, "VBlank exited at %04x bank=%u mode=%u dt=%u\n", result.pc, bank, mode, dt);
                abort();
            }
            assert(result.sp == t.sp + 2);
            // A release/terminal endpoint may not be crossed, even on equality.
            for (U room : {dt - 1, dt, dt + 1}) {
                t.frame_cycle = FRAME - room;
                U used = check(t, image);
                assert(used < room && used <= dt);
            }
        }
}

void stream_tests() {
    Image image;
    auto bus = image.bus();
    for (B &v : image.cart)
        v = lo(rng());
    for (U bank : {0, 1, 2, 3}) {
        bus.cold.at(offsetof(State, ram_off)) = bank << 13;
        for (U mode : {0, 1, 2}) {
            bus.cold.at(offsetof(State, enabled)) = mode != 0;
            bus.cold.at(offsetof(State, rtc_sel)) = mode == 2 ? 8 : bank;
            for (U pc : {0xb5, 0x36e2, 0xa06, 0x7858, 0x16e2, 0x171b}) {
                Hot t = initial(pc);
                t.rom1 = (pc == 0x7858 ? 28 : 1) << 14;
                t.hl = 0xa083;
                t.bcde = 0xa080011c;
                if (pc == 0xb5 || pc == 0x36e2 || pc == 0xa06)
                    t.lcdc = 0;
                U dt = check(t, image);
                assert(bool(dt) == (mode == 1));
                if (dt) {
                    t.frame_cycle = FRAME - dt;
                    assert(check(t, image) < dt);
                }
            }
        }
    }
    for (U pc : {0x1837, 0xb5}) {
        Hot t = initial(pc);
        t.lcdc = 0;
        t.hl = 0x7ff0;
        t.bcde = 0x9fe10010;
        assert(check(t, image));
    }
}

void edge_tests(Image &image) {
    // Direct and vector entry must not move a WY write before a scanline transition.
    for (U pc : {0x2024, 0x40})
        for (U dot : {0, 400}) {
            Hot wy = initial(pc);
            wy.ly = 42;
            wy.dot = dot;
            wy.wy = 0;
            status(wy, dot ? 0 : 2);
            image.ram[WRAM + 0x10a0] = 0;
            image.ram[IO + 0xb0] = 100;
            check(wy, image);
        }
    Hot s = initial(0x1d9e);
    s.hl = 0x98e0;
    s.sp = 0xc3a0;
    put(s, 0, 6);
    for (U ly : {0, 143, 144, 153})
        for (U dot : {0, 79, 80, 249, 250, 455}) {
            for (U stat : {0, 120})
                for (U room : {396, 400, 404, 796, 800, 804, 4000}) {
                    Hot t = s;
                    t.ly = ly;
                    t.dot = dot;
                    t.stat = stat;
                    t.frame_cycle = FRAME - room;
                    status(t, ly >= 144 ? 1 : dot < 80 ? 2 : dot < 250 ? 3 : 0);
                    check(t, image);
                }
        }
    for (U k = 0; k < 16; ++k) {
        Hot t = s;
        if (k < 4)
            t.delay = k + 1;
        if (k == 4)
            t.ime_delay = 1;
        if (k == 5)
            t.tac = 5;
        if (k == 6)
            t.ie = t.irq = 1;
        if (k == 7)
            t.halted = 1;
        if (k == 8)
            t.lcdc = 0;
        if (k == 9)
            t.next_dot = 0;
        if (k == 10)
            t.next_dot = 457;
        if (k == 11)
            t.trial_sp = 0xdfe0;
        if (k == 12)
            t.ly = 154;
        if (k == 13)
            t.dot = 456;
        if (k == 14)
            t.boot = 1;
        if (k == 15)
            t.next_dot = 250;
        assert(!check(t, image));
    }
    Line lines[144];
    auto bus = image.bus();
    bus.v.lines = lines;
    assert(!red_step(s, bus));
    for (U pc : {0x4b0f, 0x4b21, 0x4b6c, 0x4bcb, 0x4bd1, 0x4110}) {
        Hot wrong = initial(pc);
        wrong.rom1 = 2 << 14;
        assert(!check(wrong, image));
    }
    for (U addr : {0x3fff, 0x4000, 0x7ffd, 0x7ffe, 0x8000, 0xff80, 0xffff}) {
        for (U dest : {0xc2fc, 0xc300, 0xc301, 0xc3fc, 0xc400, 0xe300, 0xfffc}) {
            Hot t = initial(0x4b6c);
            t.hl = addr;
            t.bcde = (dest << 16) | 0x4080;
            U dt = check(t, image);
            assert(bool(dt) == ((dest == 0xc300 || dest == 0xc3fc) && (addr == 0x4000 || addr == 0x7ffd)));
        }
    }
    for (U src : {0, 0xbfff, 0xc000, 0xc001, 0xdfec, 0xdff0, 0xe000, 0xfffc})
        for (U dst : {0x7ffc, 0x8000, 0x80ec, 0x80f0, 0x9fec, 0xa000, 0xffff}) {
            Hot t = s;
            t.sp = src;
            t.hl = dst;
            check(t, image);
        }
    for (U src : {0, 0x3ffc, 0x7fff, 0x8000, 0xc010, 0xdfff, 0xe000, 0xffff})
        for (U dst : {0, 0x8000, 0x9ffe, 0xc00f, 0xc011, 0xdfff, 0xfffc})
            for (U count : {0, 1, 2, 31, 65535}) {
                Hot t = initial(0xb5);
                t.hl = src;
                t.bcde = (dst << 16) | count;
                check(t, image);
                t.pc = 0x36e0;
                t.hl = dst;
                check(t, image);
            }
    B *hr = image.ram + IO + 128;
    memcpy(hr, rom + 0x4bfb, 10);
    for (U k = 0; k < 10; ++k) {
        hr[k] ^= 1;
        assert(!check(initial(0xff80), image));
        hr[k] ^= 1;
    }
    for (U k = 676; k <= 684; k += 4) {
        Hot t = initial(0xff80);
        t.frame_cycle = FRAME - k;
        assert(check(t, image) == (k > 680 ? 680 : 0));
    }
}

// Unlike check(), run the crossing instruction, timer reload, IRQ
// service and simultaneous frame completion through the shared shell.
void compare_schedule(Image ref, Hot s, GbSchedule schedule) {
    ref.bus().cold.hot<true>(s);
    Image got = ref;
    U hist1 = 0, hist2 = 0;
    Device a = ref.device(), b = got.device();
    a.history = &hist1;
    b.history = &hist2;
    B action = 3;
    emulate<true, false>(a, &action, schedule, nullptr);
    emulate<true, true>(b, &action, schedule, nullptr);
    assert(!ref.traps && hist1 == hist2 && !memcmp(&ref, &got, sizeof got));
}

// Include the scalar bus and the final writeback. DMA from DF crosses
// the stack split and DMA from FF must observe synchronized device bytes.
void staged_tests() {
    Image image;
    for (U j = 0; j < 8192; ++j)
        image.ram[WRAM + j] = lo(rng());
    for (U src : {0xdf, 0xff, 0xc0, 0xfe}) {
        const B code[] = {0x31, B(STACK_BASE + 1),
                          0xdf, // LD SP, split+1
                          0x01, 0x43,
                          0x54, 0xc5,
                          0xd1, // PUSH BC and POP DE across split
                          0x3e, 0x73,
                          0xe0, 0x89, // write HRAM
                          0xe0, 0x01,
                          0x3e, 0x81,
                          0xe0, 0x02, // serial transfer
                          0x3e, B(src),
                          0xe0, 0x46, // start DMA
                          0xfa, 0x80,
                          0xdf, 0xe0,
                          0x91, // stack page to HRAM
                          0x76};
        memcpy(image.ram + WRAM + 0x100, code, sizeof code);
        memcpy(image.ram + IO + 0xa0, code, sizeof code);
        for (U pc : {0xc100, 0xffa0}) {
            Hot s = initial(pc);
            compare_schedule(image, s, {2, 1});
        }
    }
    for (U pc : {0xb5, 0x36e2, 0x1166, 0x2b81, 0x1d17, 0x1d44})
        for (int offset = -4; offset <= 4; ++offset) {
            Hot s = initial(pc);
            s.hl = STACK_BASE + offset;
            s.bcde = ((pc == 0x1d17 || pc == 0x1d44 ? 0x8800u : STACK_BASE - offset) << 16) | 0x0208;
            check(s, image);
        }
}

void retirement_tests(Image &image) {
    for (U room : {4, 16, 396, 400, 404, 796, 800, 804, 1360, 1364, 1368}) {
        for (U mode = 0; mode < 10; ++mode) {
            auto s = initial(0x1d9e);
            s.sp = 0xc3a0;
            s.hl = 0x98e0;
            put(s, 0, 6);
            s.frame_cycle = FRAME - room;
            s.ime = 1;
            s.ie = 7;
            s.ly = 143;
            s.dot = 56;
            status(s, 2);
            if (mode == 1)
                s.tac = 5;
            if (mode >= 2 && mode <= 5) {
                s.tima = 255;
                s.tma = 17;
                s.delay = mode - 1;
            }
            if (mode == 6)
                s.irq = 1;
            if (mode == 7) {
                s.ime = 0;
                s.ime_delay = 1;
            }
            if (mode == 8)
                s.stat |= 120;
            if (mode == 9) {
                s.ly = 153;
                status(s, 1);
            }
            compare_schedule(image, s, {1, 1});
        }
    }
    // The first row spans frame completion. A JP to itself in WRAM
    // keeps both machines running until the requested host boundary.
    Image rows;
    B *w = rows.ram + WRAM;
    w[0] = 0xc3;
    w[1] = 0;
    w[2] = 0xc0;
    rows.ram[IO + 0xbf] = 0xdf;
    rows.ram[IO + 0xc0] = 0xf0;
    w[0x1ff0] = 0;
    w[0x1ff1] = 0xc0;
    Hot t = initial(0x1d9e);
    t.hl = 0x9800;
    t.sp = 0xc3a0;
    put(t, 0, 6);
    for (U room : {4, 399, 400, 401}) {
        t.frame_cycle = FRAME - room;
        assert(check(t, rows, true) > room);
        for (U release : {0, 1, 2, 3})
            compare_schedule(rows, t, {3, release});
    }
}

void frame_tests() {
    Image image;
    B *w = image.ram + WRAM, *io = image.ram + IO;
    memcpy(io + 128, rom + 0x4bfb, 10);
    w[0xfcb] = 1;
    w[0xef] = 31;
    io[0xb8] = 1;
    // RET from DelayFrame into a WRAM self-loop. With IME clear the
    // interrupted HALT can skip one byte, so only run to that boundary.
    w[0] = 0xc3;
    w[2] = 0xc0;
    w[0x1fff] = 0xc0;
    Hot s = initial(0x20af), result;
    s.sp = 0xdffe;
    s.ie = s.ime = 1;
    U dt = check(s, image, false, &result);
    assert(dt == 24 && result.pc == 0x20b4 && result.halted);
    for (U room : {dt - 1, dt, dt + 1}) {
        Hot t = s;
        t.frame_cycle = FRAME - room;
        assert(check(t, image) == (room > dt ? dt : 0));
        t.ly = 143;
        t.dot = 456 - room;
        status(t, 0);
        for (U mode = 0; mode < 4; ++mode) {
            t.ime = mode == 0;
            t.irq = mode == 1;
            t.ime_delay = mode == 2;
            compare_schedule(image, t, {1, 1});
        }
        t.ime = 1;
        for (U release : {0, 1, 2})
            compare_schedule(image, t, {2, release});
    }
    for (U sp : {STACK_BASE + 16, 0xdff4u, 0xdff6u}) {
        Hot t = initial(0x20a2);
        t.sp = sp;
        w[sp - 0xc000 + 8] = 0xb4;
        w[sp - 0xc000 + 9] = 0x20;
        check(t, image);
    }
    // The table callback can return to a stub with room to pop three
    // register pairs but no WRAM word left for its caller's return PC.
    for (U sp : {STACK_BASE + 8, 0xdffeu, 0xdfffu, 0xe000u}) {
        Hot t = initial(0x3d97);
        t.rom1 = 7 << 14;
        t.sp = sp;
        t.a = 0;
        t.hl = 0x4b28;
        while (t.hl < 0x7fff && (*image.bus().rom(t, t.hl) != 0x09 || *image.bus().rom(t, t.hl + 1) != 0x50))
            ++t.hl;
        assert(t.hl < 0x7fff);
        Hot exit;
        assert(check(t, image, false, &exit));
        if (sp > 0xdffe)
            assert(exit.pc == 0x3da7);
    }
    // Dynamic returns into both callers, including SP at E000.
    w[0x1fff] = 4;
    for (U pc : {2, 5}) {
        w[0x1ffe] = pc;
        for (U signal : {0, 1, 255}) {
            io[0xd6] = signal;
            s.pc = 0x20b4;
            assert(check(s, image));
        }
    }
    for (U j = 0; j < 256; ++j) {
        Hot t = initial(0x1eca);
        io[0xd7] = j;
        w[0x1085] = j >> 1;
        for (U k = 0; k < 16; ++k)
            image.ram[0x1140 + k] = lo(j + k);
        for (U phase : {20, 21}) {
            t.a = phase;
            assert(check(t, image));
        }
        t = initial(0x101b);
        t.sp = 0xe000;
        w[0x135e] = j;
        w[0x136e] = 0x0e;
        w[0x136f] = 0x4b;
        assert(check(t, image));
        w[0x1728] = 1;
        assert(!check(t, image));
        w[0x1728] = 0;
        t.pc = 0x38f6;
        io[0xd5] = 7;
        io[0xf8] = io[0xb1] = j;
        Hot exit;
        assert(check(t, image, false, &exit));
        assert((exit.pc == 0x38f6) == !(j & 3));
        t.pc = 0x4b21;
        t.sp = 0xdffe;
        t.a = 0;
        w[0x100] = 1;
        w[0x102] = j;
        w[0x207] = j;
        io[0x90] = j & 252;
        assert(check(t, image));
    }
}

void tail_tests() {
    Image image;
    B *w = image.ram + WRAM, *io = image.ram + IO;
    image.bus().cold.at(offsetof(State, enabled)) = 1;
    for (U i = 0; i < 8192; ++i)
        image.cart[i] = w[i] = lo(rng());
    for (U i = 0; i < 256; ++i) {
        for (U j = 0x95; j <= 0x9e; ++j)
            io[j] = lo(rng());
        if (i % 5 == 0)
            io[0x99] = io[0x9a] = 0;
        Hot t = initial(0x7db3);
        t.rom1 = 13 << 14;
        put(t, 0, i % 6);
        put(t, 3, i % 10);
        t.frame_cycle = FRAME - 641 - rng() % 12000;
        assert(check(t, image));
        t.pc = 0x6661;
        t.rom1 = 3 << 14;
        put(t, 1, i);
        w[0x111e] = i;
        io[0x98] = i % 17;
        assert(bool(check(t, image)) == (i != 1));
        t.pc = 0x7e59;
        t.rom1 = 11 << 14;
        t.hl = 0xa100 + i;
        t.bcde = ((t.hl - i % 3) << 16) | 0x031c;
        assert(check(t, image));
        t.rom1 = 5 << 14;
        t.hl = 0xc21d + (i & 0xe0);
        t.bcde = 0xc21d0000;
        for (U pc : {0x7890, 0x78aa}) {
            t.pc = pc;
            assert(check(t, image));
        }
        t.hl = 0xc3a0;
        t.bcde = 0x98001200;
        t.rom1 = 15 << 14;
        t.frame_cycle = FRAME - 1024 - rng() % 20000;
        if (i & 1)
            t.lcdc = 0;
        for (U pc : {0x127f, 0x407f}) {
            t.pc = pc;
            assert(check(t, image));
        }
        t.pc = 0x406f;
        t.hl = 0x9800 + i;
        assert(check(t, image));
        for (U pc : {0x1166, 0xa32}) {
            t.pc = pc;
            t.hl = 0xc100;
            t.bcde = (pc == 0x1166 ? 0xc1000000u : 0x7f000000u) | (i << 16) | (i << 8) | i;
            assert(check(t, image));
        }
        for (U pc : {0x1d17, 0x1d44, 0xef7}) {
            t.pc = pc;
            t.lcdc = 0x91;
            t.hl = 0xc300 + i;
            t.bcde = (pc == 0xef7 ? 0xc3000012u : 0x98000012u) | (i << 16);
            assert(check(t, image));
        }
        t.pc = 0x4110;
        t.dot = 451;
        t.ly = 153;
        t.hl = i;
        t.frame_cycle = 0;
        check(t, image);
        for (U pc : {0x1e21, 0x1e7d}) {
            t.pc = pc;
            t.hl = 0x9800;
            put(t, 0, 1);
            for (U src : {0x4011, 0x7ff1, 0xa001, 0xbff0, 0xbff9, 0xc001, 0xdfef}) {
                t.sp = src;
                check(t, image);
            }
        }
    }
}

void random_tests(Image &image) {
    B *w = image.ram + WRAM, *io = image.ram + IO;
    for (U j = 0; j < 2048; ++j) {
        for (B &b : image.ram)
            b = lo(rng());
        poison = (j % 3 == 0 ? 0 : j % 3 == 1 ? 240 : rng() & 240);
        memcpy(io + 128, rom + 0x4bfb, 10);
        w[0xfcb] = j % 4 ? 1 : j & 255;
        w[0x15ce] = j % 2 ? 0xff : 1;
        io[0xda] = 16;
        if (j % 4 == 0)
            w[0x15ce] = 0;
        w[0x15d0] = 1;
        for (U n = 0; n < 16; ++n) {
            w[0x100 + 16 * n] = rng() % 2;
            if (rng() % 3 == 0)
                w[0x102 + 16 * n] = 255;
        }
        w[2] = 0;
        for (U n = 0; n < 8; ++n) {
            if (rng() % 2)
                w[0x26 + n] = 0;
            if (rng() % 2)
                w[0xb6 + n] = 1;
            if (rng() % 2)
                w[0x2a + n] = w[0x2e + n] = w[0x36 + n] = w[0x56 + n] = 0;
            if (rng() % 2)
                w[0x4e + n] = 0;
        }
        for (U a : {0xc1, 0xd0, 0xc6, 0xcb, 0xd7})
            io[a] = rng() % 4 ? 0 : 1;
        for (U pc : anchors) {
            Hot s = initial(pc);
            s.frame_cycle = FRAME - (1 + rng() % 10000);
            // Retain full VBlank coverage, then vary the line and mode
            // independently of the decision clock, including odd offsets.
            if (j >= 512) {
                if (j & 1)
                    s.frame_cycle = FRAME - (1 + rng() % 704);
                s.dot = rng() % 456;
                s.ly = rng() % 154;
                s.wy = lo(rng());
                s.stat = rng() % 5 ? 0 : 120;
                U low = j & 2 ? STACK_BASE : 0xd800;
                s.sp = low + rng() % (0xe001 - low);
                status(s, s.ly >= 144 ? 1 : s.dot < 80 ? 2 : s.dot < 250 ? 3 : 0);
            }
            if (pc == 0x4dee)
                s.rom1 = 6 << 14;
            if (pc == 0x4000)
                s.rom1 = 3 << 14;
            if (pc == 0x7858)
                s.rom1 = 28 << 14;
            if (pc == 0xe56)
                s.hl = 0xc104;
            if (pc == 0x4cbd) {
                s.hl = 0xc100 + (j & 255);
                put(s, 2, 0xc1);
            }
            if (pc == 0x1837) {
                s.hl = 0x4013;
                s.bcde = 0x9000007f;
            }
            if (pc == 0x19a) {
                w[0xd6b] = 0;
                w[0x1730] = 0;
            }
            if (pc == 0x15f)
                s.action = j & 15;
            if (pc == 0x3e5c)
                s.div = word(0xff00 + j);
            if (pc == 0x4ca5) {
                s.hl = 0xc100;
                s.a = j & 15;
            }
            if (pc == 0x4c49) {
                w[s.sp - 0xc000 + 5] = 0xc2;
                w[s.sp - 0xc000 + 4] = 14;
            }
            if (pc == 0x4b21)
                s.a = lo(rng());
            if (pc == 0x4b6c) {
                s.hl = 0x4098 + 3 * (rng() % 8);
                s.bcde = 0xc3004080 | ((rng() & 252) << 16);
            }
            if (pc == 0x4bcb) {
                s.a = j & 1 ? 0x90 : 0xa0;
                s.bcde = 0x4a019;
                s.hl = 0xc300 + (rng() % 40) * 4;
            }
            if (pc == 0x4bd1)
                put(s, 2, 0xc1);
            if (pc == 0x7db3)
                s.rom1 = 13 << 14;
            if (pc == 0x4110)
                s.rom1 = 15 << 14;
            if (pc == 0x1d9e || pc == 0x1e21 || pc == 0x1e7d) {
                s.hl = 0x9800 + (rng() % 16) * 16;
                s.sp = j % 2 ? 0xc3a0 : 0x5000;
            }
            if (pc == 0x3e6d)
                s.a = j % 2 ? 18 : lo(j);
            if (pc == 0x71a6)
                s.rom1 = 3 << 14;
            if (pc == 0x5568 || pc == 0x5ce9 || pc == 0x55dc) {
                s.rom1 = (pc == 0x5568 ? 2u : pc == 0x5ce9 ? 8u : 31u) << 14;
                U c = j & 3;
                put(s, 1, c);
                w[0xd6 + c] = (j >> 2) & 7;
                w[0x2a + c] = w[0x2e + c] = 0;
                w[0xe6] = j % 9;
            }
            if (pc == 0x550a || pc == 0x5c8b || pc == 0x557e || pc == 0x5825 || pc == 0x5fe4 ||
                pc == 0x5899) {
                s.rom1 = (pc == 0x550a || pc == 0x5825 ? 2u : pc == 0x5c8b || pc == 0x5fe4 ? 8u : 31u) << 14;
                put(s, 1, j & 7);
            }
            if (pc == 0x5103 || pc == 0x5131)
                s.rom1 = 2 << 14;
            if (pc == 0x5879 || pc == 0x58a7)
                s.rom1 = 8 << 14;
            if (pc == 0x5177 || pc == 0x51a5)
                s.rom1 = 31 << 14;
            if (pc == 0x5131 || pc == 0x58a7 || pc == 0x51a5)
                put(s, 1, j & 7);
            check(s, image);
        }
    }
}
int main() {
    FILE *fp = fopen("red.gb", "rb");
    assert(fp && fread(rom, 1, sizeof rom, fp) == sizeof rom);
    fclose(fp);
    Image image;
    decoder();
    countdown_tests(image);
    menu_tests(image);
    map_tests(image);
    unpack_tests(image);
    text_and_input_tests();
    audio_tests();
    handler_tests();
    stream_tests();
    edge_tests(image);
    retirement_tests(image);
    random_tests(image);
    frame_tests();
    tail_tests();
    command_tests();
    sound_tests();
    column_tests();
    bit_count_tests();
    staged_tests();
    printf("512 opcodes x 16 flags, %u prefix/guard checks, %u committed\n", tests, hits);
}
