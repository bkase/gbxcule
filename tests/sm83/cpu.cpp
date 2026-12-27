// Use the same templated decoder, bus, timer and PPU as the production
// kernel. Only CUDA intrinsics and launch dimensions have host stand-ins.
#include <algorithm>
#include <cassert>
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
#define __syncwarp(x)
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
U check(Hot s, const Image &input) {
    ++tests;
    Image actual = input, expected = input;
    auto bus = actual.bus(), ref = expected.bus();
    Hot t = s;
    U dt = red_step(s, bus);
    if (!dt) {
        assert(memcmp(&s, &t, sizeof s) == 0 && memcmp(&actual, &input, sizeof input) == 0);
        return 0;
    }
    ++hits;
    U limit = min(FRAME - t.frame_cycle, (t.stat & 120) ? t.next_dot - t.dot : until_vblank(t));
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
                fprintf(stderr, "case %u dt=%u retired=%u exit %04x/%04x byte %zu: %02x != %02x\n", tests,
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
    Hot trial = base;
    trial.trial_sp = trial.sp;
    assert(check(trial, image) > 0);
    for (U sp : {0xc4f4, 0xd09c, 0xd12d, 0xd730, 0xd807, 0xe001, 0xffff, 0}) {
        Hot s = base;
        s.sp = sp;
        assert(!check(s, image));
    }
    for (U pos :
         {WRAM + 0x109b, WRAM + 0x4f2, WRAM + 0xd6b, WRAM + 0x1730, IO + 0xb7, IO + 0xb1, IO + 0xf8}) {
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
            Image ref = image;
            ref.bus().cold.hot<true>(s);
            Image got = ref;
            U hist1 = 0, hist2 = 0;
            Device a = ref.device(), b = got.device();
            a.history = &hist1;
            b.history = &hist2;
            B action = 3;
            GbSchedule schedule{1, 1};
            emulate<true, false>(a, &action, schedule, nullptr);
            emulate<true, true>(b, &action, schedule, nullptr);
            assert(hist1 == hist2 && !memcmp(&ref, &got, sizeof got));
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
                s.sp = 0xd810 + rng() % (0xdfff - 0xd810);
                status(s, s.ly >= 144 ? 1 : s.dot < 80 ? 2 : s.dot < 250 ? 3 : 0);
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
    edge_tests(image);
    retirement_tests(image);
    random_tests(image);
    printf("512 opcodes x 16 flags, %u prefix/guard checks, %u committed\n", tests, hits);
}
