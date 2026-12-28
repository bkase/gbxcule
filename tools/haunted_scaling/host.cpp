// Compile Blood's single-lane emulator on the CPU for deterministic trace replay.
// The generated include ends before the first rendering kernel.
#include <algorithm>
#include <cstdint>
using std::min;
using std::max;
#define __device__
#define __global__
#define __forceinline__ inline
#define __syncwarp(mask) ((void)0)
#define __ldg(pointer) (*(pointer))
#define __ffs(value) __builtin_ffs(value)
#define atomicAdd(pointer, value) (*(pointer) += (value))
constexpr struct { unsigned int x; } blockIdx{}, blockDim{}, threadIdx{};
static inline uint32_t __funnelshift_rc(uint32_t a, uint32_t b, uint32_t shift) {
    return ((uint64_t(b) << 32) | a) >> shift;
}
static inline uint32_t __byte_perm(uint32_t a, uint32_t b, uint32_t sel) {
    uint64_t word = (uint64_t(b) << 32) | a;
    uint32_t result = 0;
    for (int i = 0; i < 4; ++i) {
        unsigned index = (sel >> (i * 4)) & 7;
        result |= ((word >> (index * 8)) & 255) << (8 * i);
    }
    return result;
}
struct uint4 {uint32_t a,b,c,d;};
#include "emulate.inc"
} // namespace

extern "C" int h3_step(const B *rom, B *ram, B *cart, B *serial, U *planes, B action) {
    U trapped = 0;
    Device v{rom, nullptr, 64, 3, 0, 32768, 1, planes, &trapped, ram, cart, serial,
             nullptr, nullptr, nullptr, nullptr};
    emulate<true>(v, &action, {24, 8, 0, 0, 0, 0}, nullptr, 1);
    return trapped;
}

extern "C" int h3_advance(const B *rom, B *ram, B *cart, B *serial, U *planes,
                       const B *actions, int n) {
    int traps = 0;
    #pragma omp parallel for reduction(+:traps) schedule(dynamic,8)
    for (int i=0; i<n; ++i) {
        traps += h3_step(rom, ram + RAM*i, cart + 32768*i, serial + SERIAL*i,
                      planes + WORDS*i, actions[i]);
    }
    return traps;
}

// Isolated instruction cost, without video bus arbitration or interrupts.
// The only supplied machine data are the PPU and private control bytes.
extern "C" int h3_probe(const B *rom, const B *maps, const B *sprites,
                        const B *regs, B *out, int bytes) {
    if (bytes < 0 || bytes > 2048) return -3;
    B ram[RAM]{}, cart[8192]{};
    std::copy_n(maps, 2048, ram + 6144);
    std::copy_n(sprites, 160, ram + OAM);
    std::copy_n(regs, 12, ram + IO + 0x40);
    std::copy_n(out, bytes, cart + 0x1800);
    U planes[WORDS]{};
    planes[offsetof(State, enabled) / 4] = 1;
    Device v{rom, nullptr, 2, 3, 0, 8192, 1, planes, nullptr, ram, cart, nullptr,
             nullptr, nullptr, nullptr, nullptr};
    Bus<false> bus{v, ram, cart, nullptr, {planes, 1}};
    Hot s{};
    s.rom1 = 0x4000;
    s.lcdc = regs[0];
    s.wy = regs[10];
    U ticks = 0;
    while (ticks < 64000) {
        U instruction = bus.instruction(s), op = lo(instruction);
        if (op == 0x76) {
            std::copy_n(cart + 0x1800, bytes, out);
            return ticks / 4;
        }
        Store pending;
        U cycles = execute(s, bus, op, instruction >> 8, pending);
        if (!cycles) return -1;
        pending.commit(s, bus);
        ticks += cycles;
    }
    return -2;
}
