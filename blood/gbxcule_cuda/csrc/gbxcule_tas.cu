// Standalone MBC3 TAS interpreter. The SM83 register file, ALU, store queue
// and x/y/z decoder below are adapted from gbxcule_cuda.cu. This scheduler
// targets PyBoy 2.6.1 DMG with sound emulation off, independently of ABI v7.
#include "gbxcule_tas.h"
#include <cuda_runtime.h>
#include <algorithm>
#include <memory>
#include <new>
#include <vector>

namespace {
using B = uint8_t;
using U = uint32_t;
using Wide = uint64_t;
constexpr U RAM = 16896, WRAM = 8192, OAM = 16384, IO = 16640;
constexpr U FRAME = 70224, Z = 128, N = 64, H = 32, C = 16;
#define D __device__ __forceinline__

D U lo(U x) { return x & 255; }
D U word(U x) { return x & 65535; }
D U zflag(U x) { return x == 0 ? Z : 0; }
D U relative(U pc, U d) { return word(pc + (d ^ 128) - 128); }

struct Cpu {
    U pc, sp, a, f, bcde, hl;
    U ime, halted;
};

struct Store {
    U addr = 0, data = 0, count = 0, step = 1;
    D void byte(U a, U x) {
        addr = a;
        data = x;
        count = 1;
    }
    D void push(Cpu &s, U x) {
        s.sp = word(s.sp - 2);
        addr = s.sp + 1;
        data = (x >> 8) | (x << 8);
        count = 2;
        step = ~0u;
    }
};

// A cycle cut can fall before an operand read, before a delayed bus write,
// or before retirement. Snapshot these phases along with the rest of the DMG.
struct Pending {
    U code, head, write_delay, tail, instruction;
    Store store;
    Cpu after;
};

struct Hot : Cpu {
    Wide cycles, instructions;
    U frame, clock, next, div, timer_phase, serial_left;
    U ie : 8, irq : 8, action : 8, boot : 1, enabled : 1, selected : 3;
    U tac : 8, tima : 8, tma : 8, ram_bank : 8;
    U lcdc : 8, lyc : 8, ly : 8, stat : 8;
    U rom_bank, boundary, transition;
    U regions, first_pc, first_frame, non_rom, sp_min, sp_max, trapped, trap_opcode;
};

struct alignas(16) Machine {
    B ram[RAM], cart[TAS_CART];
    Hot cpu;
    Pending pending;
};
static_assert(sizeof(TasTelemetry) == 72 && sizeof(Machine) % 16 == 0);

struct Cartridge {
    const B *rom, *boot;
    U banks;
};

// PyBoy latches CF for unselected lines and reports bits 4/5 as zero.
// Keep the row select separately. P14 selects directions, P15 selects buttons.
D U joyp(U mask, U select) {
    U lines = ((select & 1) ? 0 : mask >> 4) | ((select & 2) ? 0 : mask);
    return 0xcf ^ (lines & 15);
}

struct Bus {
    Cartridge game;
    B *ram, *cart;

    D const B *rom(const Hot &s, U a) const {
        return game.rom + (a < 0x4000 ? 0 : s.rom_bank * 16384) + (a & 16383);
    }
    D U read(const Hot &s, U a) const {
        a = word(a);
        if (a >= 0xc000 && a < 0xfe00) return ram[WRAM + (a & 8191)];
        if (a >= 0xff80 && a < 0xffff) return ram[IO + lo(a)];
        if (a < 0x8000)
            return s.boot && a < 256 ? __ldg(game.boot + a) : __ldg(rom(s, a));
        if (a < 0xa000) return ram[a & 8191];
        if (a < 0xc000)
            return s.enabled && s.ram_bank < 4 ? cart[s.ram_bank * 8192 + (a & 8191)] : 255;
        switch (a) {
        case 0xff00: return s.selected ? joyp(s.action, s.selected - 1) : 0;
        case 0xff04: return s.div >> 8;
        case 0xff05: return s.tima;
        case 0xff06: return s.tma;
        case 0xff07: return s.tac;
        case 0xff0f: return s.irq;
        case 0xff40: return s.lcdc;
        case 0xff41: return s.stat;
        case 0xff44: return s.ly;
        case 0xff45: return s.lyc;
        case 0xffff: return s.ie;
        default: return ram[OAM + (a & 511)];
        }
    }
    D U instruction(const Hot &s) const {
        U pc = s.pc;
        if (pc < 0x8000 && (pc & 16383) <= 16381 && !(s.boot && pc < 256)) {
            U offset = pc & 3;
            const U *p = reinterpret_cast<const U *>(rom(s, pc & ~3u));
            U first = __ldg(p), second = offset >= 2 ? __ldg(p + 1) : 0;
            return __funnelshift_rc(first, second, offset * 8) & 0xffffff;
        }
        return read(s, pc) | (read(s, pc + 1) << 8) | (read(s, pc + 2) << 16);
    }
    D void write(Hot &s, U a, U x) const {
        a = word(a);
        x = lo(x);
        if (a >= 0xc000 && a < 0xfe00) {
            ram[WRAM + (a & 8191)] = x;
        } else if (a >= 0xff80 && a < 0xffff) {
            ram[IO + lo(a)] = x;
        } else if (a < 0x8000) {
            if (a < 0x2000) s.enabled = (x & 15) == 10;
            else if (a < 0x4000) s.rom_bank = max(1u, x & 127) & (game.banks - 1);
            else if (a < 0x6000) s.ram_bank = x >= 8 && x <= 12 ? x : x & 3;
        } else if (a < 0xa000) {
            ram[a & 8191] = x;
        } else if (a < 0xc000) {
            if (s.enabled && s.ram_bank < 4) cart[s.ram_bank * 8192 + (a & 8191)] = x;
        } else if (a < 0xff10 || a >= 0xff40) {
            switch (a) {
            case 0xff00: s.selected = 1 + ((x >> 4) & 3); break;
            case 0xff01: break; // disconnected link
            case 0xff02:
                ram[IO + 2] = x;
                s.serial_left = (x & 129) == 129 ? 1024 : 0;
                break;
            case 0xff04: s.div = s.timer_phase = 0; break;
            case 0xff05: s.tima = x; break;
            case 0xff06: s.tma = x; break;
            case 0xff07: s.tac = x & 7; break;
            case 0xff0f: s.irq = x; break;
            case 0xff40:
                if ((s.lcdc ^ x) & 128) {
                    s.transition = 1;
                    s.clock = s.ly = 0;
                    s.stat &= 252;
                }
                s.lcdc = x;
                break;
            case 0xff41: s.stat = (s.stat & 135) | (x & 120); break;
            case 0xff44: break;
            case 0xff45: s.lyc = x; break;
            case 0xff46:
                if (x >= 0xc0 && x < 0xfe) {
                    const B *src = ram + WRAM + ((x & 31) << 8);
#pragma unroll
                    for (U i = 0; i < 10; ++i)
                        reinterpret_cast<uint4 *>(ram + OAM)[i] = reinterpret_cast<const uint4 *>(src)[i];
                } else {
#pragma unroll 1
                    for (U i = 0; i < 160; ++i) ram[OAM + i] = read(s, x * 256 + i);
                }
                break;
            case 0xff50:
                if (s.boot && (x == 1 || x == 17)) s.boot = 0;
                else ram[IO + 80] = x;
                break;
            case 0xffff: s.ie = x; break;
            default: ram[OAM + (a & 511)] = x;
            }
        }
    }
    D void commit(Hot &s, Store st) const {
#pragma unroll 1
        while (st.count) {
            write(s, st.addr, st.data);
            --st.count;
            st.addr += st.step;
            st.data >>= 8;
        }
    }
};

D U hl(const Cpu &s) {
    return s.hl;
}
D U pair(const Cpu &s, U id, bool af = false) {
    U p = id & 1 ? s.bcde >> 16 : word(s.bcde);
    U last = af ? (s.a << 8) | s.f : s.sp;
    return id < 2 ? p : id == 2 ? s.hl : last;
}
D void set_pair(Cpu &s, U id, U v, bool af = false) {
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
D bool condition(const Cpu &s, U id) {
    return bool(s.f & (id < 2 ? Z : C)) == bool(id & 1);
}
D U get(const Cpu &s, U reg) {
    // Encoding order B,C,D,E,H,L,(HL),A. Flip the low bit to select
    // the high byte first in each pair. Code 6 uses the bus instead.
    U src = reg < 4 ? s.bcde : s.hl | (s.a << 16);
    return lo(src >> (((reg ^ 1) & 3) * 8));
}
D U live_operand(const Cpu &s, U reg) {
    // For LD and ALU sources, select one byte from C B E D | L H A 0.
    // A is a byte, so selector 7 supplies three zero extension bytes.
    // The low selector flips the pair order. Code 6 reads memory instead.
    U high = __byte_perm(s.hl, s.a, 0x5410);
    return __byte_perm(s.bcde, high, 0x7771 ^ reg);
}
D void put(Cpu &s, U reg, U v) {
    U shift = ((reg ^ 1) & 3) * 8;
    U mask = ~(255u << shift);
    s.bcde = reg < 4 ? (s.bcde & mask) | (v << shift) : s.bcde;
    s.hl = (reg & 6) == 4 ? (s.hl & mask) | (v << shift) : s.hl;
    s.a = reg == 7 ? v : s.a;
}
D void alu(Cpu &s, U op, U v) {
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
D U rotate(Cpu &s, U op, U v) {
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
D void misc(Cpu &s, U op) {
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

// Route data loads through one copy of the bus decoder. Never read memory
// on HALT or an untaken RET.
D U pre_read(const Hot &s, const Bus &bus, U op, U imm) {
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

// SM83 x/y/z decode. Operand reads and writes are scheduled separately.
D U execute(Cpu &s, U op, U imm, U data, Store &store) {
    s.pc = word(s.pc + 1);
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
    if (op >= 0x40 && op < 0xc0) {
        if (op == 0x76) {
            s.pc = word(s.pc - 1);
            s.halted = 1;
            return 4;
        }
        U v = z == 6 ? data : live_operand(s, z);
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
            if (y == 2) { byte(); return 4; } // STOP on DMG
            U off = byte();
            if (y != 3 && !condition(s, y & 3)) return 8;
            s.pc = relative(s.pc, off);
            return 12;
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
                s.a = data;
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
            U value;
            if (z == 6)
                value = byte();
            else {
                U v = y == 6 ? data : get(s, y);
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
        U v = data;
        s.sp = word(s.sp + 2);
        if (z && !q) {
            set_pair(s, p, v, true);
            return 12;
        }
        s.pc = v;
        if (op == 0xd9) {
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
            s.a = data;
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
            s.ime = y == 7;
            return 4;
        }
        if (y != 1) return 0;
        U cb = byte(), reg = cb & 7, bit = (cb >> 3) & 7;
        U v = reg == 6 ? data : get(s, reg);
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

D U period(U tac) { return 16u << (((tac - 1) & 3) * 2); }

D void set_line(Hot &s) {
    U mode = s.ly < 144 ? 2 : 1;
    bool match = s.ly == s.lyc;
    if ((match && (s.stat & 64)) || (mode == 2 && (s.stat & 32)) ||
        (s.ly == 144 && (s.stat & 16))) s.irq |= 2;
    if (s.ly == 144) s.irq |= 1;
    s.next += mode == 2 ? 80 : 456;
    s.stat = (s.stat & 248) | (match << 2) | mode;
}

// next is an absolute LCD mode boundary in the current frame. All CPU
// operations are shorter than a mode, and HALT stops at the next event.
D void advance(Hot &s, const Bus &bus, U dt) {
    s.cycles += dt;
    s.div = word(s.div + dt);
    if (s.tac & 4) {
        s.timer_phase += dt;
        U p = period(s.tac);
        while (s.timer_phase >= p) {
            s.timer_phase -= p;
            if (++s.tima == 0) {
                s.tima = s.tma;
                s.irq |= 4;
            }
        }
    }
    if (s.serial_left) {
        s.serial_left -= min(dt, s.serial_left);
        if (!s.serial_left) {
            bus.ram[IO + 2] &= 128;
            s.irq |= 8;
        }
    }
    s.clock += dt;
    if (s.clock < s.next || s.transition) return;
    if (!(s.lcdc & 128)) {
        s.clock -= FRAME;
        s.boundary = 1;
    } else if ((s.stat & 3) == 2) {
        s.stat |= 3;
        s.next += 170;
    } else if ((s.stat & 3) == 3) {
        s.stat &= 252;
        s.next += 206;
        if (s.stat & 8) s.irq |= 2;
    } else {
        if (++s.ly == 154) {
            s.ly = s.next = 0;
            s.clock -= FRAME;
            s.boundary = 1;
        }
        set_line(s);
    }
}

D void retire(Hot &s) {
    // FF40 off counts the cycles after the write. FF40 on resets the
    // clock at the end of that instruction. Both end PyBoy.tick(1).
    if (s.transition) {
        s.transition = 0;
        s.boundary = 1;
        s.next = FRAME;
        if (s.lcdc & 128) {
            s.clock = s.next = 0;
            set_line(s);
        }
    }
    s.sp_min = min(s.sp_min, s.sp);
    s.sp_max = max(s.sp_max, s.sp);
    s.frame += s.boundary;
    s.boundary = 0;
}

D void record_pc(Hot &s, U pc, bool retired = true) {
    if (pc < 0x8000) {
        s.regions |= 1u << (pc >> 14);
        return;
    }
    if (pc >= 0xff80 && pc <= 0xff8a) return; // Red's standard OAM DMA routine
    if (pc < 0xfe00) s.regions |= 1u << ((pc >> 13) - 2);
    else if (pc < 0xfea0) s.regions |= 64;
    else if (pc > 0xff8a && pc < 0xffff) s.regions |= 128;
    if (!s.non_rom) {
        s.first_pc = pc;
        s.first_frame = s.frame;
    }
    // A fault still establishes a destination, but did not retire an opcode.
    if (retired) ++s.non_rom;
}

D U halt_time(const Hot &s) {
    U dt = s.next - s.clock;
    if (s.serial_left) dt = min(dt, s.serial_left);
    if (s.tac & 4) dt = min(dt, (256 - s.tima) * period(s.tac) - s.timer_phase);
    return max(4u, dt);
}

// The CPU-visible access offsets of PyBoy 2.6.1, in T-cycles. A read/modify/
// write through HL has a second access four cycles after the first.
D U read_offset(U op, U imm) {
    if (op == 0xfa || op == 0xea) return 8;
    if (op == 0xf0 || op == 0xe0 || op == 0x36 || (op == 0xcb && (imm & 7) == 6)) return 4;
    return 0;
}

// Only cycle stepping or a previously interrupted operation needs the
// suspend path. Frame stepping keeps the decoder and clocks in registers.
template <bool precise, typename Access>
D void operation(Hot &s, const Access &bus, Pending &saved, U budget) {
    Store store;
    Cpu after = s;
    U tail = 0, delay = 0, instruction = 0, code = 0, head = 0;
    if (precise && saved.tail) {
        tail = saved.tail;
        delay = saved.write_delay;
        instruction = saved.instruction;
        store = saved.store;
        after = saved.after;
    } else {
        U pending = s.ie & s.irq & 31;
        if (precise && saved.head) {
            code = saved.code;
            head = saved.head;
        } else if (pending && s.ime) {
            U bit = pending & -pending;
            s.irq ^= bit;
            after.ime = after.halted = 0;
            store.push(after, word(s.pc + s.halted));
            after.pc = 0x40 + 8 * (__ffs(bit) - 1);
            tail = 20;
        } else if (s.halted && !pending) {
            // With no STAT, timer or serial events, skip directly to the
            // line change at VBlank or frame end. Leave partial cycle steps
            // scalar so a cut still exposes the actual intermediate mode.
            if (!precise && (s.lcdc & 128) && !(s.stat & 120) && !(s.tac & 4) && !s.serial_left) {
                U line = s.ly < 144 ? 144 : 154;
                s.ly = line - 1;
                s.next = line * 456;
                s.stat &= 252;
            }
            tail = halt_time(s);
        } else {
            if (s.halted) {
                s.pc = after.pc = word(s.pc + 1);
                s.halted = after.halted = 0;
            }
            code = bus.instruction(s);
            head = read_offset(lo(code), code >> 8);
        }

        if (!tail) {
            if (head) {
                if (precise && budget < head) {
                    advance(s, bus, budget);
                    saved.code = code;
                    saved.head = head - budget;
                    return;
                }
                advance(s, bus, head);
                budget -= head;
            }
            U op = lo(code), imm = code >> 8;
            U data = pre_read(s, bus, op, imm);
            U length = execute(after, op, imm, data, store);
            if (!length) {
                s.trapped = 1;
                s.trap_opcode = op;
                return;
            }
            instruction = 1;
            tail = length - read_offset(op, imm);
            if (op == 0x34 || op == 0x35 || (op == 0xcb && store.count)) delay = 4;
            // Publish a battery write at instruction retirement. A power
            // cut before completion must not leak the next SRAM byte.
            if (precise && store.count && store.addr >= 0xa000 && store.addr < 0xc000)
                delay = tail;
        }
    }
    if (delay) {
        U dt = precise ? min(delay, budget) : delay;
        advance(s, bus, dt);
        budget -= dt;
        delay -= dt;
        tail -= dt;
    }
    if (!delay && store.count) {
        bus.commit(s, store);
        store = {};
    }
    if (precise && budget < tail) {
        if (budget) advance(s, bus, budget);
        saved = {0, 0, delay, tail - budget, instruction, store, after};
        return;
    }
    if (tail) advance(s, bus, tail);
    if (instruction) {
        record_pc(s, s.pc);
        ++s.instructions;
    }
    static_cast<Cpu &>(s) = after;
    retire(s);
    if (precise) saved = {};
}

D void buttons(Hot &s, U mask) {
    if (mask & ~s.action) s.irq |= 16;
    s.action = mask;
}

template <bool by_cycles>
__global__ void emulate(Machine *machines, Cartridge cart, U count, const B *masks, U stride,
                        U amount, const U *lengths = nullptr) {
    U id = blockIdx.x * blockDim.x + threadIdx.x;
    if (id >= count) return;
    if (lengths) amount = lengths[id];
    if (!amount) return;
    Machine &m = machines[id];
    Hot s = m.cpu;
    if (s.trapped) return;
    Bus bus{cart, m.ram, m.cart};
    buttons(s, masks[id]);
    // A cycle cut through HALT can leave an idle interval aimed at the next
    // device event. An intervening key press can wake it earlier. Never
    // discard an in-flight interrupt entry (after.halted is false there).
    if (s.halted && (s.ie & s.irq & 31) && m.pending.tail && m.pending.after.halted)
        m.pending = {};
    if constexpr (by_cycles) {
        Wide end = s.cycles + amount;
        while (!s.trapped && s.cycles < end)
            operation<true>(s, bus, m.pending, U(end - s.cycles));
    } else {
        U first = s.frame;
        if (m.pending.head || m.pending.tail)
            operation<true>(s, bus, m.pending, ~0u);
        while (!s.trapped && s.frame - first < amount) {
            U frame = s.frame;
            if (stride && frame != first) buttons(s, masks[size_t(frame - first) * stride + id]);
            do {
                operation<false>(s, bus, m.pending, ~0u);
            } while (!s.trapped && frame == s.frame);
        }
    }
    if (s.trapped) record_pc(s, s.pc, false);
    m.cpu = s;
}

// Logging is compiled out of the main emulator. The precise scheduler
// publishes battery stores at retirement, including writes on a tick edge.
struct JournalBus : Bus {
    TasWrite *out;
    U capacity;
    mutable U used;

    D void append(const Hot &s, uint16_t address, B before, B after) const {
        if (++used < capacity) out[used] = {s.cycles, s.frame, address, before, after};
    }
    D void commit(Hot &s, Store st) const {
        while (st.count--) {
            U a = word(st.addr);
            if (a >= 0xa000 && a < 0xc000 && s.enabled && s.ram_bank < 4) {
                U offset = s.ram_bank * 8192 + (a & 8191);
                append(s, offset, cart[offset], lo(st.data));
            }
            write(s, a, st.data);
            st.addr += st.step;
            st.data >>= 8;
        }
    }
};

__global__ void journal(Machine *machines, Cartridge game, U n, B mask, U frames,
                        U capacity, TasWrite *records) {
    U i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    Machine &m = machines[i];
    Hot s = m.cpu;
    JournalBus bus{{game, m.ram, m.cart}, records + size_t(i) * capacity, capacity, 0};
    buttons(s, mask);
    if (s.halted && (s.ie & s.irq & 31) && m.pending.tail && m.pending.after.halted)
        m.pending = {};
    U first = s.frame;
    while (!s.trapped && s.frame - first < frames) {
        U frame = s.frame;
        do {
            operation<true>(s, bus, m.pending, ~0u);
        } while (!s.trapped && frame == s.frame);
        if (frame != s.frame) bus.append(s, 0xffff, 0, 0);
    }
    bus.out[0] = {bus.used, 0, 0, 0, 0};
    if (s.trapped) record_pc(s, s.pc, false);
    m.cpu = s;
}

__global__ void peek_wram(const Machine *machines, const U *addresses, U width, B *out) {
    for (U j = threadIdx.x; j < width; j += blockDim.x)
        out[blockIdx.x * width + j] = machines[blockIdx.x].ram[WRAM + addresses[j] - 0xc000];
}

__global__ void reset(Machine *machines, const U *indices, const B *cart, U rows, bool keep) {
    U i = blockIdx.x, lane = threadIdx.x;
    Machine &m = machines[indices ? indices[i] : i];
    auto *words = reinterpret_cast<uint4 *>(&m);
    constexpr U start = RAM / 16, end = start + TAS_CART / 16;
    for (U j = lane; j < sizeof(Machine) / 16; j += blockDim.x) {
        if (j < start || j >= end) words[j] = {};
        else if (!keep)
            words[j] = rows ? reinterpret_cast<const uint4 *>(cart)[(rows == 1 ? 0 : i) * (TAS_CART / 16) + j - start]
                            : uint4{};
    }
    __syncthreads();
    if (!lane) {
        m.cpu.boot = m.cpu.rom_bank = 1;
        m.cpu.sp_min = 65535;
        m.cpu.next = FRAME;
        m.cpu.stat = 0x80;
        m.ram[IO + 1] = 255;
        m.ram[IO + 71] = 252;
        m.ram[IO + 72] = m.ram[IO + 73] = 255;
        m.pending.store.step = 1;
    }
}

__global__ void transfer(Machine *dst, const Machine *src, const U *sources, const U *destinations) {
    U i = blockIdx.x;
    const auto *in = reinterpret_cast<const uint4 *>(&src[sources[i]]);
    auto *out = reinterpret_cast<uint4 *>(&dst[destinations ? destinations[i] : i]);
    for (U j = threadIdx.x; j < sizeof(Machine) / 16; j += blockDim.x) out[j] = in[j];
}

__global__ void read_bus(Machine *env, Cartridge cart, B *out) {
    U addr = blockIdx.x * blockDim.x + threadIdx.x;
    Bus bus{cart, env->ram, env->cart};
    out[addr] = bus.read(env->cpu, addr);
}

__global__ void summarize(const Machine *machines, TasTelemetry *out, U count) {
    U i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= count) return;
    const Hot &s = machines[i].cpu;
    const B *w = machines[i].ram + WRAM;
    TasTelemetry &t = out[i];
    t.cycles = s.cycles;
    t.instructions = s.instructions;
    t.frame = s.frame;
    t.pc = s.pc;
    t.sp = s.sp;
    t.af = (s.a << 8) | s.f;
    t.bc = word(s.bcde);
    t.de = s.bcde >> 16;
    t.hl = s.hl;
    t.first_non_rom_pc = s.first_pc;
    t.first_non_rom_frame = s.first_frame;
    t.non_rom_instrs = s.non_rom;
    t.sp_min = s.instructions ? s.sp_min : s.sp;
    t.sp_max = s.sp_max;
    t.pc_region_mask = s.regions;
    t.trapped = s.trapped;
    t.trap_opcode = s.trap_opcode;
    t.rom_bank = s.rom_bank;
    t.cur_map = w[0x135e];
    t.x = w[0x1362];
    t.y = w[0x1361];
    t.party_count = w[0x1163];
    t.bag_count = w[0x131d];
    t.badges = w[0x1356];
    t.hof_flag = w[0x15a2];
    t.text_box_id = w[0x1125];
    t.menu_cursor = w[0xc26];
    t.menu_swap = w[0xc35];
    t.save_status = w[0x1088];
    t.credits_mons = w[0xd3e];
    U bits = 0;
    for (U j = 0x1747; j < 0x1887; ++j) bits += __popc(w[j]);
    t.event_bits_set = bits;
    // FNV-1a over menu state and the contiguous gameplay/event range.
    Wide hash = 14695981039346656037ULL;
    for (U j = 0xc00; j < 0xc40; ++j) hash = (hash ^ w[j]) * 1099511628211ULL;
    for (U j = 0x1000; j < 0x1887; ++j) hash = (hash ^ w[j]) * 1099511628211ULL;
    t.wram_hash = hash;
}
} // namespace

#define CHECK(expr) do { int error = (expr); if (error) return error; } while (0)

struct TasEngine {
    U count, slots;
    size_t scratch_size = 0;
    cudaStream_t stream = nullptr;
    Machine *machines = nullptr, *pool = nullptr;
    B *images = nullptr, *scratch = nullptr;
    U *indices = nullptr;
    Cartridge game{};
    std::vector<B> occupied, seen;

    ~TasEngine() {
        if (stream) cudaStreamSynchronize(stream);
        cudaFree(scratch);
        cudaFree(indices);
        cudaFree(images);
        cudaFree(pool);
        cudaFree(machines);
        if (stream) cudaStreamDestroy(stream);
    }
    int reserve(size_t size) {
        if (size <= scratch_size) return cudaSuccess;
        CHECK(cudaFree(scratch));
        scratch = nullptr;
        scratch_size = 0;
        CHECK(cudaMalloc(&scratch, size));
        scratch_size = size;
        return cudaSuccess;
    }
    int upload(void *dst, const void *src, size_t bytes) {
        return cudaMemcpyAsync(dst, src, bytes, cudaMemcpyHostToDevice, stream);
    }
    int download(void *dst, const void *src, size_t bytes) {
        CHECK(cudaMemcpyAsync(dst, src, bytes, cudaMemcpyDeviceToHost, stream));
        return cudaStreamSynchronize(stream);
    }
    int finish() {
        CHECK(cudaGetLastError());
        return cudaStreamSynchronize(stream);
    }
    bool unique(const U *ids, U n, U limit) {
        if (!n || n > limit) return false;
        if (!ids) return n == limit;
        std::fill_n(seen.begin(), limit, 0);
        for (U i = 0; i < n; ++i) {
            if (ids[i] >= limit || seen[ids[i]]) return false;
            seen[ids[i]] = 1;
        }
        return true;
    }
    int reset_batch(const U *ids, U n, const B *cart, U rows, bool keep) {
        if (!unique(ids, n, count) || (rows && (!cart || (rows != 1 && rows != n))))
            return cudaErrorInvalidValue;
        if (rows) {
            size_t bytes = size_t(rows) * TAS_CART;
            CHECK(reserve(bytes));
            CHECK(upload(scratch, cart, bytes));
        }
        if (ids) CHECK(upload(indices, ids, n * sizeof(U)));
        reset<<<n, 128, 0, stream>>>(machines, ids ? indices : nullptr, scratch, rows, keep);
        return finish();
    }
    int copy(const U *src, const U *dst, U n, bool save) {
        if (!src || !unique(dst, n, save ? slots : count)) return cudaErrorInvalidValue;
        for (U i = 0; i < n; ++i)
            if (save ? src[i] >= count : src[i] >= slots || !occupied[src[i]]) return cudaErrorInvalidValue;
        CHECK(upload(indices, src, n * sizeof(U)));
        if (dst) CHECK(upload(indices + n, dst, n * sizeof(U)));
        transfer<<<n, 128, 0, stream>>>(save ? pool : machines, save ? machines : pool,
                                        indices, dst ? indices + n : nullptr);
        CHECK(finish());
        if (save)
            for (U i = 0; i < n; ++i) occupied[dst ? dst[i] : i] = 1;
        return cudaSuccess;
    }
};

extern "C" int gb_tas_create(TasEngine **out, U count, U slots, const B *rom, size_t size, const B *boot) {
    if (!out || !count || count > 32768 || slots > 32768 || !rom || !boot ||
        size < 32768 || size > 2097152 || (size & (size - 1)) || rom[0x147] != 0x13 || rom[0x149] != 3)
        return cudaErrorInvalidValue;
    *out = nullptr;
    std::unique_ptr<TasEngine> h(new (std::nothrow) TasEngine);
    if (!h) return cudaErrorMemoryAllocation;
    h->count = count;
    h->slots = slots;
    try {
        h->occupied.resize(slots);
        h->seen.resize(std::max(count, slots));
    } catch (const std::bad_alloc &) {
        return cudaErrorMemoryAllocation;
    }
    CHECK(cudaStreamCreateWithFlags(&h->stream, cudaStreamNonBlocking));
    CHECK(cudaMalloc(&h->machines, size_t(count) * sizeof(Machine)));
    if (slots) CHECK(cudaMalloc(&h->pool, size_t(slots) * sizeof(Machine)));
    CHECK(cudaMalloc(&h->images, size + TAS_BOOT));
    CHECK(cudaMalloc(&h->indices, 2 * std::max(count, slots) * sizeof(U)));
    CHECK(h->reserve(std::max<size_t>(TAS_BUS, count * sizeof(TasTelemetry))));
    h->game = {h->images, h->images + size, U(size >> 14)};
    CHECK(h->upload(h->images, rom, size));
    CHECK(h->upload(h->images + size, boot, TAS_BOOT));
    CHECK(h->reset_batch(nullptr, count, nullptr, 0, false));
    *out = h.release();
    return cudaSuccess;
}
extern "C" void gb_tas_destroy(TasEngine *h) { delete h; }
extern "C" const char *gb_tas_error(int code) { return cudaGetErrorString(cudaError_t(code)); }
extern "C" size_t gb_tas_state_bytes() { return sizeof(Machine); }
extern "C" size_t gb_tas_device_bytes(TasEngine *h) {
    if (!h) return 0;
    return size_t(h->count + h->slots) * sizeof(Machine) + h->game.banks * 16384 + TAS_BOOT +
           2 * std::max(h->count, h->slots) * sizeof(U) + h->scratch_size;
}
extern "C" int gb_tas_reset_cold(TasEngine *h, const U *ids, U n, const B *cart, U rows) {
    return h ? h->reset_batch(ids, n, cart, rows, false) : cudaErrorInvalidValue;
}
extern "C" int gb_tas_power_cycle(TasEngine *h, const U *ids, U n) {
    return h ? h->reset_batch(ids, n, nullptr, 0, true) : cudaErrorInvalidValue;
}
extern "C" int gb_tas_snapshot_to_pool(TasEngine *h, const U *envs, const U *slots, U n) {
    return h && slots ? h->copy(envs, slots, n, true) : cudaErrorInvalidValue;
}
extern "C" int gb_tas_restore_from_pool(TasEngine *h, const U *slots, const U *envs, U n) {
    return h && envs ? h->copy(slots, envs, n, false) : cudaErrorInvalidValue;
}
extern "C" int gb_tas_fork(TasEngine *h, const U *slots) {
    return h ? h->copy(slots, nullptr, h->count, false) : cudaErrorInvalidValue;
}
extern "C" int gb_tas_step_frames(TasEngine *h, const B *masks, U rows, U frames) {
    if (!h || !masks || !frames || (rows != 1 && rows != frames)) return cudaErrorInvalidValue;
    size_t bytes = size_t(h->count) * rows;
    CHECK(h->reserve(bytes));
    CHECK(h->upload(h->scratch, masks, bytes));
    emulate<false><<<(h->count + 127) / 128, 128, 0, h->stream>>>(
        h->machines, h->game, h->count, h->scratch, rows == 1 ? 0 : h->count, frames);
    return h->finish();
}
extern "C" int gb_tas_step_cycles(TasEngine *h, const B *masks, U cycles) {
    if (!h || !masks || !cycles) return cudaErrorInvalidValue;
    CHECK(h->upload(h->scratch, masks, h->count));
    emulate<true><<<(h->count + 127) / 128, 128, 0, h->stream>>>(
        h->machines, h->game, h->count, h->scratch, 0, cycles);
    return h->finish();
}
extern "C" int gb_tas_play(TasEngine *h, const B *masks, U rows, const U *lengths, U n, int cycles) {
    if (!h || !n || n > h->count || !masks || !lengths || !rows || (cycles && rows != 1))
        return cudaErrorInvalidValue;
    if (rows != 1 && *std::max_element(lengths, lengths + n) > rows) return cudaErrorInvalidValue;
    size_t bytes = size_t(n) * rows;
    CHECK(h->reserve(bytes));
    CHECK(h->upload(h->scratch, masks, bytes));
    CHECK(h->upload(h->indices, lengths, n * sizeof(U)));
    if (cycles)
        emulate<true><<<(n + 127) / 128, 128, 0, h->stream>>>(
            h->machines, h->game, n, h->scratch, 0, 0, h->indices);
    else
        emulate<false><<<(n + 127) / 128, 128, 0, h->stream>>>(
            h->machines, h->game, n, h->scratch, rows == 1 ? 0 : n, 0, h->indices);
    return h->finish();
}
extern "C" int gb_tas_peek_wram(TasEngine *h, const U *addresses, U width, B *out) {
    if (!h || !addresses || !width || width > 8192 || !out) return cudaErrorInvalidValue;
    for (U j = 0; j < width; ++j)
        if (addresses[j] < 0xc000 || addresses[j] >= 0xe000) return cudaErrorInvalidValue;
    size_t bytes = size_t(h->count) * width, offset = sizeof(U) * width;
    CHECK(h->reserve(bytes + offset));
    CHECK(h->upload(h->scratch, addresses, offset));
    peek_wram<<<h->count, 64, 0, h->stream>>>(h->machines, reinterpret_cast<U *>(h->scratch),
                                             width, h->scratch + offset);
    CHECK(cudaGetLastError());
    return h->download(out, h->scratch + offset, bytes);
}
extern "C" int gb_tas_journal(TasEngine *h, U n, B mask, U frames, U capacity, TasWrite *out) {
    if (!h || !n || n > h->count || !frames || !capacity || !out) return cudaErrorInvalidValue;
    size_t bytes = size_t(n) * capacity * sizeof(TasWrite);
    CHECK(h->reserve(bytes));
    CHECK(cudaMemsetAsync(h->scratch, 0, bytes, h->stream));
    journal<<<(n + 31) / 32, 32, 0, h->stream>>>(h->machines, h->game, n, mask, frames,
                                                  capacity, reinterpret_cast<TasWrite *>(h->scratch));
    CHECK(cudaGetLastError());
    return h->download(out, h->scratch, bytes);
}
extern "C" int gb_tas_telemetry(TasEngine *h, TasTelemetry *out) {
    if (!h || !out) return cudaErrorInvalidValue;
    summarize<<<(h->count + 127) / 128, 128, 0, h->stream>>>(
        h->machines, reinterpret_cast<TasTelemetry *>(h->scratch), h->count);
    CHECK(cudaGetLastError());
    return h->download(out, h->scratch, h->count * sizeof(TasTelemetry));
}
extern "C" int gb_tas_read_bus(TasEngine *h, U env, B *out) {
    if (!h || !out || env >= h->count) return cudaErrorInvalidValue;
    read_bus<<<TAS_BUS / 256, 256, 0, h->stream>>>(h->machines + env, h->game, h->scratch);
    CHECK(cudaGetLastError());
    return h->download(out, h->scratch, TAS_BUS);
}
extern "C" int gb_tas_read_cart(TasEngine *h, U env, B *out) {
    if (!h || !out || env >= h->count) return cudaErrorInvalidValue;
    return h->download(out, h->machines[env].cart, TAS_CART);
}
extern "C" int gb_tas_read_state(TasEngine *h, U env, B *out) {
    if (!h || !out || env >= h->count) return cudaErrorInvalidValue;
    return h->download(out, h->machines + env, sizeof(Machine));
}
