// One writer per machine. All episode memory, including novelty, travels
// with the machine when Go-Explore branches. No host reads in the step.
#include <cuda_runtime.h>
#include <stdint.h>

namespace kanto {
using B = uint8_t;
using U = uint32_t;
constexpr U WIDTH = 160;
struct Episode {
    U seen[80], maps[8], step, epoch, location, milestones, badges, events, levels;
    float score;
    U battle, enemy_min, enemy_max, enemy_slot, hp, max_hp, heals, victories;
    U damage, trainers, turns, pp, kos, saw_enemy, last_result, fainted;
    U trainer_seen[16];
};
static_assert(sizeof(Episode) == 128 * sizeof(U));

__device__ bool center(U m) {
    switch (m) {
        case 41: case 58: case 64: case 68: case 81: case 89: case 133:
        case 141: case 154: case 171: case 174: case 182: return true;
        default: return false;
    }
}

__device__ U bit(bool b, U n) { return U(b) << n; }

template<bool generic = false>
__global__ void post(U n, U slots, U limit, const B *ram, const B *initial,
                     Episode *history, B *table, const B *actions, float *out,
                     float *reward, B *done, const B *mask_reset = nullptr) {
    U i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n || (mask_reset && !mask_reset[i])) return;
    const B *w = ram + size_t(i) * 16896 + 8192;
    auto at = [=](U addr) { return U(w[addr - 0xc000]); };
    auto be = [=](U addr) { return 256 * at(addr) + at(addr + 1); };
    auto event = [=](U id) { return (at(0xd747 + id / 8) >> (id % 8)) & 1; };
    Episode &e = history[i];
    B *snow = table + size_t(i) * slots;
    float *s = out + size_t(i) * WIDTH;
    bool live = actions != nullptr;
    U m = at(0xd35e), x = at(0xd362), y = at(0xd361), loc = (m << 16) | (x << 8) | y;
    U facing = (at(0xc109) >> 2) & 3, battle = at(0xd057), flags = at(0xd74e);
    U count = min(at(0xd163), 6u), bag = min(at(0xd31d), 20u), badges = at(0xd356);
    U level = at(0xd18c), hp = 0, maxhp = 0, total = 0, moves = 0, items = 0;
    for (U j = 0; j < count; ++j) {
        U base = 0xd16b + 44 * j;
        total += min(at(base + 33), 100u);
        hp += be(base + 1);
        maxhp += be(base + 34);
        for (U k = 0; k < 4; ++k) {
            U move = at(base + 8 + k);
            moves |= bit(move == 15, 0) | bit(move == 57, 1) | bit(move == 70, 2) | bit(move == 148, 3);
        }
    }
    for (U j = 0; j < bag; ++j) {
        U id = at(0xd31e + j * 2);
        items |= bit(id == 0x46, 0) | bit(id == 0x3f, 1) | bit(id == 0x48, 2) |
                 bit(id == 0x49, 3) | bit(id == 0x40, 4) | bit(id == 0x30, 5) |
                 bit(id == 0x2b, 6) | bit(id == 0x29 || id == 0x2a, 7);
        if (id >= 0xc4 && id <= 0xc8) items |= 1u << (8 + id - 0xc4);
    }
    // Items, HM knowledge, then story events. A consumed item stays credited.
    U story = items | (moves << 13) | bit(flags & 1, 17) | bit(event(37), 18) |
              bit(event(1167), 19) | bit(event(1225), 20) | bit(event(1935), 21) |
              bit(event(2273), 22) | bit(event(2281), 23) | bit(event(2289), 24) |
              bit(event(2297) || event(2302), 25) | bit(event(2305), 26) |
              bit(at(0xd5a2) != 0, 27);
    story |= bit(event(57), 0) | bit(event(1372), 1) | bit(event(296), 3) |
             bit(event(1406) || event(1407), 7) | bit(event(1504), 8) |
             bit(event(1230), 9) | bit(event(2176), 10) | bit(event(568), 11) | bit(event(984), 12);
    if constexpr (generic) story &= 1u | (1u << 17); // pickup / delivery only
    U new_story = story & ~e.milestones, new_badges = badges & ~e.badges;
    U fresh_bits = 0;
    // XOR against the reset image counts both polarities, including a
    // cleared initial flag. Never pay for an edge a second time.
    for (U j = 0; j < 80; ++j) {
        U diff = 0;
        for (U k = 0; k < 4; ++k) {
            U idx = 0x1747 + 4 * j + k;
            diff |= U(w[idx] ^ initial[8192 + idx]) << (k * 8);
        }
        fresh_bits += __popc(diff & ~e.seen[j]);
        e.seen[j] |= diff;
    }
    if (!live || new_story || new_badges) {
        // At most 36 milestone advances per episode, reset clears all slots.
        ++e.epoch;
        for (U &v : e.maps) v = 0;
    }
    e.events += fresh_bits;
    e.milestones |= story;
    e.badges |= badges;
    U stage = __popc(e.milestones) + __popc(e.badges);
    U key = ((loc ^ (loc >> 13)) * 2654435769u) >> (32 - (__ffs(slots) - 1));
    bool fresh = snow[key] != e.epoch;
    snow[key] = B(e.epoch);
    U mask = 1u << (m & 31);
    bool discovery = !(e.maps[m >> 5] & mask);
    e.maps[m >> 5] |= mask;
    bool moved = live && loc != e.location;
    e.location = loc;
    U gain = max(e.levels, total) - e.levels;
    e.levels += gain;
    U enemy = be(0xcfe6), maximum = be(0xcff4), slot = at(0xcfe8);
    U pp = 0, damage = 0;
    for (U j = 0; j < 4; ++j) pp += at(0xd02d + j) & 63;
    bool fighting = battle == 1 || battle == 2;
    bool valid = fighting && maximum && maximum <= 999 && enemy <= maximum && at(0xcff3) <= 100;
    if (fighting && !e.battle) {
        e.saw_enemy = e.enemy_max = e.turns = 0;
        e.enemy_slot = 255;
    }
    // A trainer introduction can still show the last Safari encounter.
    // The Silph Scope reveal also regenerates the wild opponent at full HP.
    // Rebase only an untouched opponent. Healing after any damage cannot
    // move the low-water mark back up or grant another knockout.
    bool reveal = e.enemy_min == e.enemy_max && enemy == maximum &&
                  (maximum != e.enemy_max || (battle == 2 && slot != e.enemy_slot));
    if (valid && enemy && (!e.enemy_max || reveal ||
                          (battle == 2 && slot != e.enemy_slot && !e.enemy_min))) {
        e.enemy_slot = slot;
        e.enemy_min = enemy;
        e.enemy_max = maximum;
        e.pp = pp;
        e.saw_enemy = 1;
    }
    if (valid && e.saw_enemy && maximum == e.enemy_max && slot == e.enemy_slot) {
        if (pp < e.pp && e.pp - pp == 1) ++e.turns;
        e.pp = pp;
        if (enemy < e.enemy_min) {
            damage = e.enemy_min - enemy;
            if (!enemy) ++e.kos;
            e.enemy_min = enemy;
        }
    }
    // Defeat requires a previously live opponent, a KO, a win result and
    // surviving party. Bound all dense combat credit over the entire episode.
    bool win = !battle && e.battle && e.saw_enemy && !e.enemy_min && hp && at(0xcf0b) == 0;
    bool trainer = win && e.battle == 2;
    if (trainer) {
        U id = ((at(0xd031) * 97 + at(0xd05d)) & 511);
        U &word = e.trainer_seen[id >> 5], b = 1u << (id & 31);
        trainer = !(word & b);
        word |= b;
    }
    bool heal = !battle && center(m) && e.hp && 3 * e.hp <= e.max_hp &&
                maxhp && hp == maxhp && maxhp == e.max_hp && e.heals == 0;
    float r = .03f * fresh + .5f * discovery + .2f * fresh_bits + 2.f * gain +
              10.f * __popc(new_story) + 50.f * ((new_story >> 17) & 1) +
              1000.f * ((new_story >> 27) & 1) +
              100.f * __popc(new_badges) * __popc(e.badges) +
              .01f * min(damage, 256u - min(256u, e.damage)) +
              .5f * (win && e.victories < 8) + 3.f * trainer + .5f * heal;
    if constexpr (generic) {
        r = .03f * fresh + .5f * discovery + .2f * fresh_bits + 2.f * gain +
            15.f * (new_story & 1) + 75.f * ((new_story >> 17) & 1) +
            100.f * __popc(new_badges) + .01f * min(damage, 256u - min(256u, e.damage)) +
            .5f * (win && e.victories < 8) + 3.f * trainer;
    }
    e.heals += heal;
    e.damage += damage;
    e.victories += win;
    e.trainers += trainer;
    e.fainted += live && e.hp && !hp;
    e.hp = hp;
    e.max_hp = maxhp;
    if (fighting || !battle) e.battle = battle;
    if (live) {
        ++e.step;
        e.score += r;
        reward[i] = r;
        done[i] = (limit && e.step >= limit) || at(0xd5a2) != 0;
    }
    // First 48 retain the Phase 5 observation ABI, with a latched pickup bit.
    U joy = at(0xcfbe), text = at(0xcf94), cursor = at(0xcc26), script = at(0xd730);
    bool box = at(0xc490) == 0x79 && at(0xc4f4) == 0x7d, menu = at(0xd358) & 2;
    U prev = live ? actions[i] : 8;
    s[0] = m / 255.f; s[1] = x / 255.f; s[2] = y / 255.f;
    s[3] = battle != 0; s[4] = joy || text || box || menu;
    s[5] = min(1.f, float(be(0xd16c)) / max(1u, be(0xd18d)));
    s[6] = level / 100.f; s[7] = bag / 20.f;
    s[8] = items & 1; s[9] = flags & 1; s[10] = (flags >> 1) & 1;
    // Preserve the observation scale of existing lineages even when the
    // continuous lanes run beyond their old 100,000-decision time limit.
    s[11] = min(1.f, float(e.step) / (limit ? limit : 100000u));
    s[12] = live ? prev / 7.f : 0; s[13] = live ? r : 0;
    s[14] = joy != 0; s[15] = text != 0;
    for (U j = 0; j < 8; ++j) {
        s[16 + j] = prev == j;
        s[24 + j] = (flags >> j) & 1;
        s[88 + j] = (badges >> j) & 1;
    }
    s[32] = facing; s[37] = moved; s[38] = box; s[39] = e.milestones & 1;
    s[40] = menu; s[41] = (script & 64) != 0; s[42] = cursor / 16.f; s[43] = script / 255.f;
    for (U j = 0; j < 4; ++j) {
        s[33 + j] = j == facing; s[44 + j] = j == cursor;
        s[72 + j] = at((fighting ? 0xd01c : 0xd173) + j);
        s[76 + j] = at((fighting ? 0xd02d : 0xd188) + j) & 63;
        s[109 + j] = (moves >> j) & 1;
    }
    s[48] = stage; s[49] = badges; s[50] = __popc(badges); s[51] = e.events;
    s[52] = count; s[53] = total; s[54] = hp; s[55] = maxhp;
    s[56] = battle; s[57] = enemy; s[58] = maximum; s[59] = at(0xcff3);
    s[60] = be(0xd015); s[61] = be(0xd023); s[62] = at(0xd022); s[63] = e.turns;
    s[64] = at(0xcd6b); s[65] = at(0xd125); s[66] = cursor; s[67] = at(0xcc28);
    s[68] = at(0xcc24); s[69] = at(0xcc36); s[70] = joy; s[71] = text;
    s[80] = e.damage; s[81] = e.victories; s[82] = e.trainers; s[83] = e.heals;
    s[84] = e.score; s[85] = e.step; s[86] = e.kos; s[87] = e.fainted;
    for (U j = 0; j < 13; ++j) s[96 + j] = (items >> j) & 1;
    for (U j = 0; j < 28; ++j) s[113 + j] = (e.milestones >> j) & 1;
    s[141] = at(0xd5a2); s[142] = at(0xd16b); s[143] = at(0xcfe5);
    s[144] = be(0xd16c); s[145] = be(0xd18d); s[146] = at(0xd16f);
    s[147] = at(0xcc2e); s[148] = at(0xcc2d); s[149] = at(0xcc25);
    s[150] = at(0xd031); s[151] = at(0xd05d); s[152] = at(0xcf0b);
    s[153] = at(0xd018); s[154] = at(0xcfe9); s[155] = at(0xccdc);
    s[156] = float(hp) / max(1u, maxhp); s[157] = at(0xd18c);
    s[158] = 65536 * at(0xd179) + be(0xd17a); s[159] = damage;
}
} // namespace kanto
extern "C" int rl_kanto(cudaStream_t stream, uint32_t n, uint32_t slots, uint32_t limit,
                        const uint8_t *ram, const uint8_t *initial, kanto::Episode *history,
                        uint8_t *table, const uint8_t *actions, float *out,
                        float *reward, uint8_t *done) {
    kanto::post<<<(n + 127) / 128, 128, 0, stream>>>(
        n, slots, limit, ram, initial, history, table, actions, out, reward, done);
    return cudaGetLastError();
}

// Reuse the critic and event accounting without any other quest or location rewards.
extern "C" int rl_haunted_post(cudaStream_t stream, uint32_t n, uint32_t slots, uint32_t limit,
                               const uint8_t *ram, const uint8_t *initial, kanto::Episode *history,
                               uint8_t *table, const uint8_t *actions, float *out, float *reward,
                               uint8_t *done, const uint8_t *reset) {
    kanto::post<true><<<(n + 127) / 128, 128, 0, stream>>>(
        n, slots, limit, ram, initial, history, table, actions, out, reward, done, reset);
    return cudaGetLastError();
}

// A rotation splits the student's frozen recurrence into 512 independent
// diagonals. Each thread carries one scalar along time, visiting the next
// column at every step. Keep the same separate FP32 roundings as live play.
namespace kanto {
__global__ void memory(U rows, const float *x, const float *sign, float *history) {
    U column = blockIdx.x * blockDim.x + threadIdx.x;
    float h = 0;
    for (U t = 0; t < rows; ++t) {
        size_t index = size_t(t) * 512 + column;
        float faded = __fmul_rn(__fmul_rn(0.975f, h), sign[column]);
        h = __fadd_rn(faded, __fmul_rn(0.24f, x[index]));
        history[index] = h;
        column = (column + 1) & 511;
    }
}
} // namespace kanto

extern "C" int rl_kanto_memory(cudaStream_t stream, uint32_t rows, const float *x,
                               const float *sign, float *history) {
    kanto::memory<<<16, 32, 0, stream>>>(rows, x, sign, history);
    return cudaGetLastError();
}
