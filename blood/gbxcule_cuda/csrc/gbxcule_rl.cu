// All entry points borrow contiguous PyTorch allocations for one launch.
// No default stream, allocator, host copies, or synchronization in this ABI.
#include "gbxcule_cuda.h"
#include <cuda_bf16.h>
#include <cuda_runtime.h>

namespace gb_rl {
using B = uint8_t;
using U = uint32_t;
using BF = __nv_bfloat16;
constexpr U RAM = 16896, WRAM = 8192, THREADS = 128;
constexpr U blocks(U n) { return (n + THREADS - 1) / THREADS; }

struct Config {
    U count, limit, slots, curiosity;
    float snow, pickup, delivery, item, dialogue, step, discovery;
    U stagger, end_on_faint;
};
struct Episode {
    U step, epoch, picked, max_bag, talked, delivered, location, maps[8];
    float score;
    U battle, hp, level, limit;
};
static_assert(sizeof(Episode) == 20 * sizeof(U));

// Last transition, retained across automatic reset for evaluation and telemetry.
struct Result {
    U location, parcel, flags, step;
    float score;
};
struct Signals {
    U map, x, y, battle, joy, text, hp, max_hp, level, bag, parcel, flags, facing, box, menu, cursor, script;

    __device__ explicit Signals(const B *ram) {
        auto read = [=](U addr) { return U(ram[WRAM + (addr - 0xc000)]); };
        map = read(0xd35e);
        x = read(0xd362);
        y = read(0xd361);
        battle = read(0xd057);
        joy = read(0xcfbe);
        text = read(0xcf94);
        hp = 256 * read(0xd16c) + read(0xd16d);
        max_hp = 256 * read(0xd18d) + read(0xd18e);
        level = read(0xd18c);
        bag = read(0xd31d);
        parcel = 0;
        for (U j = 0; j < min(bag, 20u); ++j) parcel |= read(0xd31e + 2 * j) == 0x46;
        flags = read(0xd74e);
        facing = (read(0xc109) >> 2) & 3;
        // wTextBoxID can outlive the text. Also check the current screen's
        // bottom-left border tiles and the font-loaded flag.
        box = read(0xc490) == 0x79 && read(0xc4f4) == 0x7d;
        menu = (read(0xd358) & 2) != 0;
        cursor = read(0xcc26);
        script = read(0xd730);
    }
    __device__ U location() const { return map << 16 | x << 8 | y; }
    __device__ bool dialogue() const { return joy || text || box || menu; }
    __device__ void write(float *dst, float time, int prev, float reward, bool moved, U picked) const {
        dst[0] = map / 255.f;
        dst[1] = x / 255.f;
        dst[2] = y / 255.f;
        dst[3] = battle != 0;
        dst[4] = dialogue();
        dst[5] = min(1.f, float(hp) / max(1u, max_hp));
        dst[6] = level / 100.f;
        dst[7] = bag / 20.f;
        dst[8] = parcel;
        dst[9] = flags & 1;
        dst[10] = (flags >> 1) & 1;
        dst[11] = time;
        dst[12] = max(0, prev) / 7.f;
        dst[13] = reward;
        dst[14] = joy != 0;
        dst[15] = text != 0;
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            dst[16 + j] = j == prev;
            dst[24 + j] = (flags >> j) & 1;
        }
        dst[32] = facing;
        for (U j = 0; j < 4; ++j) dst[33 + j] = j == facing;
        dst[37] = moved;
        dst[38] = box;
        dst[39] = picked;
        dst[40] = menu;
        dst[41] = (script & 64) != 0;
        dst[42] = cursor / 16.f;
        dst[43] = script / 255.f;
        for (U j = 0; j < 4; ++j) dst[44 + j] = j == cursor;
    }
};

// A single thread owns each history, including the very rare epoch wrap.
__device__ U advance(U epoch, uint16_t *snow, U slots) {
    if (epoch < 65535) return epoch + 1;
    for (U j = 0; j < slots; ++j) snow[j] = 0;
    return 1;
}

__global__ void post(Config c, const B *ram, const B *start, Episode *episodes, uint16_t *table,
                     const B *actions, float *senses, float *rewards, B *done, U *stats, double *total, Result *last) {
    U i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= c.count) return;
    Episode &e = episodes[i];
    float *dst = senses + i * 48;
    uint16_t *snow = table + size_t(i) * c.slots;
    if (actions) {
        Signals s(ram + size_t(i) * RAM);
        bool got = s.parcel && !e.picked;
        bool delivered = (s.flags & 1) && !e.delivered;
        if (got && c.curiosity) {
            e.epoch = advance(e.epoch, snow, c.slots);
            for (U &word : e.maps) word = 0;
        }
        U bit = 1u << (s.map & 31);
        U &seen = e.maps[s.map >> 5];
        bool discovered = !(seen & bit);
        seen |= bit;
        // Use the latched stage even if the bag changes during handoff.
        e.picked |= got;
        U key = (s.map * 73856093u ^ s.x * 19349663u ^ s.y * 83492791u ^
                 (c.curiosity ? e.picked * 536870909u : 0u)) & (c.slots - 1);
        bool fresh = snow[key] != e.epoch;
        snow[key] = e.epoch;
        float r = c.step + fresh * c.snow + got * c.pickup + delivered * c.delivery
                  + (s.dialogue() && !e.talked) * c.dialogue + (max(e.max_bag, s.bag) - e.max_bag) * c.item
                  + discovered * c.discovery;
        e.score += r;
        e.talked |= s.dialogue();
        e.max_bag = max(e.max_bag, s.bag);
        bool moved = e.location != s.location();
        e.location = s.location();
        ++e.step;
        bool end = (s.flags & 1) || e.step >= e.limit || (c.end_on_faint && !s.hp && e.hp);
        last[i] = {e.location, s.parcel, s.flags, e.step, e.score};
        rewards[i] = r;
        done[i] = end;
        if (got) atomicAdd(stats, 1u);
        if (delivered) atomicAdd(stats + 1, 1u);
        if (end) {
            atomicAdd(stats + 2, 1u);
            atomicAdd(stats + 19, e.picked);
            atomicAdd(total + 1, double(e.score));
            // Monotone float encoding for atomic max, including negative returns.
            U bits = __float_as_uint(e.score);
            atomicMax(stats + 20, bits & 0x80000000 ? ~bits : bits ^ 0x80000000);
        }
        if (s.battle && !e.battle) atomicAdd(stats + 21, 1u);
        if (!s.battle && e.battle) atomicAdd(stats + 22, 1u);
        if (!s.hp && e.hp) atomicAdd(stats + 23, 1u);
        if (s.level > e.level) atomicAdd(stats + 24, 1u);
        e.hp = s.hp;
        e.level = s.level;
        e.battle = s.battle;
        if (r) atomicAdd(total, double(r));
        atomicOr(stats + 3 + e.picked * 8 + (s.map >> 5), bit);
        if (!end) {
            s.write(dst, float(e.step) / c.limit, actions[i], r, moved, e.picked);
            return;
        }
    }
    Signals initial(start);
    U epoch = actions ? advance(e.epoch, snow, c.slots) : 1;
    U limit = c.limit;
    if (!actions && c.stagger) limit -= U((uint64_t(i) * c.limit) / c.count);
    e = {0, epoch, initial.parcel, initial.bag, initial.dialogue(), initial.flags & 1,
         initial.location(), {}, 0.f, initial.battle, initial.hp, initial.level, limit};
    e.maps[initial.map >> 5] |= 1u << (initial.map & 31);
    if (!actions) last[i] = {e.location, initial.parcel, initial.flags, 0, 0.f};
    initial.write(dst, 0.f, -1, 0.f, false, e.picked);
}

// Reuse the sort buffer for the previous decision's work in logical lane
// order. The fresh/reset key needs no history. Once lanes diverge, HALTs
// and retired instructions distinguish busy loops from idle machines even
// when both are executing the same interrupt handler at the frame boundary.
__global__ void keys(U n, const U *planes, const B *ram, const B *actions, U *out, bool history) {
    U i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    auto at = [=](U offset) { return planes[(offset / 4) * n + i]; };
    auto read = [=](U addr) { return U(ram[size_t(i) * RAM + WRAM + (addr - 0xc000)]); };
    U pc = at(offsetof(GbState, pc)), sp = at(offsetof(GbState, sp));
    U work = history && at(offsetof(GbState, instr_count)) ? out[i] : 0;
    U group = work ? (work << 8) | (pc & 255) : ((sp & 255) << 13) | (pc & 8191);
    U map = read(0xd35e), action = actions[i] & 7;
    U key = (group << 3) | action;
#if GBXCULE_STATIC_RECOMPILER
    // In a single-map warp, nearby players taking the same action
    // usually follow the same collision, object and scrolling paths.
    // Group PCs within an eight-byte interval, then use action and the
    // low coordinate nibbles. A mixed warp keeps both work bins above.
    // Only the sort order changes. The ABI history is written by emulate.
    int same_map;
    __match_all_sync(__activemask(), map, &same_map);
    if (work && same_map) {
        U xy = ((read(0xd361) & 15) << 4) | (read(0xd362) & 15);
        key = ((work >> 8) << 19) | ((pc & 0xf8) << 11) | (action << 8) | xy;
    }
#endif
    out[i] = (map << 24) | key;
}

template <bool pool, bool patches = false> __global__ void unpack(const U *packed, BF *dst, U n) {
    U i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    if constexpr (pool) {
        // Average each 4x4 patch before expansion. One 2bpp byte per row.
        U row = i / 20, x = i % 20, sum = 0;
#pragma unroll
        for (U y = 0; y < 4; ++y) {
            U v = reinterpret_cast<const B *>(packed)[(4 * row + y) * 20 + x];
            sum += (v & 3) + ((v >> 2) & 3) + ((v >> 4) & 3) + (v >> 6);
        }
        dst[i] = BF(sum * (1.f / 48));
    } else {
        U v;
        if constexpr (patches) {
            // Two rows of an 8x8 tile. A single matrix multiply on this
            // layout implements a non-overlapping 8x8 convolution.
            U tile = i / 4, y = (tile / 10) * 8 + 2 * (i & 3);
            const auto *p = reinterpret_cast<const uint16_t *>(packed) + y * 10 + tile % 10;
            v = U(p[0]) | (U(p[10]) << 16);
        } else
            v = packed[i];
        // Exact BF16 encodings of [0, 1/3, 2/3, 1].
#pragma unroll
        for (U half = 0; half < 2; ++half) {
            alignas(16) uint16_t pixels[8];
#pragma unroll
            for (U j = 0; j < 8; ++j) {
                U p = (v >> (half * 16 + 2 * j)) & 3;
                pixels[j] = p < 2 ? p * 0x3eab : p == 2 ? 0x3f2b : 0x3f80;
            }
            reinterpret_cast<uint4 *>(dst)[2 * i + half] = *reinterpret_cast<uint4 *>(pixels);
        }
    }
}

// One row per thread. Output column 8 is the value head.
__device__ float distribution(const float *row, float *prob, float &peak) {
    float sum = 0.f;
    peak = row[0];
#pragma unroll
    for (int j = 1; j < 8; ++j) peak = fmaxf(peak, row[j]);
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        prob[j] = expf(row[j] - peak);
        sum += prob[j];
    }
#pragma unroll
    for (int j = 0; j < 8; ++j) prob[j] /= sum;
    return logf(sum);
}
__global__ void sample(U n, const float *head, U *rng, B *actions, float *logp, float *value) {
    U i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    U x = rng[i];
    x ^= x << 13;
    x ^= x >> 17;
    x ^= x << 5;
    rng[i] = x;
    float u = (x >> 8) * 0x1p-24f;
    const float *row = head + i * 9;
    float p[8], peak, log_z = distribution(row, p, peak), cdf = 0.f;
    U a = 0;
#pragma unroll
    for (int j = 0; j < 7; ++j) {
        cdf += p[j];
        a += u >= cdf;
    }
    actions[i] = a;
    logp[i] = row[a] - peak - log_z;
    value[i] = row[8];
}

template <class T> __device__ T warp_sum(T v) {
#pragma unroll
    for (int shift = 16; shift; shift >>= 1) v += __shfl_down_sync(0xffffffff, v, shift);
    return v;
}

__global__ void gae(U n, U t, const float *r, const float *v, const B *done, const float *last,
                    float gamma, float decay, float *adv, float *ret, double *stats) {
    U i = blockIdx.x * blockDim.x + threadIdx.x;
    double sum = 0, sq = 0;
    if (i < n) {
        float next = last[i], carry = 0;
        while (t) {
            U j = --t * n + i;
            // Match eager PyTorch rounding, including the done boundary.
            float delta = __fadd_rn(r[j], done[j] ? 0.f : __fmul_rn(gamma, next)) - v[j];
            carry = __fadd_rn(delta, done[j] ? 0.f : __fmul_rn(decay, carry));
            adv[j] = carry;
            ret[j] = carry + v[j];
            next = v[j];
            sum += carry;
            sq += double(carry) * carry;
        }
    }
    __shared__ double2 partial[THREADS / 32];
    sum = warp_sum(sum);
    sq = warp_sum(sq);
    if (!(threadIdx.x & 31)) partial[threadIdx.x / 32] = {sum, sq};
    __syncthreads();
    if (!threadIdx.x) {
        double2 pair = partial[0];
#pragma unroll
        for (int j = 1; j < THREADS / 32; ++j) {
            pair.x += partial[j].x;
            pair.y += partial[j].y;
        }
        atomicAdd(stats, pair.x);
        atomicAdd(stats + 1, pair.y);
    }
}
__global__ void normalize(U n, float *adv, const double *stats) {
    U i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    double mean = stats[0] / n;
    float sigma = sqrt(fmax(0., stats[1] / n - mean * mean));
    adv[i] = (adv[i] - float(mean)) / (sigma + 1e-8f);
}

// Analytical gradient of the clipped surrogate, MSE and categorical
// entropy. Feed the result directly into autograd at the fused linear head.
__global__ void ppo(U n, const float *head, const B *actions, const float *old, const float *adv,
                    const float *ret, float clip, float vf, float ent, float *grad, float *stats) {
    U i = blockIdx.x * blockDim.x + threadIdx.x;
    float metrics[5]{};
    if (i < n) {
        const float *row = head + i * 9;
        float *g = grad + i * 9;
        float p[8], peak, log_z = distribution(row, p, peak), entropy = 0.f;
#pragma unroll
        for (int j = 0; j < 8; ++j) entropy -= p[j] * (row[j] - peak - log_z);
        U a = actions[i] & 7;
        float ratio = expf(row[a] - peak - log_z - old[i]);
        float clipped = fminf(1 + clip, fmaxf(1 - clip, ratio));
        bool saturated = adv[i] > 0 ? ratio > 1 + clip : ratio < 1 - clip;
        float d = saturated ? 0 : -ratio * adv[i];
#pragma unroll
        for (U j = 0; j < 8; ++j)
            g[j] = (d * (float(a == j) - p[j]) + ent * p[j] * (row[j] - peak - log_z + entropy)) / n;
        float err = row[8] - ret[i];
        g[8] = 2 * vf * err / n;
        metrics[0] = -fminf(ratio * adv[i], clipped * adv[i]);
        metrics[1] = vf * err * err;
        metrics[2] = entropy;
        metrics[3] = fabsf(ratio - 1) > clip;
        metrics[4] = ratio - 1 - (row[a] - peak - log_z - old[i]);
    }
#pragma unroll
    for (int j = 0; j < 5; ++j) {
        float sum = warp_sum(metrics[j]);
        if (!(threadIdx.x & 31)) atomicAdd(stats + j, sum / n);
    }
}
} // namespace gb_rl
using namespace gb_rl;

extern "C" int rl_post(cudaStream_t stream, const Config *c, const B *ram, const B *start, Episode *e,
                       uint16_t *snow, const B *actions, float *senses, float *r, B *done, U *stats,
                       double *total, Result *last) {
    post<<<blocks(c->count), THREADS, 0, stream>>>(*c, ram, start, e, snow, actions, senses, r, done, stats, total, last);
    return cudaGetLastError();
}
extern "C" int rl_keys(cudaStream_t stream, U n, const U *planes, const B *ram, const B *actions, U *out) {
    keys<<<blocks(n), THREADS, 0, stream>>>(n, planes, ram, actions, out, false);
    return cudaGetLastError();
}
extern "C" int rl_work_keys(cudaStream_t stream, U n, const U *planes, const B *ram, const B *actions, U *scratch) {
    keys<<<blocks(n), THREADS, 0, stream>>>(n, planes, ram, actions, scratch, true);
    return cudaGetLastError();
}
extern "C" int rl_unpack(cudaStream_t stream, U n, const U *packed, BF *dst, U layout) {
    if (layout == 2)
        unpack<false, true><<<blocks(n), THREADS, 0, stream>>>(packed, dst, n);
    else if (layout == 1)
        unpack<true><<<blocks(n), THREADS, 0, stream>>>(packed, dst, n);
    else
        unpack<false><<<blocks(n), THREADS, 0, stream>>>(packed, dst, n);
    return cudaGetLastError();
}
extern "C" int rl_sample(cudaStream_t stream, U n, const float *head, U *rng, B *a, float *lp, float *v) {
    sample<<<blocks(n), THREADS, 0, stream>>>(n, head, rng, a, lp, v);
    return cudaGetLastError();
}
extern "C" int rl_gae(cudaStream_t stream, U n, U t, const float *r, const float *v, const B *done,
                      const float *last, float gamma, float decay, float *adv, float *ret, double *stats,
                      U norm) {
    gae<<<blocks(n), THREADS, 0, stream>>>(n, t, r, v, done, last, gamma, decay, adv, ret, stats);
    if (norm) normalize<<<blocks(n*t), THREADS, 0, stream>>>(n*t, adv, stats);
    return cudaGetLastError();
}
extern "C" int rl_ppo(cudaStream_t stream, U n, const float *head, const B *a, const float *old,
                      const float *adv, const float *ret, float clip, float vf, float ent, float *grad,
                      float *stats) {
    ppo<<<blocks(n), THREADS, 0, stream>>>(n, head, a, old, adv, ret, clip, vf, ent, grad, stats);
    return cudaGetLastError();
}
