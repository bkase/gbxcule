// Training only. Aggregate the actor's one-step experience into an empirical
// transition model and compute advantage targets for the second neural head.
// No game-specific locations, action priors, rollout replay or simulator writes.
#include <cuda_runtime.h>
#include <stdint.h>

namespace gb_dyna {
using U = uint32_t;
using B = uint8_t;
constexpr U CAPACITY = 8192, MODES = 6, OUTCOMES = 6, ACTIONS = 8, FEATURES = 48;
constexpr U TERMINAL = CAPACITY * MODES, THREADS = 128, SWEEPS = 192;
struct Outcome { U dest, count; };
struct Row { Outcome next[ACTIONS][OUTCOMES]; };
struct Tile { U key, visits; };
struct Config { float discount, sharpness, pickup, delivery; };

// Zero is reserved for empty slots in both hash tables. Linear probing
// disambiguates collisions. Slot order never enters the neural observation.
__device__ U identify(const float *s, Tile *keys, U *overflow) {
    U k = (U(s[39]) << 24) | (__float2uint_rn(s[0] * 255) << 16) |
          (__float2uint_rn(s[1] * 255) << 8) | __float2uint_rn(s[2] * 255);
    U i = ((k ^ (k >> 13)) * 2654435769u) >> 19;
    for (U j = 0; j < CAPACITY; ++j) {
        U old = atomicCAS(&keys[i].key, 0u, k + 1);
        if (!old || old == k + 1)
            return i * MODES + (s[38] || s[41] ? 4 : s[40] ? 5 : U(s[32]));
        i = (i + 1) & (CAPACITY - 1);
    }
    atomicAdd(overflow, 1u);
    return TERMINAL;
}

__global__ void collect(U n, U lanes, const float *obs, const B *a, const B *done,
                        const B *delivered, Tile *keys, Row *rows, U *stats) {
    U i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const float *s = obs + size_t(i) * FEATURES;
    // The PPO branch handles battle screens. Never learn transitions to
    // automatically restored states, including timeouts with a positive reward.
    if (s[3] || (done[i] && !delivered[i])) return;
    U src = identify(s, keys, stats);
    if (src == TERMINAL) return;
    U dst = delivered[i] ? TERMINAL : identify(s + FEATURES * lanes, keys, stats);
    if (dst == TERMINAL && !delivered[i]) return;
    atomicAdd(&keys[src / MODES].visits, 1u);
    Outcome *slot = rows[src].next[a[i]];
    for (U j = 0; j < OUTCOMES; ++j) {
        U old = atomicCAS(&slot[j].dest, 0u, dst + 1);
        if (!old || old == dst + 1) {
            atomicAdd(&slot[j].count, 1u);
            return;
        }
    }
    atomicAdd(stats + 1, 1u);
}

// Eight lanes per state, one per action. A discounted optimal stopping
// problem within each stage. The agent can reach a quest event, or collect a
// single novelty payoff that decays with the global visit count. Repeatedly
// walking a cycle can never increase the return.
__global__ void backup(const Tile *keys, const Row *rows, const float *prior,
                       float *next, float *out, Config c) {
    U idx = blockIdx.x * blockDim.x + threadIdx.x;
    U src = idx / ACTIONS, a = idx % ACTIONS, tile = src / MODES;
    if (!keys[tile].key) return;
    float total = 0, sum = 0, self = 0;
    for (U j = 0; j < OUTCOMES; ++j) {
        Outcome edge = rows[src].next[a][j];
        if (!edge.dest) break;
        U dst = edge.dest - 1;
        float count = edge.count;
        total += count;
        if (dst == src) self += count;
        else if (dst == TERMINAL) sum += count * c.delivery;
        else if (((keys[dst / MODES].key - 1) >> 24) != ((keys[tile].key - 1) >> 24))
            sum += count * c.pickup;
        else sum += count * c.discount * prior[dst];
    }
    // Solve the self-loop term analytically, then recover one-step Q for
    // the final policy target. This speeds convergence at long dialogues.
    float q = total ? sum / (total - c.discount * self) : 0;
    float novelty = 1.f / (1.f + keys[tile].visits / 32.f);
    float value = fmaxf(q, novelty);
    U mask = 0xffu << (threadIdx.x & 24);
    for (U offset = 4; offset; offset >>= 1)
        value = fmaxf(value, __shfl_xor_sync(mask, value, offset, ACTIONS));
    if (!a) next[src] = value;
    if (out) {
        float score = total ? (sum + c.discount * self * value) / total : value * c.discount;
        out[idx] = value == novelty ? rsqrtf(total + 1.f)
                                    : fmaxf(-10.f, fminf(0.f, (score / value - 1.f) * c.sharpness));
    }
}
} // namespace gb_dyna
using namespace gb_dyna;

extern "C" int rl_fit(cudaStream_t stream, U n, U lanes, const float *obs, const B *a, const B *done,
                      const B *delivered, Tile *keys, Row *rows, U *stats, float *v, float *out,
                      float discount, float sharpness, float pickup, float delivery) {
    collect<<<(n + THREADS - 1) / THREADS, THREADS, 0, stream>>>(
        n, lanes, obs, a, done, delivered, keys, rows, stats);
    float *temp = v + TERMINAL;
    Config c{discount, sharpness, pickup, delivery};
    for (U j = 0; j < SWEEPS; ++j) {
        backup<<<TERMINAL * ACTIONS / THREADS, THREADS, 0, stream>>>(
            keys, rows, v, temp, j + 1 == SWEEPS ? out : nullptr, c);
        float *t = v;
        v = temp;
        temp = t;
    }
    return cudaGetLastError();
}
