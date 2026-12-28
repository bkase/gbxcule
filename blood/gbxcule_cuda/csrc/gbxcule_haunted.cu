// C.1 observation and physical input. All launches borrow current-stream buffers.
#include <cuda_runtime.h>
#include <stdint.h>

namespace haunted {
using B = uint8_t;
using U = uint32_t;
constexpr U RAM = 16896, OAM = 16384, IO = 16640, WIDTH = 138;

// Same order as HUD_V2C. The grid and OAM offsets are shared between ABIs.
__constant__ uchar2 hud[20] = {
    {0,2}, {0,3}, {0,4}, {0,5}, {11,5}, {13,5}, {14,5}, {15,5}, {16,5}, {14,6},
    {16,6}, {14,9}, {14,15}, {16,9}, {16,15}, {14,10}, {16,10}, {14,1}, {14,2}, {16,1}
};

// One warp owns a machine. The only addressing paths into memory here are
// the two hardware tile maps, sprite attributes and five PPU registers.
template<bool compact>
__global__ void observe(U n, const B *ram, const B *prev, const B *released, B *observations) {
    U i = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    if (i >= n) return;
    U lane = threadIdx.x & 31;
    const B *m = ram + size_t(i) * RAM;
    B *dst = observations + size_t(i) * WIDTH;
    U lcdc = m[IO + 64], sy = m[IO + 66] >> 3, sx = m[IO + 67] >> 3;
    U wy = m[IO + 74] >> 3, wx = max(0, int(m[IO + 75]) - 7) >> 3;
    for (U j = lane; j < 110; j += 32) {
        U y = 2 * (j / 10) + 1 - (j >= 90 ? 6 : 0), x = 2 * (j % 10);
        if (compact && j >= 90) {
            y = hud[j - 90].x;
            x = hud[j - 90].y;
        }
        bool win = (lcdc & 32) && y >= wy && x >= wx;
        U offset = lcdc & (win ? 64 : 8) ? 0x1c00 : 0x1800;
        U row = win ? y - wy : (y + sy) & 31;
        U col = win ? x - wx : (x + sx) & 31;
        dst[j] = m[offset + row * 32 + col];
    }
    // Stable warp compaction, including the last eight OAM entries.
    U count = 0;
    for (U base = 0; base < 40; base += 32) {
        U j = base + lane;
        const B *p = m + OAM + 4 * min(j, 39u);
        U y = p[0], x = p[1];
        bool visible = j < 40 && y >= 8 && y < 152 && x >= 8 && x < 168;
        U valid = __ballot_sync(0xffffffff, visible);
        U slot = count + __popc(valid & ((1u << lane) - 1));
        if (visible && slot < 8) {
            dst[110 + 3 * slot] = y >> 3;
            dst[111 + 3 * slot] = x >> 3;
            dst[112 + 3 * slot] = p[2];
        }
        count += __popc(valid);
    }
    if (lane >= 3 * count && lane < 24) dst[110 + lane] = 0;
    if (!lane) {
        dst[134] = prev[i];
        dst[135] = released[i];
        dst[136] = (lcdc >> 3) & 15;
        dst[137] = (sy & 1) | ((sx & 1) << 1);
    }
}

struct Control { U rng, wait, remaining, pattern, direction, elapsed, select; };
struct Noise { U min_gap, max_gap, min_len, max_len; float sticky; U takeover; };
__device__ U draw(U &s) {
    s ^= s << 13;
    s ^= s >> 17;
    s ^= s << 5;
    return s;
}

__global__ void inject(U n, Noise cfg, Control *state, const B *reset, const B *ghost,
                       B *prev, B *released, B *human, B *sticky, B *out) {
    U i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    Control &s = state[i];
    auto gap = [&]() { return cfg.min_gap + draw(s.rng) % (cfg.max_gap - cfg.min_gap + 1); };
    if (reset[i]) {
        s.wait = gap();
        s.remaining = 0;
        prev[i] = 0;
    }
    if (cfg.max_gap && !s.wait && !s.remaining) {
        s.remaining = cfg.min_len + draw(s.rng) % (cfg.max_len - cfg.min_len + 1);
        s.pattern = draw(s.rng) % (cfg.takeover ? 8 : 4);
        s.direction = draw(s.rng) % 4;
        if (s.pattern == 4 && prev[i] >= 4) s.direction = (prev[i] - 4) ^ 1;
        s.elapsed = 0;
    }
    released[i] = sticky[i] = 0;
    human[i] = s.remaining > 0;
    // SELECT never reaches Red. It keeps the ghost suspended even during
    // quiet decisions and button changes inside a physical takeover.
    s.select = s.remaining && s.pattern >= 4;
    if (s.remaining) {
        // Straight walks, corner turns, Start/menu mashing, and exploratory
        // walks interspersed with interactions (including accidental doors).
        U t = s.elapsed++, r = draw(s.rng);
        if (s.pattern == 0 || s.pattern == 4) out[i] = 4 + s.direction;
        else if (s.pattern == 1) out[i] = 4 + (s.direction ^ ((t / 6 & 1) * 2));
        else if (s.pattern == 2) out[i] = t % 7 == 0 ? 3 : 1 + r % 2;
        else if (s.pattern == 5) out[i] = (t % 4) ? 0 : 4 + s.direction;
        else if (s.pattern == 6) out[i] = !t ? 3 : (t < 6 ? 5 : (t == 6 ? 1 : r % 8));
        else if (s.pattern == 7) out[i] = r % 8;
        else {
            if (t % 5 == 0) s.direction = r % 4;
            out[i] = t % 5 == 4 ? 1 : 4 + s.direction;
        }
        if (!--s.remaining) {
            released[i] = 1; // consumed in the *next* observation
            s.wait = gap();
        }
    } else {
        if (s.wait) --s.wait;
        sticky[i] = (draw(s.rng) >> 8) * 0x1p-24f < cfg.sticky;
        out[i] = sticky[i] ? prev[i] : ghost[i];
        prev[i] = out[i];
    }
}
// Training only. Read generic counters from Kanto's post step. Its reward,
// story flags, stage and story-dependent novelty epochs are deliberately
// ignored. Keep an independent lifetime novelty table and high-water marks.
struct Progress {
    U maps[8], badges, events, level, damage, wins, trainers, kos, hp, maxhp, heals;
    float score;
};
static_assert(sizeof(Progress) == 19 * sizeof(U));

__device__ bool center(U map) {
    switch (map) {
        case 41: case 58: case 64: case 68: case 81: case 89: case 133:
        case 141: case 154: case 171: case 174: case 182: return true;
        default: return false;
    }
}

__global__ void reward(U n, U slots, Progress *progress, B *visited, float *senses,
                       float *rewards, const B *reset, U live) {
    U i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n || (reset && !reset[i])) return;
    float *s = senses + size_t(i) * 160;
    Progress &p = progress[i];
    U map = __float2uint_rn(s[0] * 255), x = __float2uint_rn(s[1] * 255);
    U y = __float2uint_rn(s[2] * 255), loc = (map << 16) | (x << 8) | y;
    B &seen = visited[size_t(i) * slots + ((loc * 2654435769u) >> (32 - (__ffs(slots) - 1)))];
    U &word = p.maps[map >> 5], bit = 1u << (map & 31);
    U badges = U(s[49]), hp = U(s[54]), maxhp = U(s[55]);
    bool heal = !s[56] && center(map) && p.hp && p.hp * 2 <= p.maxhp &&
                hp == maxhp && maxhp == p.maxhp;
    auto gain = [](U &old, U value) {
        U change = max(value, old) - old;
        old += change;
        return change;
    };
    float r = .03f * !seen + .5f * !(word & bit) + 100.f * __popc(badges & ~p.badges)
        + .2f * gain(p.events, U(s[51])) + 2.f * gain(p.level, U(s[53]))
        + .04f * gain(p.damage, U(s[80])) + .75f * gain(p.wins, U(s[81]))
        + 3.f * gain(p.trainers, U(s[82])) + .5f * gain(p.kos, U(s[86]))
        + .5f * (heal && p.heals < 8);
    p.hp = hp;
    p.maxhp = maxhp;
    p.heals += heal;
    p.badges |= badges;
    word |= bit;
    seen = 1;
    if (live) {
        p.score += r;
        rewards[i] = r;
    }
    s[13] = live ? r : 0;
    s[83] = p.heals;
    s[84] = p.score;
}
} // namespace haunted

extern "C" int rl_haunted_reward(cudaStream_t stream, uint32_t n, uint32_t slots,
                                 haunted::Progress *progress, uint8_t *visited,
                                 float *senses, float *reward, const uint8_t *reset, uint32_t live) {
    haunted::reward<<<(n + 127) / 128, 128, 0, stream>>>(
        n, slots, progress, visited, senses, reward, reset, live);
    return cudaGetLastError();
}

extern "C" int rl_haunted_v2c(cudaStream_t stream, uint32_t n, const uint8_t *ram,
                              const uint8_t *prev, const uint8_t *released, uint8_t *out) {
    haunted::observe<true><<<(n + 3) / 4, 128, 0, stream>>>(n, ram, prev, released, out);
    return cudaGetLastError();
}

extern "C" int rl_haunted_obs(cudaStream_t stream, uint32_t n, const uint8_t *ram,
                              const uint8_t *prev, const uint8_t *released, uint8_t *out) {
    haunted::observe<false><<<(n + 3) / 4, 128, 0, stream>>>(n, ram, prev, released, out);
    return cudaGetLastError();
}

extern "C" int rl_haunted_inject(cudaStream_t stream, uint32_t n, const haunted::Noise *cfg,
                                 haunted::Control *state, const uint8_t *reset, const uint8_t *ghost,
                                 uint8_t *prev, uint8_t *released, uint8_t *human, uint8_t *sticky, uint8_t *out) {
    haunted::inject<<<(n + 127) / 128, 128, 0, stream>>>(n, *cfg, state, reset, ghost, prev, released,
                                                        human, sticky, out);
    return cudaGetLastError();
}

// Independent integer HAUNTED_NET_V1 inference. No floating-point arithmetic,
// batched matrix library or training model is involved. One CTA per ghost.
namespace haunted {
using S = int8_t;
using Scale = uint16_t;
struct Network {
    U d, f, experts, blocks;
    const S *embed, *enc, *in, *out, *up, *down, *router, *head, *gelu;
    const Scale *enc_s, *in_s, *out_s, *up_s, *down_s;
};

__device__ int rounded(int x, int divisor) {
    int q = (abs(x) + divisor / 2) / divisor;
    return x < 0 ? -q : q;
}
__device__ int clipped(int x) { return min(127, max(-127, x)); }
__device__ int dot(const S *w, const int *x, U width, U row) {
    int sum = 0;
    for (U k = 0; k < width; ++k) sum += int(w[row * width + k]) * x[k];
    return sum;
}
__device__ int project(const S *w, const Scale *s, const int *x, U width, U row) {
    // Max width 256. Even at scale 65535 an int32 holds the entire product.
    return rounded(dot(w, x, width, row) * int(s[row]), 256);
}
__device__ void norm(U width, const int *x, int *out, int *scratch) {
    U j = threadIdx.x;
    scratch[j] = j < width ? x[j] * x[j] : 0;
    __syncthreads();
    for (U k = 64; k; k >>= 1) {
        if (j < k) scratch[j] += scratch[j+k];
        __syncthreads();
    }
    if (j < width) {
        int a = scratch[0] / int(width) + 1, root = 0;
        for (int bit = 64; bit; bit >>= 1)
            if ((root + bit) * (root + bit) <= a) root |= bit;
        out[j] = clipped(rounded(x[j] * 127, 8 * root));
    }
    __syncthreads();
}
__global__ void forward(Network net, const B *observations, const S *state,
                        S *next, B *experts, int *logits) {
    U i = blockIdx.x, j = threadIdx.x;
    U d = net.d, f = net.f;
    __shared__ int x[128], v[256], scratch[128], h[128];
    __shared__ U expert;
    const B *obs = observations + size_t(i) * WIDTH;
    for (U k = j; k < WIDTH; k += 128) {
        U g = k < 110 ? 0 : (k < 134 ? 1 + (k-110) % 3 : 4 + k-134);
        v[k] = net.embed[g * 256 + obs[k]];
    }
    __syncthreads();
    if (j < d) x[j] = clipped(project(net.enc, net.enc_s, v, WIDTH, j));
    __syncthreads();
    norm(d, x, v, scratch);
    if (j < d) {
        U slot = i * d + j;
        int decay = 256 - (128 >> (j / (d/4)));
        h[j] = clipped(rounded(state[slot] * decay, 256) + project(net.in, net.in_s, v, d, j));
        next[slot] = S(h[j]);
    }
    __syncthreads();
    if (j < d) x[j] = clipped(x[j] + clipped(project(net.out, net.out_s, h, d, j)));
    __syncthreads();
    for (U b = 0; b < net.blocks; ++b) {
        norm(d, x, v, scratch);
        if (j < net.experts) scratch[j] = dot(net.router, v, d, b * net.experts + j);
        __syncthreads();
        if (!j) {
            U winner = 0;
            for (U k = 1; k < net.experts; ++k)
                if (scratch[k] > scratch[winner]) winner = k;
            experts[i * net.blocks + b] = winner;
            expert = b * net.experts + winner;
        }
        __syncthreads();
        for (U k = j; k < f; k += 128) {
            int z = clipped(project(net.up, net.up_s, v, d, expert * f + k));
            // Store hiddens separately until every warp has read the prenorm.
            if (k < 128) h[k] = net.gelu[B(z)];
            else scratch[k-128] = net.gelu[B(z)];
        }
        __syncthreads();
        if (j < f) v[j] = h[j];
        if (j+128 < f) v[j+128] = scratch[j];
        __syncthreads();
        if (j < d) x[j] = clipped(x[j] + clipped(project(net.down, net.down_s, v, f, expert*d+j)));
        __syncthreads();
    }
    norm(d, x, v, scratch);
    if (j < 8) logits[i * 8 + j] = dot(net.head, v, d, j);
}
} // namespace haunted

extern "C" int rl_haunted_forward(cudaStream_t stream, uint32_t n, const haunted::Network *net,
                                  const uint8_t *obs, const int8_t *state, int8_t *next,
                                  uint8_t *experts, int *logits) {
    haunted::forward<<<n, 128, 0, stream>>>(*net, obs, state, next, experts, logits);
    return cudaGetLastError();
}
