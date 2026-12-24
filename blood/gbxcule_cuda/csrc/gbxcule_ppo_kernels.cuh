// Device-only operations between BF16 Tensor Core GEMMs. All offsets are
// elements, in FastDualLobeActorCritic.named_parameters() order.
#pragma once
#include "gbxcule_ppo_native.h"
#include <cuda_bf16.h>
#include <cuda_runtime.h>

namespace native_ppo {
using U = uint32_t;
using B = uint8_t;
using BF = __nv_bfloat16;
constexpr U VW = 0, VB = VW + 360 * 96, MAP = VB + 96, STAGE = MAP + 256 * 16,
            X = STAGE + 2 * 16, Y = X + 256 * 8, RW = Y + 256 * 8,
            RB = RW + 96 * 96, FW = RB + 96, FB = FW + 192 * 128,
            HW = FB + 128, HB = HW + 128 * 18, PARAMS = HB + 18;
static_assert(PARAMS == 79218);
constexpr U block = 256;
__host__ __device__ constexpr U grid(U n) { return (n + block - 1) / block; }

struct Optimizer {
    float *param, *grad, *m, *v, *partials;
    BF *weight, *dw;
};
struct Counters {
    U step, cursor;
    float norm, scale, step_size, correction;
};
struct Batch {
    BF *image, *ram, *joined, *fusion, *out, *dout, *dfusion, *djoined, *dram;
    uchar4 *ids;
    B *actions;
    float *head, *dhead, *logp, *adv, *ret;
};
struct Rollout {
    B *pixels, *actions, *done;
    float *senses, *rewards, *logp, *values, *adv, *ret;
    BF *pooled;
    U *rng;
};

__global__ void cast_weights(Optimizer opt) {
    U i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < PARAMS) opt.weight[i] = BF(opt.param[i]);
}

__global__ void init_inputs(Rollout r, GbPpoConfig c) {
    U i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < c.n) r.rng[i] = max(i + c.seed, 1u) * 2654435761u;
    if (c.isolated && i < c.n * c.steps) {
        r.rewards[i] = float(int(i % 13) - 6) / 128.f * c.reward_scale;
        r.done[i] = 0;
    }
}

// Both multipliers are odd, so this keyed shuffle of 32-bit integers has
// unique keys. A radix sort therefore visits each row exactly once per epoch.
__global__ void keys_for_epoch(U n, U seed, Counters *counter, U *keys, U *indices) {
    U i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    if (!i) counter->cursor = 0;
    U x = i + seed + 0x9e3779b9u * counter->step;
    x = (x ^ (x >> 16)) * 0x7feb352du;
    x = (x ^ (x >> 15)) * 0x846ca68bu;
    keys[i] = x ^ (x >> 16);
    indices[i] = i;
}

__device__ U lookup(uchar4 id, U channel) {
    if (channel < 16) return MAP + 16 * id.x + channel;
    if (channel < 24) return X + 8 * id.y + channel - 16;
    if (channel < 32) return Y + 8 * id.z + channel - 24;
    return STAGE + 16 * id.w + channel - 32;
}

// One warp per observation. Cache the pooled view during rollout, then
// gather 720 bytes instead of reading and decoding 1440 bytes every epoch.
template <bool train>
__global__ void features(U n, Rollout r, Batch b, const BF *weights, U offset,
                         const U *order, const Counters *counter) {
    U i = (blockIdx.x * blockDim.x + threadIdx.x) / 32, lane = threadIdx.x % 32;
    if (i >= n) return;
    U j = train ? order[counter->cursor + i] : offset + i;
    const float *s = r.senses + j * 48;
    uchar4 id = make_uchar4(__float2uint_rn(255.f * s[0]), __float2uint_rn(255.f * s[1]),
                            __float2uint_rn(255.f * s[2]), s[39] != 0);
    if (!lane) {
        b.ids[i] = id;
        if constexpr (train) {
            b.actions[i] = r.actions[j];
            b.logp[i] = r.logp[j];
            b.adv[i] = r.adv[j];
            b.ret[i] = r.ret[j];
        }
    }
    if (lane < 24) {
        U col = 2 * lane;
        auto dst = reinterpret_cast<__nv_bfloat162 *>(b.ram + i * 96);
        dst[lane] = __float22bfloat162_rn(reinterpret_cast<const float2 *>(s)[lane]);
        dst[lane + 24] = *reinterpret_cast<const __nv_bfloat162 *>(weights + lookup(id, col));
    }
    if constexpr (train) {
        auto in = reinterpret_cast<const uint4 *>(r.pooled + j * 360);
        auto out = reinterpret_cast<uint4 *>(b.image + i * 360);
        out[lane] = in[lane];
        if (lane < 13) out[lane + 32] = in[lane + 32];
    }
}

__global__ void select_head(U n, Batch b, float *bootstrap) {
    U i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const BF *src = b.out + 18 * i + 9 * b.ids[i].w;
    if (bootstrap) bootstrap[i] = float(src[8]);
#pragma unroll
    for (int j = 0; j < 9; ++j) b.head[9 * i + j] = float(src[j]);
}
__global__ void route_grad(U n, Batch b) {
    U i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    bool stage = b.ids[i].w;
#pragma unroll
    for (int j = 0; j < 9; ++j) {
        BF g = BF(b.dhead[i * 9 + j]);
        b.dout[i * 18 + j] = stage ? BF(0) : g;
        b.dout[i * 18 + 9 + j] = stage ? g : BF(0);
    }
}

__global__ void relu_grad(U count, const BF *x, BF *dx) {
    U i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= count / 8) return;
    auto a = reinterpret_cast<const uint4 *>(x)[i];
    auto v = reinterpret_cast<uint4 *>(dx)[i];
#pragma unroll
    for (int k = 0; k < 8; ++k)
        if (!reinterpret_cast<unsigned short *>(&a)[k])
            reinterpret_cast<unsigned short *>(&v)[k] = 0;
    reinterpret_cast<uint4 *>(dx)[i] = v;
}

// Each warp owns 16 rows and 24 pairs of embedding channels. Accumulate
// repeats locally before scattering, especially the two hot stage rows.
__global__ void embedding_grad(U n, Batch b, float *grad) {
    U base = (blockIdx.x * blockDim.x + threadIdx.x) / 32 * 16;
    U col = threadIdx.x % 32 * 2;
    if (col >= 48 || base >= n) return;
    float2 accum[2]{};
    U prev = lookup(b.ids[base], col);
#pragma unroll 4
    for (U row = base; row < min(n, base + 16); ++row) {
        U slot = lookup(b.ids[row], col);
        auto pair = reinterpret_cast<const __nv_bfloat162 *>(b.dram + row * 96 + 48 + col);
        float2 g = __bfloat1622float2(*pair);
        if (col < 32 && prev != slot) {
            atomicAdd(grad + prev, accum[0].x);
            atomicAdd(grad + prev + 1, accum[0].y);
            accum[0] = {};
            prev = slot;
        }
        U k = col >= 32 ? b.ids[row].w : 0;
        accum[k].x += g.x;
        accum[k].y += g.y;
    }
    if (col >= 32) {
        prev = STAGE + col - 32;
        atomicAdd(grad + prev + 16, accum[1].x);
        atomicAdd(grad + prev + 17, accum[1].y);
    }
    atomicAdd(grad + prev, accum[0].x);
    atomicAdd(grad + prev + 1, accum[0].y);
}

constexpr U BIASES = 192 + 128 + 18;
// Linear bias gradients use FP32 sums followed by one BF16 rounding,
// just like autocast's backward through the bias cast.
__global__ void sum_bias(U n, Batch b, float *partial) {
    U col = 32 * blockIdx.x + threadIdx.x;
    U stride = col < 192 ? 192 : col < 320 ? 128 : 18;
    const BF *src = col < 192 ? b.djoined : col < 320 ? b.dfusion : b.dout;
    U pos = col < 192 ? col : col < 320 ? col - 192 : col - 320;
    float sum = 0;
    if (col < BIASES)
        for (U row = 256 * blockIdx.y + threadIdx.y; row < min(n, 256 * blockIdx.y + 256); row += 8)
            sum += float(src[stride * row + pos]);
    __shared__ float sums[8][32];
    sums[threadIdx.y][threadIdx.x] = sum;
    __syncthreads();
    if (!threadIdx.y && col < BIASES) {
#pragma unroll
        for (int j = 1; j < 8; ++j) sum += sums[j][threadIdx.x];
        partial[blockIdx.y * BIASES + col] = sum;
    }
}
__global__ void finish_bias(U rows, const float *partial, BF *dw) {
    U c = threadIdx.x;
    float sum = 0;
    for (U i = 0; i < rows; ++i) sum += partial[i * BIASES + c];
    U base = c < 96 ? VB : c < 192 ? RB - 96 : c < 320 ? FB - 192 : HB - 320;
    dw[base + c] = BF(sum);
}

__device__ float block_sum(float x) {
    __shared__ float sums[block / 32];
    for (U d = 16; d; d >>= 1) x += __shfl_down_sync(0xffffffff, x, d);
    if ((threadIdx.x & 31) == 0) sums[threadIdx.x / 32] = x;
    __syncthreads();
    x = threadIdx.x < block / 32 ? sums[threadIdx.x] : 0;
    for (U d = 4; d; d >>= 1) x += __shfl_down_sync(0xffffffff, x, d);
    return x;
}
__global__ void norm_partials(Optimizer o) {
    U i = blockIdx.x * blockDim.x + threadIdx.x;
    float g = 0;
    if (i < PARAMS) {
        g = i >= MAP && i < RW ? o.grad[i] : float(o.dw[i]);
        o.grad[i] = g;
    }
    float sum = block_sum(g * g);
    if (!threadIdx.x) o.partials[blockIdx.x] = sum;
}
__global__ void prepare_step(Optimizer o, Counters *c, GbPpoConfig cfg) {
    float sum = 0;
    for (U i = threadIdx.x; i < grid(PARAMS); i += block) sum += o.partials[i];
    sum = block_sum(sum);
    if (!threadIdx.x) {
        c->norm = sqrtf(sum);
        c->scale = cfg.grad_clip ? fminf(1.f, cfg.grad_clip / (c->norm + 1e-6f)) : 1.f;
        ++c->step;
        c->cursor += cfg.batch;
        c->step_size = cfg.lr / float(1. - pow(.9, double(c->step)));
        c->correction = sqrtf(float(1. - pow(.999, double(c->step))));
    }
}
// BloodPPO uses AdamW with decoupled weight decay set to zero.
__global__ void adamw(Optimizer o, const Counters *c, float *clipped) {
    U i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= PARAMS) return;
    float g = o.grad[i] * c->scale;
    // Last operation of the update. The unneeded GEMM workspace is safe
    // to reuse for inspecting the exact FP32 gradient consumed by Adam.
    clipped[i] = g;
    float m = o.m[i] = .9 * o.m[i] + .1 * g;
    float v = o.v[i] = .999 * o.v[i] + .001 * g * g;
    float p = o.param[i] -= c->step_size * m / (sqrtf(v) / c->correction + 1e-8f);
    o.weight[i] = BF(p);
}
__global__ void scale_rewards(U n, float *r, float scale) {
    U i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) r[i] *= scale;
}
__global__ void variance(U n, const float *r, const float *v, double *sums) {
    U i = blockIdx.x * blockDim.x + threadIdx.x;
    double a = i < n ? r[i] : 0, b = i < n ? r[i] - v[i] : 0;
    double x[4] = {a, a * a, b, b * b};
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        for (U d = 16; d; d >>= 1) x[j] += __shfl_down_sync(0xffffffff, x[j], d);
        if (!(threadIdx.x & 31)) atomicAdd(sums + j, x[j]);
    }
}
} // namespace native_ppo
