#ifndef GBXCULE_PPO_NATIVE_H
#define GBXCULE_PPO_NATIVE_H

#include "gbxcule_cuda.h"

#ifdef __cplusplus
extern "C" {
#endif

typedef struct {
    uint32_t n, steps, batch, epochs, seed, isolated, segment, limit;
    double gamma, lambda_;
    float lr, clip, value_coef, entropy_coef, grad_clip, reward_scale;
} GbPpoConfig;

typedef struct {
    uint64_t active_ns, first_ns, gpu_bytes, rss_kib;
    uint32_t trapped, resets, updates;
    float policy, value, entropy, clip_fraction, kl, explained, reward, grad_norm;
} GbPpoMetrics;

// Host memory is borrowed only until create returns. Optional initial parameters
// are contiguous little-endian FP32 in model.parameters() order. Paths are
// counted UTF-8 byte slices. All operations return zero on success.
int gb_ppo_create(uint64_t *handle, const GbPpoConfig *, const GbState *,
                  const uint8_t *rom, size_t, const uint8_t *ram, size_t,
                  const uint8_t *cart, size_t, const uint8_t *weights, size_t,
                  const uint8_t *snapshot, size_t);
int gb_ppo_iterate(uint64_t handle, GbPpoMetrics *);
int gb_ppo_save_weights(uint64_t handle, const uint8_t *output, size_t);
int gb_ppo_verify(uint64_t handle, const uint8_t *input, size_t, const uint8_t *output, size_t);
void gb_ppo_destroy(uint64_t handle);

#ifdef __cplusplus
}
#endif
#endif
