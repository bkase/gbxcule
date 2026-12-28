#ifndef GBXCULE_CUDA_H
#define GBXCULE_CUDA_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

// Flat Blood FFI boundary. No CUDA headers or device pointers in the API.
// RTC register i occupies bits [8*i,8*i+7] of live and snapshot.
typedef struct {
    uint64_t instr_count, cycle_count, live, snapshot, sub, last;
    uint32_t pc, sp, a, f, b, c, d, e, h, l;
    uint32_t ime, ime_delay, halted, frame_cycle, trap, trap_opcode;
    uint32_t ie, irq, select, action, serial_len, overflow;
    uint32_t div, tac, tima, tma, delay;
    uint32_t lcdc, ly, lyc, wy, stat, prev, dot, window, next_dot;
    uint32_t boot, enabled, lo, hi, bank, mode, rom0, rom1, ram_off, rtc_sel, latched;
    uint32_t reserved;
} GbState;

typedef struct {
    uint32_t count, kind, has_rtc, block_size, capacity;
} GbConfig;

typedef struct {
    uint32_t frames, release, observe, reward, packed, bg;
} GbSchedule;

// Returns cudaError_t. Slices are (pointer, element count). Upload a single
// state, broadcast it to the vector and allocate one stream and reset slot.
int gb_create(uint64_t *handle, const GbConfig *, const GbState *, const uint8_t *rom, size_t,
              const uint8_t *boot, size_t, const uint8_t *ram, size_t, const uint8_t *cart, size_t,
              const uint8_t *serial, size_t, const uint8_t *lines, size_t, const float *obs, size_t,
              float reward);
void gb_destroy(uint64_t handle);
int gb_upload(uint64_t handle, const uint8_t *actions, size_t);
int gb_step_batch(uint64_t handle, const GbSchedule *, uint32_t first, uint32_t steps);
int gb_sync(uint64_t handle, uint32_t *trapped);
int gb_capture(uint64_t handle, uint32_t source);
int gb_restore(uint64_t handle, uint32_t mask_row, uint32_t times);
int gb_read(uint64_t handle, uint32_t env, GbState *, uint8_t *ram, size_t, uint8_t *cart, size_t,
            uint8_t *serial, size_t, uint8_t *lines, size_t, float *obs, size_t, float *reward,
            uint8_t *packed, size_t, uint8_t *frame, size_t);

#ifdef __cplusplus
}
#endif
#endif
