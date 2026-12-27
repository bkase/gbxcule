#ifndef GBXCULE_TAS_H
#define GBXCULE_TAS_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

// Synchronous host ABI. All pointers except the opaque handle refer to host
// memory. Return values are cudaError_t (zero on success). One caller per handle.
typedef struct TasEngine TasEngine;

typedef struct {
    uint64_t cycles, instructions, wram_hash;
    uint32_t frame, first_non_rom_frame, non_rom_instrs;
    uint16_t pc, sp, af, bc, de, hl;
    uint16_t first_non_rom_pc, sp_min, sp_max, event_bits_set;
    uint8_t pc_region_mask, trapped, trap_opcode, rom_bank;
    uint8_t cur_map, x, y, party_count, bag_count, badges, hof_flag, text_box_id;
    uint8_t menu_cursor, menu_swap, save_status, credits_mons;
} TasTelemetry;

enum { TAS_CART = 32768, TAS_BUS = 65536, TAS_BOOT = 256 };

// DMG, MBC3 without RTC. Provide the 256-byte PyBoy DMG boot ROM separately.
int gb_tas_create(TasEngine **out, uint32_t count, uint32_t slots,
                  const uint8_t *rom, size_t rom_size, const uint8_t *boot);
void gb_tas_destroy(TasEngine *engine);
const char *gb_tas_error(int code);
size_t gb_tas_device_bytes(TasEngine *engine);
size_t gb_tas_state_bytes(void);

// Null indices means every environment in order. Indices must be unique.
// cart_rows is 0 (clear), 1 (broadcast), or n (one SRAM image per index).
int gb_tas_reset_cold(TasEngine *, const uint32_t *indices, uint32_t n,
                      const uint8_t *cart, uint32_t cart_rows);
int gb_tas_power_cycle(TasEngine *, const uint32_t *indices, uint32_t n);

// Frame-major input. rows=1 broadcasts one row over time, otherwise rows=frames.
// One byte per environment: A B Select Start Right Left Up Down, least bit first.
int gb_tas_step_frames(TasEngine *, const uint8_t *masks, uint32_t rows, uint32_t frames);
int gb_tas_step_cycles(TasEngine *, const uint8_t *masks, uint32_t cycles);
// Play the first n lanes with per-lane lengths (0 skips a lane). For cycles
// rows must be 1. For frames the row stride is n.
int gb_tas_play(TasEngine *, const uint8_t *masks, uint32_t rows, const uint32_t *lengths,
                uint32_t n, int cycles);
int gb_tas_peek_wram(TasEngine *, const uint32_t *addresses, uint32_t width, uint8_t *out);

// One table per lane. Entry 0 holds the number of records in cycles.
// Address 0xffff marks the end of a tick. Other addresses are SRAM offsets.
typedef struct {
    uint64_t cycles;
    uint32_t frame;
    uint16_t address;
    uint8_t before, after;
} TasWrite;
int gb_tas_journal(TasEngine *, uint32_t n, uint8_t mask, uint32_t frames,
                   uint32_t capacity, TasWrite *out);

// All transfers are between different arrays. Repeated sources are allowed,
// duplicate destinations and reads from uninitialized pool slots are rejected.
int gb_tas_snapshot_to_pool(TasEngine *, const uint32_t *envs, const uint32_t *slots, uint32_t n);
int gb_tas_restore_from_pool(TasEngine *, const uint32_t *slots, const uint32_t *envs, uint32_t n);
int gb_tas_fork(TasEngine *, const uint32_t *parent_slots); // count entries
int gb_tas_telemetry(TasEngine *, TasTelemetry *out); // count entries
int gb_tas_read_bus(TasEngine *, uint32_t env, uint8_t *bus);
int gb_tas_read_cart(TasEngine *, uint32_t env, uint8_t *cart);
int gb_tas_read_state(TasEngine *, uint32_t env, uint8_t *state); // opaque, for equality checks

#ifdef __cplusplus
}
#endif
#endif
