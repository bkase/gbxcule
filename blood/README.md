# GBxCuLE on the CPU

The Blood 0.0.21 workspace contains the `gbxcule_core` library and `gbxcule_cli` executable. Both use only the Blood standard library. Run these commands from the repository root with Blood and Clang installed.

```sh
export PATH="$HOME/.blood/bin:$HOME/.local/bin:/usr/local/cuda/bin:$PATH"
mkdir -p target
blood load .
blood test
blood check && blood lint
blood build gbxcule_cli.main --opt 3 --lto thin -o target/gbxcule
target/gbxcule roms --out target/roms
target/gbxcule bench --rom target/roms/ALU_LOOP.gb --env-counts 1,64 --json
target/gbxcule verify-trace --rom target/roms/PPU_WINDOW.gb --steps 4 \
    --frames-per-step 1 --release-after-frames 1 --render-bg
```

## Using the emulator

`VecCpuEnv` owns a shared ROM and boot ROM. Each environment stores 8,192 bytes of VRAM, 8,192 bytes of WRAM, 160 bytes of OAM, 96 bytes at FEA0–FEFF, and 256 bytes at FF00–FFFF. These total 16,896 bytes (16.5 KiB). Cartridge RAM, machine state, serial output, and preallocated observations and pixels are separate. Only environment zero stores the 144 scanline latches and the full frame.

Fill `VecCpuEnv.actions` with `pokemonred_puffer_v1` IDs and call `step` with a `Schedule` and a `std.tasks.PoolTasks` provider. The parallel step partitions environments across workers. `ResetCache.capture` takes a single environment and `restore` copies it to every nonzero entry of a byte mask. Use a snapshot from environment zero to preserve historical scanline latches. Secondary environments reconstruct them from the current LCD registers.

The CLI accepts DMG state versions 9–15 through `--state`. The library also exports `save_v9` for the project's v9 format. Three timing options address differences between the reference implementations.

| Option | Default for | Behavior |
| --- | --- | --- |
| `--timing warp` | Library and `bench` | ABI v7 stepping, including the reference's immediate EI, STOP trap, HALT wake behavior, LCD transitions and state loader offsets |
| `--timing pyboy` | `verify-trace` | PyBoy interrupt and timer scheduling, LCD latching, serial output and PyBoy state layout |
| `--timing sm83` | Explicit selection | Warp stepping with a one-instruction EI delay and two-byte STOP handling, using PyBoy state layout |

The RTC advances in emulated cycles. Loading a state never consults the wall clock.

Both commands default to 24 frames per step, releasing the action after 8 frames. Use `--action-gen noop`, `striped` or `seeded_random` with `--seed`. The default action is NOOP. The benchmark measures 100 steps after 10 warmup steps. All stages emulate the CPU. The stage selects which additional outputs to compute (`full_step`, `emulate_only`, `obs_only` or `reward_only`). A zero frame count allows isolated post-processing.

`verify-trace` writes a JSON object with one record per step and environment in `steps[step][env]`, plus `final[env]`. Each record includes registers, flags, counters, a CPU hash excluding counters, WRAM and OAM hashes, cumulative serial bytes in hex, reward, and 32 observations. `--mem-region C000:E000` specifies the default half-open hexadecimal range. `--render-bg` adds a 160×144 scanline-latched frame hash for environment zero. `--render-packed` generates the 80×72 snapshot and its 1,440-byte packed representation for each environment and adds the packed hash to the trace.

## Reproducing the comparisons

The optional Python oracle uses PyBoy and Warp CPU. It disables Warp 1.11's device probe before initialization and checks that only the CPU is available. Generate independent Python reference ROMs first. Supply local copies of `tetris.gb`, `red.gb`, `states/tetris_gameplay.state` and `states/rl_stage1_exit_oak/start.state` for the full suite. The Oak parcel state is tracked in this repository.

```sh
uv run python bench/roms/build_micro_rom.py
uv run python tools/verify_blood.py --only ALU_LOOP PPU_WINDOW JOY_DIVERGE_PERSIST
uv run python tools/verify_blood.py --steps 100 --game-frames 24 --game-actions seeded_random
uv run python tools/verify_blood.py --steps 100 --only tetris red
uv run python tools/verify_blood.py --bench --bench-steps 100 --warmup 10
uv run python tools/verify_blood.py --bench-renderer
```

The oracle checks all 23 ROM SHA-256 digests, then runs the selected inputs separately against each timing profile. It checks CPU state, WRAM, OAM and serial output after every step. Six graphics ROMs also check the latched frame. The joypad ROM runs four environments. Warp comparisons additionally check packed pixels, observations and the kernel reward. For Tetris, the Python loader consumes PyBoy's dummy cartridge RAM bank even though the ROM declares no cartridge RAM.

## CPU measurements

Aggregate emulated frames per second on the 20-core ARM host with Blood 0.0.21, Clang 20 and Warp CPU. These runs used `full_step`, NOOP, 24 frames per step, release after 8, 10 warmup steps and 100 timed steps. Packed runs sample once per step. Red starts at the Oak lab exit.

| ROM | Envs | Warp | Blood | Warp packed | Blood packed |
| --- | ---: | ---: | ---: | ---: | ---: |
| ALU_LOOP | 1 | 3,899 | 36,901 | 4,184 | 36,774 |
| ALU_LOOP | 64 | 4,250 | 378,742 | 4,254 | 382,615 |
| Tetris | 1 | 5,187 | 24,186 | 4,798 | 22,984 |
| Tetris | 64 | 5,329 | 236,061 | 4,923 | 226,902 |
| Red | 1 | 4,198 | 44,020 | 3,934 | 34,300 |
| Red | 64 | 4,288 | 396,828 | 4,019 | 375,477 |

The separate fixed-state packed renderer benchmark measures snapshots per second without advancing the CPU. The median speedups over three runs were 33.3× for Tetris and 18.6× for Red with one environment, and 253.4× and 252.5× respectively with 64.
