# GBxCuLE in Blood

The workspace includes the pure Blood emulator in `gbxcule_core`, the `gbxcule_cuda` library, and the shared `gbxcule_cli` executable. Blood runs cartridge and state loading, action generation, benchmarking, and trace serialization for both backends. The CUDA package uses a small C ABI to run the emulator, renderer and reset kernels on a GB10.

## Build and run

Use Blood 0.0.21 and Clang 20. The combined CLI also needs Linux, CUDA 13.0 and a CUDA runtime on the loader search path. Run from the repository root.

```sh
export PATH="$HOME/.blood/bin:$HOME/.local/bin:/usr/local/cuda/bin:$PATH"
mkdir -p target
blood/build_cuda.sh
blood load .
blood check && blood lint
blood build gbxcule_cli.main --opt 3 --lto thin -o target/gbxcule
target/gbxcule roms --out target/roms
target/gbxcule bench --backend cpu --rom target/roms/ALU_LOOP.gb --env-counts 1,64 --json
flock /tmp/t3-gb10-gpu.lock target/gbxcule bench --backend cuda --rom tetris.gb \
    --state states/tetris_gameplay.state --env-counts 16384 --action-gen seeded_random \
    --warmup 2 --steps 5 --render-packed --json
flock /tmp/t3-gb10-gpu.lock target/gbxcule verify-trace --backend cuda \
    --rom target/roms/PPU_WINDOW.gb --steps 4 --frames-per-step 1 --render-bg --render-packed
```

`blood/build_cuda.sh` compiles the CUDA translation unit for `sm_121` and builds `csrc/libgbxcule_cuda.a`. Blood resolves `lib_dirs` relative to the package and disallows absolute paths and symlinks. The script stages a regular, ignored copy of `libcudart.so` in `csrc` for linking. The system CUDA installation provides the runtime SONAME. Rebuild the archive and relink the CLI after C++ edits.

The core has no CUDA or FFI dependency. On a CPU-only host, run `blood load .` and `blood test -k 'gbxcule_core.'` without building the archive. The name filter matters because Blood can include tests of downstream callers when given a package target.

On a shared GB10, compile outside the lock. Use `flock /tmp/t3-gb10-gpu.lock` for each GPU execution. The Python comparison tools acquire it separately for each GPU subprocess. Run those drivers and `blood/test_cuda.sh` without an outer lock. Blood 0.0.21 links tests on demand, so the test script uses Clang and LLD to wrap only the resulting test executables in `flock`.

## Timing, actions and outputs

The default backend is `cpu`. Both commands accept `--state` for DMG state versions 9–15, `--action-gen noop|striped|seeded_random`, and `--seed` (default 1234). A step defaults to 24 frames with release after 8. The default action is NOOP. The library also exports `save_v9` for the project's v9 format. RTC time comes from emulated cycles.

| Timing | Selection | Behavior |
| --- | --- | --- |
| `warp` | CPU library, CPU bench, both CUDA commands | ABI v7 with immediate EI, STOP trap, HALT wake behavior, LCD transitions and Warp state offsets |
| `pyboy` | CPU verify-trace | PyBoy interrupt, timer, LCD and serial scheduling and state layout |
| `sm83` | Explicit CPU option | Warp stepping with delayed EI and two-byte STOP, using the PyBoy state layout |

CUDA rejects incompatible explicit timing modes. Benchmark defaults are 10 warmup and 100 timed steps. All stages emulate the CPU. `--stage full_step` includes observation v3 and reward v0. Alternatives are `emulate_only`, `obs_only` and `reward_only`. Zero frames isolates post-processing. `--reset` on CUDA bench measures an alternating byte mask, restoring odd-numbered environments.

`verify-trace` writes JSON with `steps[step][env]` and `final[env]`. Each record includes actions, registers, flags, counters, a CPU hash excluding counters, memory and OAM hashes, cumulative serial output, trap/overflow indicators, reward, and 32 observations. `--mem-region C000:E000` selects the default half-open hexadecimal range. `--render-bg` adds the 160×144 scanline-latched frame hash for environment zero. `--render-packed` adds the hash of an 80×72 snapshot with four 2-bit shades per byte, 20 bytes per row, 1,440 bytes per environment.

## Execution model

- **CPU.** `Ppu.next_dot` caches the next mode or line boundary at 80, 250 or 456 dots. LCDC, STAT and LYC writes invalidate it. Slow bus helpers use `@cold`, which also prevents inlining in Blood 0.0.21. `register_run` processes instructions in one immutable ROM bank, permitting ordinary RAM and stack accesses. It returns before a mode, timer, frame or mapper event. The scalar scheduler executes the instruction at the boundary. The zero-allocation step test runs with both renderers enabled.
- **Idle and arithmetic loops.** Both backends advance HALT and repeated stable HRAM polls up to the next observable event. The CPU also batches taken iterations of high-RAM countdown loops up to the next timer, LCD or frame boundary. Multi-line waits require disabled STAT sources and preserve the window counter and VBlank. Short unconditional register loops made of INC, DEC, ADD and SUB can be evaluated as arithmetic series modulo 256. A final ordinary trip establishes flags. The fast paths check instructions, bank boundaries and hardware state independently in every environment.
- **Batching.** `VecCpuEnv.step` consumes one row in `actions`. `step_batch` consumes a step-major action matrix and schedules one work-stealing pass over the environments. Chunks have at least one environment and target 16 chunks per worker. The linear Blood `VecCudaEnv` handle owns a CUDA stream and a one-environment snapshot. Upload the rows once, enqueue `step_batch`, then call `sync` or `read`. Benchmarks synchronize at the warmup and measurement boundaries. Trace mode intentionally reads every step. Close the handle with `defer gbxcule_cuda.VecCudaEnv.close(move gpu)`.
- **CUDA.** One thread runs one machine. The kernel loads and stores 240 bytes of scalar state through coalesced word planes. It uses cached ROM/RAM offsets, read-only ROM and boot ROM loads, lazy MBC3 RTC updates, timer edges and ABI v7 DMA and serial behavior. The final build uses 112 registers per emulator thread. `ptxas` reports zero stack bytes and zero spill stores or loads. The pure Blood renderer processes tile spans. The CUDA renderer uses one warp per scanline, ballots the 40 OAM candidates once and shares at most ten sprite rows via shuffles. Only environment zero needs historical line latches and a full frame.
- **Reset.** `ResetCache.capture` on CPU and `VecCudaEnv.capture` on CUDA snapshot one environment. CUDA `restore` selects an uploaded mask row. One block per destination copies the state, RAM, optional cartridge RAM, serial buffer, observations, reward, pixels and applicable latches in a single kernel. The same kernel adjusts the number of trapped machines, so `sync` reports any traps left after a partial reset. Aligned byte ranges use `uint4` transfers. Capture environment zero when historical latches matter. Secondary snapshots reconstruct them from current LCD registers.

### Memory and build cost

The mutable bus uses 8,192 bytes each for VRAM and WRAM, 160 for OAM, 96 for FEA0–FEFF and 256 for FF00–FFFF. Echo RAM aliases WRAM. The 16,896-byte stride is already a multiple of 128. ROM and boot ROM are shared.

| Allocation | Warp | Blood CUDA |
| --- | ---: | ---: |
| Mutable bus per environment | 65,536 B | 16,896 B |
| Mutable bus at 16,384 environments | 1,024 MiB | 264 MiB |
| Bus plus Red's cartridge RAM per environment | 98,304 B | 49,664 B |

The 3.88× reduction applies to the bus. CUDA also reserves 240 bytes for scalar state, 1,024 for serial, 1,440 for packed pixels, 132 for outputs, and one byte per uploaded action row per environment. That totals 19,732 bytes before actions and optional cartridge RAM, plus vector-level alignment, shared data and the snapshot. Cartridge RAM is allocated only for nonzero cartridge sizes.

On the DGX Spark, the CUDA build script took 1.70 s. With a fresh Blood database and `BLOOD_OBJ_CACHE=0`, `blood load .` took 0.51 s and the optimized build and link took 1.75 s. Total time was 3.96 s. The executable matched the build from an existing database byte for byte. The previously recorded Warp cold compile was 1,227 s. The sweeps reused the cached Warp kernel.

## Reproduce verification

Supply local `tetris.gb`, `red.gb`, `states/tetris_gameplay.state` and `states/rl_stage1_exit_oak/start.state`. The Oak parcel state is tracked. The Python loader consumes the dummy 8 KiB bank serialized by PyBoy for Tetris even though the cartridge declares no RAM.

```sh
blood test -k 'gbxcule_core.' -k 'gbxcule_cli.'
blood/test_cuda.sh
uv run python bench/roms/build_micro_rom.py
uv run python tools/verify_blood.py --steps 100 --game-frames 24 --game-actions seeded_random
uv run python tools/verify_blood.py --steps 100 --game-frames 1 --game-actions seeded_random --only red tetris
uv run python tools/verify_blood_cuda.py --steps 10 --mem-region 0000:10000
uv run python tools/verify_blood_cuda.py --steps 5 --warp-cuda
```

| Check | Result |
| --- | --- |
| Blood unit tests | 33 core, 2 CLI and 4 CUDA passed, including all 512 opcode slots and masked restore from primary and secondary environments |
| Independent Python micro-ROMs | 23/23 SHA-256 digests matched |
| CPU with PyBoy and Warp CPU timing | 52/52 traces at 100 steps, plus 6/6 one-frame game traces |
| Blood CUDA against Blood CPU with Warp timing | 27/27 at 10 steps with the whole address space and 27/27 at 5 steps with WRAM |
| Direct Warp CUDA comparison | 27/27 at 5 steps, including packed output and the environment-zero frame |

The CPU oracle uses separate PyBoy and Warp timing profiles and disables the Warp CUDA probe. The GPU suite covers all 23 micro-ROMs, Tetris at boot and in gameplay, and both Red states. It uses four environments for the games and JOY_DIVERGE_PERSIST. Graphics and DMA ROMs step one frame at a time. The rest step 24. The joypad ROM uses striped actions and the other GPU checks use seeded random actions.

## Throughput on the DGX Spark

These tables show aggregate emulated frames per second on the 20-core ARM CPU and NVIDIA GB10. All sweeps used `full_step`, 24 frames, release after 8, `seeded_random` actions with seed 1234, two warmup steps and five timed steps. Both phases use the same row sequence starting at step zero after warmup. Packed runs also render one snapshot per step. Red exit means the Oak lab exit state.

**Interpret ALU_LOOP separately.** Its four-instruction loop qualifies for arithmetic folding and ignores the joypad. The large effective FPS on this ROM measures that optimization. Tetris and Red exercise much broader instruction mixes. Independently generated actions can still yield identical paths, particularly during boot.

### CPU

Blood values are medians of three runs with 20 workers and single-environment runs pinned to CPU 19. Warp CPU used one run per cell. Phase 1 is commit `d96a5af`, which generated actions inside the timed loop and invoked the worker pool each step. Phase 2 and the Warp driver precompute actions. The five-step samples are short, especially on ALU_LOOP. The speedup column compares unpacked runs.

| Input | Envs | Warp CPU | Phase 1 | Phase 2 | P2 / P1 | Warp packed | P1 packed | P2 packed |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| ALU_LOOP | 1 | 4,217 | 37,633 | 20,380,435 | 541.56× | 4,185 | 36,694 | 9,433,962 |
| ALU_LOOP | 64 | 4,274 | 402,234 | 54,230,777 | 134.82× | 4,281 | 411,225 | 38,932,401 |
| ALU_LOOP | 256 | 4,299 | 503,002 | 110,649,671 | 219.98× | 4,283 | 513,856 | 69,323,621 |
| ALU_LOOP | 512 | 4,298 | 535,668 | 158,775,280 | 296.41× | 4,282 | 530,190 | 99,465,760 |
| ALU_LOOP | 1,024 | 4,291 | 535,667 | 88,086,969 | 164.44× | 4,281 | 539,483 | 73,282,006 |
| Tetris state | 1 | 5,145 | 24,312 | 262,585 | 10.80× | 4,782 | 24,312 | 233,309 |
| Tetris state | 64 | 5,317 | 247,682 | 3,138,937 | 12.67× | 4,919 | 257,295 | 2,983,683 |
| Tetris state | 256 | 5,314 | 322,967 | 3,702,652 | 11.46× | 4,924 | 325,469 | 3,322,445 |
| Tetris state | 512 | 5,316 | 340,504 | 3,956,017 | 11.62× | 4,920 | 337,118 | 3,531,425 |
| Tetris state | 1,024 | 5,318 | 344,592 | 3,668,588 | 10.65× | 4,921 | 343,221 | 3,468,675 |
| Red exit | 1 | 4,199 | 38,741 | 74,443 | 1.92× | 3,931 | 38,263 | 71,150 |
| Red exit | 64 | 4,317 | 345,298 | 723,765 | 2.10× | 4,041 | 357,799 | 754,448 |
| Red exit | 256 | 4,318 | 484,141 | 979,036 | 2.02× | 4,040 | 474,518 | 919,794 |
| Red exit | 512 | 4,321 | 503,186 | 990,233 | 1.97× | 4,041 | 499,587 | 979,404 |
| Red exit | 1,024 | 4,314 | 520,066 | 1,017,869 | 1.96× | 4,038 | 517,853 | 984,121 |

Saved Tetris peaked at 3.96M FPS with 512 environments. Red reached 1.02M FPS with 1,024, a 1.96× gain over Phase 1. Its single-environment gain was 1.92×. Short ALU_LOOP batches can spend more time scheduling than emulating, so they scale unevenly.

The AArch64 static profile of `emulate` went from 3,071 to 2,992 instructions. Committing the CPU registers before calling the arithmetic shortcut reduced the compiler's estimated spills in `register_run` from 95 to 14 during tuning. Use `blood profile gbxcule_cli.main --release --static` and `blood profile gbxcule_cli.main --release --fn emulate --asm --limit 1` to inspect code generation. The host kernel blocked live perf sampling, so these are static counts.

### CUDA

Both runtimes used pre-uploaded action rows, a CUDA stream and one synchronization per timed batch. Each cell is a separate run. Warp 1.11 rejects its flat 2,147,483,648-element RAM array at 32,768 environments, so those cells are blank. Small differences between paired runs include clock and scheduling variation.

| Input | Envs | Warp CUDA | Blood CUDA | Speedup | Warp packed | Blood packed | Packed speedup |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| ALU_LOOP | 64 | 4,379 | 10,355,484 | 2,364.69× | 4,350 | 10,192,111 | 2,342.95× |
| ALU_LOOP | 512 | 21,757 | 82,929,753 | 3,811.62× | 21,613 | 75,682,454 | 3,501.78× |
| ALU_LOOP | 2,048 | 80,935 | 331,547,166 | 4,096.48× | 80,871 | 253,112,931 | 3,129.82× |
| ALU_LOOP | 8,192 | 292,030 | 1,137,834,406 | 3,896.29× | 291,782 | 570,136,723 | 1,953.98× |
| ALU_LOOP | 16,384 | 310,442 | 1,824,216,180 | 5,876.20× | 308,102 | 595,971,987 | 1,934.34× |
| ALU_LOOP | 32,768 | — | 1,854,348,109 | — | — | 598,775,788 | — |
| Tetris state | 64 | 2,643 | 13,802 | 5.22× | 2,641 | 13,808 | 5.23× |
| Tetris state | 512 | 15,720 | 106,281 | 6.76× | 15,662 | 106,244 | 6.78× |
| Tetris state | 2,048 | 61,447 | 427,457 | 6.96× | 61,148 | 426,827 | 6.98× |
| Tetris state | 8,192 | 249,887 | 1,576,875 | 6.31× | 246,193 | 1,567,293 | 6.37× |
| Tetris state | 16,384 | 255,597 | 2,698,981 | 10.56× | 253,989 | 2,668,742 | 10.51× |
| Tetris state | 32,768 | — | 2,828,629 | — | — | 2,786,316 | — |
| Tetris boot | 64 | 6,072 | 17,107 | 2.82× | 6,074 | 17,105 | 2.82× |
| Tetris boot | 512 | 28,901 | 136,787 | 4.73× | 28,840 | 136,771 | 4.74× |
| Tetris boot | 2,048 | 113,670 | 546,496 | 4.81× | 113,063 | 546,108 | 4.83× |
| Tetris boot | 8,192 | 412,244 | 2,102,140 | 5.10× | 409,058 | 2,088,812 | 5.11× |
| Tetris boot | 16,384 | 428,707 | 3,570,889 | 8.33× | 423,620 | 3,635,849 | 8.58× |
| Tetris boot | 32,768 | — | 3,734,402 | — | — | 3,666,600 | — |
| Red exit | 64 | 412 | 3,530 | 8.58× | 410 | 3,531 | 8.62× |
| Red exit | 512 | 2,525 | 26,829 | 10.63× | 2,527 | 26,822 | 10.62× |
| Red exit | 2,048 | 9,902 | 105,994 | 10.70× | 9,884 | 105,924 | 10.72× |
| Red exit | 8,192 | 38,144 | 391,853 | 10.27× | 38,124 | 391,237 | 10.26× |
| Red exit | 16,384 | 39,208 | 665,399 | 16.97× | 39,020 | 663,490 | 17.00× |
| Red exit | 32,768 | — | 707,791 | — | — | 707,344 | — |

With 8,192 environments, one warmup step and three timed steps, 64, 128 and 256 threads per block yielded 2.00M, 1.97M and 1.95M FPS on saved Tetris and 492k, 481k and 486k on Red. The default is 64. Use `--block-size` to repeat the comparison. The 112-register cap avoided spills in the final kernel. Caps of 120 and 128 each produced 16 bytes of spill stores and 24 bytes of spill loads in this build. Set `GBXCULE_REGISTERS` when running the build script to retune.

### Masked reset and fixed-state packed output

The vector size was 16,384. Reset rates count only the 8,192 selected environments per invocation. The Warp implementation launched 36 kernels in this configuration, measured by counting `wp.launch` calls outside the timed loop. Blood launched one. The snapshot rows count outputs per second for a zero-frame `full_step` with packed rendering, including observation and reward work.

| Operation | Warp CUDA / s | Blood CUDA / s | Speedup |
| --- | ---: | ---: | ---: |
| Masked restore, ALU_LOOP | 875,139 | 9,672,107 | 11.05× |
| Masked restore, Red exit | 590,713 | 3,689,206 | 6.25× |
| Packed snapshot, Tetris state | 1,059,310 | 10,039,234 | 9.48× |
| Packed snapshot, Red exit | 899,334 | 9,569,499 | 10.64× |

### Benchmark commands

```sh
uv run python tools/bench_blood.py warp-cpu
BLOOD_THREADS=20 uv run python tools/bench_blood.py cpu
uv run python tools/bench_blood.py warp-cuda
uv run python tools/bench_blood.py cuda --counts 64 512 2048 8192 16384 32768
for backend in warp-cuda cuda; do
    uv run python tools/bench_blood.py "$backend" --reset --cases alu red --counts 16384
    uv run python tools/bench_blood.py "$backend" --snapshots --cases tetris red --counts 16384
done
```

The driver emits JSON Lines. Use `--binary` to supply a Phase 1 executable, `--cases` and `--counts` to narrow a sweep, and `--steps` and `--warmup` to increase sample duration. For single-environment Blood CPU measurements use `taskset -c 19` before the driver command. The older CPU-only renderer comparison is available through `uv run python tools/verify_blood.py --bench-renderer`.
