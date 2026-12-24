# GBxCuLE in Blood

The workspace includes the pure Blood emulator in `gbxcule_core`, the `gbxcule_cuda` library, and the shared `gbxcule_cli` executable. Blood runs cartridge and state loading, action generation, benchmarking, and trace serialization for both backends. The CUDA package uses a small C ABI to run the emulator, renderer and reset kernels on a GB10.

The [native PPO trainer and GB10 comparison](NO_PYTORCH.md) cover the pooled parcel policy, CUDA Graphs, gradient checks and live throughput. The Blood executable runs without Python or PyTorch.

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

For reproducible input traces, `--inputs FILE` supplies one action byte (0–7) per environment per step, in step-major order. The file must contain exactly `steps * num_envs` bytes. Use `--frames-per-step 1` for per-frame input. The optional `--cart-region LO:HI` returns `cart_hex` and `joy_input` in each record. The half-open hex range uses physical cartridge RAM offsets, independent of the currently selected bank. For example, `8000:818a` reads the [Haunted Cartridge telemetry](HAUNTED_CARTRIDGE.md#telemetry-in-sram-bank-4). For external scoring, `--wram-region LO:HI` returns `wram_hex` for a half-open CPU address range within `C000:E000`. These three options apply only to `verify-trace`.

## Execution model

- **CPU.** `Ppu.next_dot` caches the next mode or line boundary at 80, 250 or 456 dots. LCDC, STAT and LYC writes invalidate it. Slow bus helpers use `@cold`, which also prevents inlining in Blood 0.0.21. `register_run` processes instructions in one immutable ROM bank, permitting ordinary RAM and stack accesses. It returns before a mode, timer, frame or mapper event. The scalar scheduler executes the instruction at the boundary. The zero-allocation step test runs with both renderers enabled.
- **Idle and arithmetic loops.** Both backends advance HALT and repeated stable HRAM polls up to the next observable event. Both also fold the taken trips of `DEC r8 / JR NZ,-3` in HRAM and leave the final branch to the interpreter. CUDA recognizes stable LY and STAT polls and two descending memory fills. Each stops before a timer edge, LCD mode transition or frame boundary. Fills operate on one ordinary RAM span at a time and preserve partial vectors. Multi-line waits require disabled STAT sources and preserve the window counter and VBlank. Short unconditional register loops made of INC, DEC, ADD and SUB can be evaluated as arithmetic series modulo 256. A final ordinary trip establishes flags. The fast paths check instructions, bank boundaries and hardware state independently in every environment.
- **Batching.** `VecCpuEnv.step` consumes one row in `actions`. `step_batch` consumes a step-major action matrix and schedules one work-stealing pass over the environments. Chunks have at least one environment and target 16 chunks per worker. The linear Blood `VecCudaEnv` handle owns a CUDA stream and a one-environment snapshot. Upload the rows once, enqueue `step_batch`, then call `sync` or `read`. Benchmarks synchronize at the warmup and measurement boundaries. Trace mode intentionally reads every step. Close the handle with `defer gbxcule_cuda.VecCudaEnv.close(move gpu)`.
- **CUDA scheduling.** On the first nonempty upload, a stable radix sort assigns one physical slot per logical environment, grouping up to four action rows by common prefix. All machines still hold the same broadcast image at this point. Each lane runs its own machine and reads its own action. Adjacent lanes access adjacent words of state and are more likely to take the same branches after reset. The assignment stays fixed across uploads. Actions, masked resets, reads and captures use the original logical indices. Environment zero always owns slot zero and its historical line latches.
- **CUDA state.** The 240-byte ABI image stays in device word planes. The interpreter keeps registers, clocks and cached ROM offsets locally, packing timer, LCD and interrupt fields. Mapper, RTC, cartridge RAM selection, serial and trap metadata stay in the planes. Instruction fetch reads up to three bytes together inside one ROM bank or HRAM. The bus handles boundaries and side effects. DMA copies ten aligned 16-byte vectors.
- **Rendering.** The pure Blood renderer processes tile spans. The CUDA renderer uses one warp per scanline, ballots the 40 OAM candidates once and shares at most ten sprite rows via shuffles. Only environment zero needs historical line latches and a full frame.
- **Reset.** `ResetCache.capture` on CPU and `VecCudaEnv.capture` on CUDA snapshot one environment. CUDA `restore` selects an uploaded mask row. One block per destination copies the state, RAM, optional cartridge RAM, serial buffer, observations, reward, pixels and applicable latches in a single kernel. The same kernel adjusts the number of trapped machines, so `sync` reports any traps left after a partial reset. Aligned byte ranges use `uint4` transfers. Capture environment zero when historical latches matter. Secondary snapshots reconstruct them from current LCD registers.

### Memory and build cost

The mutable bus uses 8,192 bytes each for VRAM and WRAM, 160 for OAM, 96 for FEA0–FEFF and 256 for FF00–FFFF. Echo RAM aliases WRAM. The 16,896-byte stride is already a multiple of 128. ROM and boot ROM are shared.

| Allocation | Warp | Blood CUDA |
| --- | ---: | ---: |
| Mutable bus per environment | 65,536 B | 16,896 B |
| Mutable bus at 16,384 environments | 1,024 MiB | 264 MiB |
| Bus plus Red's cartridge RAM per environment | 98,304 B | 49,664 B |

The 3.88× reduction applies to the bus. CUDA also reserves 240 bytes for scalar state, 1,024 for serial, 1,440 for packed pixels, 132 for outputs, 4 for the logical index and one byte per uploaded action row per environment. That totals 19,736 bytes before actions and optional cartridge RAM, plus vector-level alignment, shared data and the snapshot. Two host buffers take another 8 bytes per environment for sorting and reverse lookup. Cartridge RAM is allocated only for nonzero cartridge sizes.

In the Phase 2 clean build on the DGX Spark, the CUDA build script took 1.70 s. With a fresh Blood database and `BLOOD_OBJ_CACHE=0`, `blood load .` took 0.51 s and the optimized build and link took 1.75 s. Total time was 3.96 s. The executable matched the build from an existing database byte for byte. The previously recorded Warp cold compile was 1,227 s. The sweeps reused the cached Warp kernel.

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
| Blood unit tests | 44/44 passed (33 core, 2 CLI and 9 CUDA), including all 512 opcode slots inside a ROM bank and across a bank boundary |
| Independent Python micro-ROMs | 23/23 SHA-256 digests matched |
| CPU with PyBoy and Warp CPU timing | 52/52 traces at 100 steps, plus 6/6 one-frame game traces |
| Blood CUDA against Blood CPU with Warp timing | 27/27 at 10 steps with the whole address space and 27/27 at 5 steps with WRAM |
| Direct Warp CUDA comparison | 27/27 at 5 steps, including packed output and the environment-zero frame |
| CUDA logical environment order | Both games matched the CPU across 67 environments and nine 24-frame steps each, using seed 34959 and full memory hashes |
| Compute Sanitizer memcheck | Zero errors on Tetris boot and Red exit with 65 environments, two frames and packed rendering |

The CPU oracle uses separate PyBoy and Warp timing profiles and disables the Warp CUDA probe. The GPU suite covers all 23 micro-ROMs, Tetris at boot and in gameplay, and both Red states. It uses four environments for the games and JOY_DIVERGE_PERSIST. Graphics and DMA ROMs step one frame at a time. The rest step 24. The joypad ROM uses striped actions and the other GPU checks use seeded random actions.

## Throughput on the DGX Spark

These tables show aggregate emulated frames per second on the 20-core ARM CPU and NVIDIA GB10. The main emulation sweeps used `full_step`, 24 frames, release after 8, `seeded_random` actions with seed 1234, two warmup steps and five timed steps. Warmup and timed batches both start at action row zero. Packed runs also render one snapshot per step. Red exit means the Oak lab exit state.

**Interpret ALU_LOOP separately.** Its four-instruction loop qualifies for arithmetic folding and ignores the joypad. The large effective FPS on this ROM measures that optimization. Phase 3 ran about 2–3% slower on this micro-ROM through 8,192 environments. Tetris and Red exercise much broader instruction mixes. Independently generated actions can still yield identical paths, particularly during boot.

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

### Where the games spend time

A temporary CPU build disabled instruction folding and recorded the ROM bank, PC, opcode, instruction cycles and interrupt state of one environment for the same two warmup and five timed steps. The counts below include warmup. Instruction cycles exclude HALT sleep and interrupt entry.

| Input | Instructions | Most frequent work |
| --- | ---: | --- |
| Tetris state | 1,250,135 | The flag poll at `00:02ED` (`LDH A,($85) / AND A / JR Z`) accounted for 1,081,050 instructions and 85.5% of instruction cycles. The countdown at `FFBC` executed 6,720 decrements. Other hot blocks started at `00:2B46` and `00:2AD8`. |
| Tetris boot | 1,288,615 | Descending fills at `00:0214`, `0260`, `026B`, `027A`, `0286`, `028F` and `279B` accounted for 93.2% of instructions. The LY comparison at `00:0233` executed 26,030 times. |
| Red exit | 607,254 | HALT at `00:20B3` ran 144 times. The countdown at `FF86` executed 6,720 decrements. Bank 1 blocks at `4BD1` and `4B6C` were hot. The loop at `01:4BCB` stored through HL 4,792 times, so skipping it would lose writes. |

The Tetris flag poll already had a fast path. The shorter Tetris STAT poll at `00:1C3F` and the boot LY poll both use a 32-cycle taken branch sequence. CUDA folds a trip only while the sampled value stays stable. The boot fills often run with VBlank pending and IME clear. These instructions cannot enable interrupts or halt, so the pending bit stays set. The fast paths match bytes and machine state at runtime, with no ROM names or fixed PCs in the kernel.

### CUDA

The GB10 measurements use pre-uploaded action rows, one stream and one synchronization per timed batch. Action generation, dispatch ordering and upload are outside the timer. The Warp CUDA and Phase 2 columns are the original measurements recorded at `8c84f83`. Phase 3 uses the median of three runs for the games at 16,384 and 32,768 environments and one run elsewhere. Ratios compare the two Blood CUDA versions within each rendering mode. Warp 1.11 rejects the 2,147,483,648-element RAM array at 32,768 environments.

| Input | Envs | Warp CUDA | Phase 2 | Phase 3 | P3 / P2 | Warp packed | P2 packed | P3 packed | Packed P3 / P2 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| ALU_LOOP | 64 | 4,379 | 10,355,484 | 10,172,064 | 0.98× | 4,350 | 10,192,111 | 9,927,804 | 0.97× |
| ALU_LOOP | 512 | 21,757 | 82,929,753 | 80,188,673 | 0.97× | 21,613 | 75,682,454 | 74,363,751 | 0.98× |
| ALU_LOOP | 2,048 | 80,935 | 331,547,166 | 321,331,770 | 0.97× | 80,871 | 253,112,931 | 246,477,496 | 0.97× |
| ALU_LOOP | 8,192 | 292,030 | 1,137,834,406 | 1,107,125,521 | 0.97× | 291,782 | 570,136,723 | 554,922,379 | 0.97× |
| ALU_LOOP | 16,384 | 310,442 | 1,824,216,180 | 1,816,245,218 | 1.00× | 308,102 | 595,971,987 | 609,659,138 | 1.02× |
| ALU_LOOP | 32,768 | — | 1,854,348,109 | 2,610,410,147 | 1.41× | — | 598,775,788 | 655,008,151 | 1.09× |
| Tetris state | 64 | 2,643 | 13,802 | 24,975 | 1.81× | 2,641 | 13,808 | 24,982 | 1.81× |
| Tetris state | 512 | 15,720 | 106,281 | 245,492 | 2.31× | 15,662 | 106,244 | 245,370 | 2.31× |
| Tetris state | 2,048 | 61,447 | 427,457 | 1,170,139 | 2.74× | 61,148 | 426,827 | 1,165,724 | 2.73× |
| Tetris state | 8,192 | 249,887 | 1,576,875 | 5,127,297 | 3.25× | 246,193 | 1,567,293 | 5,022,000 | 3.20× |
| Tetris state | 16,384 | 255,597 | 2,698,981 | 10,147,762 | 3.76× | 253,989 | 2,668,742 | 9,755,084 | 3.66× |
| Tetris state | 32,768 | — | 2,828,629 | 17,335,045 | 6.13× | — | 2,786,316 | 16,104,256 | 5.78× |
| Tetris boot | 64 | 6,072 | 17,107 | 179,260 | 10.48× | 6,074 | 17,105 | 179,082 | 10.47× |
| Tetris boot | 512 | 28,901 | 136,787 | 1,346,154 | 9.84× | 28,840 | 136,771 | 1,339,165 | 9.79× |
| Tetris boot | 2,048 | 113,670 | 546,496 | 5,334,853 | 9.76× | 113,063 | 546,108 | 5,270,965 | 9.65× |
| Tetris boot | 8,192 | 412,244 | 2,102,140 | 15,902,475 | 7.56× | 409,058 | 2,088,812 | 14,820,293 | 7.10× |
| Tetris boot | 16,384 | 428,707 | 3,570,889 | 17,436,382 | 4.88× | 423,620 | 3,635,849 | 16,152,301 | 4.44× |
| Tetris boot | 32,768 | — | 3,734,402 | 18,820,878 | 5.04× | — | 3,666,600 | 17,525,619 | 4.78× |
| Red exit | 64 | 412 | 3,530 | 5,824 | 1.65× | 410 | 3,531 | 5,825 | 1.65× |
| Red exit | 512 | 2,525 | 26,829 | 57,684 | 2.15× | 2,527 | 26,822 | 57,673 | 2.15× |
| Red exit | 2,048 | 9,902 | 105,994 | 274,999 | 2.59× | 9,884 | 105,924 | 274,559 | 2.59× |
| Red exit | 8,192 | 38,144 | 391,853 | 1,195,877 | 3.05× | 38,124 | 391,237 | 1,188,396 | 3.04× |
| Red exit | 16,384 | 39,208 | 665,399 | 2,359,085 | 3.55× | 39,020 | 663,490 | 2,334,351 | 3.52× |
| Red exit | 32,768 | — | 707,791 | 3,847,788 | 5.44× | — | 707,344 | 3,786,046 | 5.35× |

The following comparisons use the plain 16,384-environment CUDA runs. The CPU column uses the best median at 20 workers. For boot, the CPU comparison covered 256, 512 and 1,024 environments, with three runs each.

| Input | Blood CPU peak FPS | Phase 3 / CPU | Phase 3 / Warp CUDA |
| --- | ---: | ---: | ---: |
| Tetris state | 3,956,017 | 2.57× | 39.70× |
| Tetris boot | 389,011 | 44.82× | 40.67× |
| Red exit | 1,017,869 | 2.32× | 60.17× |

**Effect of grouping.** In a separate 16,384-environment run with the identity mapping, Phase 3 achieved 4.85M FPS on saved Tetris, 1.08M on Red and 17.38M at boot. Sorting helps most when early actions determine control flow. The benefit shrinks as machines diverge. In a separate run with two warmup and **12 timed steps** at 16,384 environments, saved Tetris improved from 2.64M to 6.22M FPS and Red from 0.58M to 1.23M FPS. All runs start from a common image. Sustained rates on unrelated states or inputs uploaded one step at a time may differ.

### Kernel tuning

The 64-thread Phase 2 build used 112 registers per thread. Phase 3 uses 80. For `emulate`, `ptxas -v` reported zero stack bytes, zero spill stores and zero spill loads. The CUDA occupancy API reported 16 resident warps per SM in Phase 2 and 24 in Phase 3 with 64-thread blocks. That raises the theoretical limit from 33% to 50% of the GB10's 48 warps per SM.

The sweep covered 540 samples. Each configuration ran all three game workloads at 8,192, 16,384 and 32,768 environments with and without packed rendering. The table shows the geometric mean of 18 throughput ratios relative to the 80-register, 64-thread default for the same workload. The L1 runs set the preferred shared-memory carveout to zero and used `cudaFuncCachePreferL1`.

| Register cap | Spill stores / loads (bytes) | 64 threads | 128 threads | 256 threads | 64 + L1 | 128 + L1 | 256 + L1 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 64 | 16 / 44 | 0.935× | 0.924× | 0.894× | 0.934× | 0.922× | 0.894× |
| 72 | 12 / 16 | 0.949× | 0.940× | 0.910× | 0.950× | 0.940× | 0.909× |
| 80 | 0 / 0 | 1.000× | 0.990× | 0.964× | 1.001× | 0.988× | 0.960× |
| 96 | 0 / 0 | 0.978× | 0.963× | 0.916× | 0.979× | 0.963× | 0.916× |
| 112 | 0 / 0 | 0.973× | 0.965× | 0.924× | 0.973× | 0.966× | 0.919× |

The default uses 80 registers, 64 threads per block and the device's cache policy. Forcing L1 at this setting changed the mean by only 0.1% and reduced the occupancy estimate to 16 warps per SM. Set `GBXCULE_REGISTERS` when running `blood/build_cuda.sh`, then relink the CLI. Use `--block-size 64`, `128` or `256` on `target/gbxcule bench`.

An experimental multi-instruction tick loop needed 96 registers to avoid spills and ran slower in trials. The shipped path advances clocks directly inside an LCD mode when the timer is stopped and no interrupt is pending. It runs the full scheduler at hardware boundaries. Moving the CB decoder, mapper, RTC, miscellaneous instructions or bus helpers out of line required stack space. Out-of-line DMA showed no consistent gain.

### Masked reset and fixed-state packed output

Reset counts only the selected half of the environments. Warp launched 36 kernels per restore and Blood launched one. Snapshot rates count zero-frame `full_step` outputs with packed rendering, observation and reward. Rates are per second. The Warp and Phase 2 columns use the recorded 16,384-environment runs.

| Operation | Warp 16K | Phase 2 16K | Phase 3 16K | Phase 3 32K |
| --- | ---: | ---: | ---: | ---: |
| Masked restore, ALU_LOOP | 875,139 | 9,672,107 | 9,719,748 | 9,734,791 |
| Masked restore, Red exit | 590,713 | 3,689,206 | 3,704,766 | 3,680,462 |
| Packed snapshot, Tetris state | 1,059,310 | 10,039,234 | 10,016,243 | 10,041,517 |
| Packed snapshot, Red exit | 899,334 | 9,569,499 | 9,563,051 | 9,413,405 |

### Benchmark commands

```sh
uv run python tools/bench_blood.py warp-cpu
BLOOD_THREADS=20 uv run python tools/bench_blood.py cpu
BLOOD_THREADS=20 uv run python tools/bench_blood.py cpu --cases boot --counts 256 512 1024
uv run python tools/bench_blood.py warp-cuda
uv run python tools/bench_blood.py cuda --counts 64 512 2048 8192 16384 32768
uv run python tools/bench_blood.py cuda --cases tetris boot red --counts 16384 32768
uv run python tools/bench_blood.py cuda --cases tetris red --counts 16384 --steps 12
uv run python tools/bench_blood.py cuda --counts 64 512 2048 8192 16384 32768 --reset
uv run python tools/bench_blood.py cuda --counts 64 512 2048 8192 16384 32768 --snapshots
uv run python tools/bench_blood.py warp-cuda --reset --cases alu red --counts 16384
uv run python tools/bench_blood.py warp-cuda --snapshots --cases tetris red --counts 16384
```

The driver emits JSON Lines. Use `--binary` to supply a Phase 1 executable, `--cases` and `--counts` to narrow a sweep, and `--steps` and `--warmup` to increase sample duration. For single-environment Blood CPU measurements use `taskset -c 19` before the driver command. The older CPU-only renderer comparison is available through `uv run python tools/verify_blood.py --bench-renderer`.
