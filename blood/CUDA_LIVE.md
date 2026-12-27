# Live CUDA emulation on GB10

See [static SM83 compilation](SM83.md) for the optional ROM-verified live kernel and its differential benchmark.

[The benchmark](../tools/bench_blood_live.py) uses the same live machines, action timing and GPU scheduler as [Blood PPO](PPO.md). Each decision holds one action for eight frames and releases it for sixteen. The live cases time the scheduling kernel, stable sort and emulator with CUDA events. The PPO case measures active wall time for a complete first iteration including policy, rendering, rewards, resets, bootstrap, GAE, four epochs of updates and the final metrics copy.

The live interpreter reached **137,290 decisions/s** in full PPO (3.295 million emulated frames/s) and **90,838 decisions/s** on the diverged 32K replay. The [PTX experiments](#ptx-experiments) compare the current CUDA C++ implementation with the [previous interpreter](#stacked-interpreter-results) and two assembly versions.

## Run

Use the Red ROM and parcel start state identified in [the verified run](PPO.md#verified-run-on-gb10). Build outside the GPU lock. Prepare the local snapshot once, then reuse it across builds.

```sh
export PATH="$HOME/.blood/bin:$HOME/.local/bin:/usr/local/cuda/bin:$PATH"
blood/build_rl.sh
bench_blood_live() {
    flock /tmp/t3-gb10-gpu.lock uv run --no-sync python tools/bench_blood_live.py "$@"
}
bench_blood_live prepare
bench_blood_live diverged --steps 4
for n in 16384 32768; do
    bench_blood_live fresh --num-envs "$n"
    bench_blood_live diverged --num-envs "$n"
done
bench_blood_live ppo
```

The four-step check takes about two GPU seconds at 32,768 environments. The full cases require several turns on a shared GPU. Each process synchronizes and releases its inherited lock between groups of four decisions, then resumes the same machines. Use `--segment-steps` from 1 to 4 to shorten each turn. Reported rates exclude setup and lock waits. The PPO command invokes [the trainer](../tools/rl_train_blood_parcel.py) with `--num-envs 32768 --steps-per-rollout 16 --iterations 1 --profile --profile-segment-steps 4`. Only the rollout graph is split. Regular training still captures one rollout graph and runs without synchronization between decisions.

To compare every diverged decision, build a second shared library from the reference version outside the lock. The following needs only the emulator translation unit. The previous interpreter has identical source in `42477e1` and `d86999d`.

```sh
git show 42477e1:blood/gbxcule_cuda/csrc/gbxcule_cuda.cu > target/blood_reference.cu
nvcc -std=c++17 -O3 -arch=sm_121 --maxrregcount=80 -DGBXCULE_RL \
    -Xcompiler -fPIC --shared --cudart shared -Iblood/gbxcule_cuda/csrc \
    target/blood_reference.cu -o target/blood_reference.so
bench_blood_live compare --reference target/blood_reference.so
```

The reference advances in logical order. The candidate runs with the production sort and feedback. The comparison checks all 60 state words per lane, RAM, cartridge RAM, serial output, trap counts and packed pixels after each decision. It releases the lock at least every two paired decisions. Snapshot uploads stage 1,024 lanes at a time in CPU memory. This avoids a slow direct copy from a large file mapping on GB10.

## Workloads

- **Fresh** starts every lane from the parcel save. A NumPy generator seeded with 1234 supplies independent uniform actions for 16 decisions. The sort is initialized without stepping the emulator.
- **Diverged** restores a local machine image from `target/blood_diverged.pt` (about 1.6 GiB). Snapshot preparation replays the first 145 decisions of the recorded greedy delivery once. It interleaves replicas at steps 0, 10, 29, 70, 119 and 145, then runs 112 random decisions per lane with independent xorshift32 state seeded by 1234 plus the lane index. The benchmark uses the same random actions as fresh. The smaller vector takes the first half of the snapshot. The first timed decision has no scheduling history. All subsequent decisions use feedback.
- **Full PPO** starts from the parcel save and samples the pooled policy. At 32,768 lanes, all machines remained in the lab for the first 16 decisions. The diverged case measures the cost of the broader mix separately. It is a controlled sample of live gameplay and does not estimate the frequency of each map under a particular training policy.

The 32,768-lane snapshot contained 7,730 lab, 3,595 Pallet, 12,405 Route 1, 4,307 Viridian, 4,728 Mart and three other lanes. There were 7,281 in battle and 8,219 with a nonzero text ID or input lock. No lane was halted at the sampled boundary. In a separate CPU screening decision, 27,763 lanes executed HALT and all took VBlank. The snapshot used for these measurements was prepared on the CPU with the pre-change interpreter. GPU preparation reproduced every state plane, RAM, cartridge RAM and serial byte for a 256-lane sample.

## PTX experiments

Three changes first tested in hand-edited PTX raised full PPO throughput by 2.31%. Expressing them in CUDA C++ with `__byte_perm` and `__funnelshift_rc` yielded a **2.16%** gain and cut iteration time from 3,901.5 to 3,818.8 ms. Targeted inline PTX had the highest PPO median, 0.21% ahead of the CUDA C++ version. Both assembly medians fell within the CUDA C++ range (136,999–137,783 SPS). We kept the intrinsics and the existing launch path, scheduling and ABI.

The first table reports median SPS from three 16-decision runs per build and workload. The baseline uses `42477e1`, identical to `d86999d` for the measured code. We varied run order, used the same seed and snapshot, and synchronized between short segments on the shared GB10. The PPO rollout used two decisions per graph and four update epochs. We reran one pilot after fixing a timer that had counted GPU execution as lock wait. All valid timings count toward the medians.

| Build | Fresh 16K | Fresh 32K | Diverged 16K | Diverged 32K | PPO 32K × 16 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Baseline `d86999d` | 89,953 | 144,717 | 58,553 | 88,583 | 134,381 |
| Hand-edited PTX | 92,305 | 148,326 | 60,223 | 90,825 | 137,490 |
| Targeted inline PTX | 92,377 | 148,175 | 60,232 | 91,005 | 137,580 |
| CUDA C++ with intrinsics | 91,997 | 147,850 | 60,083 | 90,838 | 137,290 |
| CUDA C++ gain | +2.27% | +2.16% | +2.61% | +2.55% | +2.16% |

### Instruction changes

- ROM fetch now adds `pc & 0x3ffc` to the bank offset in 32 bits before adding the ROM pointer. Three `IADD.64` became one `IADD3` and one `IADD.64`. The second word load stays predicated. The funnel shift changed from `SHF.R.W.U32` to `SHF.R.U32`, with counts limited to 0, 8, 16 or 24. Bank ends still use the bytewise fallback.
- For LD and ALU register sources, two `PRMT` instructions and a selector XOR replace nine PTX operations and remove a SASS branch. The first permutation packs L, H, A and a zero byte. The second selects a zero-extended byte from both words. Code 6 still reads memory.
- The hand edit replaced branches for AND, XOR and OR with `selp`. The CUDA C++ version uses the identity `((a & v) | (a ^ v)) == (a | v)`. It zeroes one term for AND or XOR and keeps both for OR.

Static counts for `emulate<true>` come from `cuobjdump --dump-sass` on `sm_121` with CUDA 13.0.88. All four builds used 80 registers, a zero-byte stack frame and zero spill stores and loads.

| Build | Total | ISETP | BRA | BRX | LOP3 | SHF | PRMT |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Baseline `d86999d` | 3,912 | 526 | 398 | 1 | 608 | 237 | 11 |
| Hand-edited PTX | 3,904 | 525 | 395 | 1 | 605 | 236 | 13 |
| Targeted inline PTX | 3,896 | 524 | 393 | 1 | 605 | 236 | 13 |
| CUDA C++ with intrinsics | 3,896 | 522 | 393 | 1 | 605 | 236 | 13 |

### PTX and cache controls

We emitted PTX 9.0 with the [RL build](build_rl.sh) flags and `-ptx`, extracted the live entry and ran `ptxas -O3 -arch=sm_121 --maxrregcount=80`. A temporary Driver API bridge used `cuModuleLoadData` and `cuLaunchKernel` with the original stream, grid and arguments. The unedited PTX produced the same 62,592 instruction bytes as nvcc. Toggling `--fmad` and `--allow-expensive-optimizations` also left those bytes unchanged.

Controls used the same 16 decisions. A dagger (†) marks the median of three runs. Other cells are single runs, so small differences can reflect clock variation.

| Build | Fresh 16K | Fresh 32K | Diverged 16K | Diverged 32K | PPO 32K × 16 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Unedited PTX through Driver API | 89,449 | 144,268 | 58,495 | 88,474 | 134,270 |
| Eight-way `brx.idx` | 89,497 | 144,069 | 58,214 | 87,738 | 134,448† |
| Inline PTX for ALU, bitfields and fetch | 88,947 | 143,518 | 57,920 | 87,805 | 133,625† |
| ROM evict last + 256 B, streams evict first, RAM `.ca` | 69,834 | 104,580 | 51,848 | 74,126 | 97,980 |
| ROM evict last, streams evict first, RAM `.ca` | 69,792 | 105,352 | 49,771 | 74,209 | 97,854 |
| ROM evict last, streams evict first, RAM `.cg` | 66,425 | 101,860 | 48,842 | 72,175 | 95,085 |
| ROM evict last, streams evict first, default RAM | 88,505 | 142,157 | 57,981 | 88,256 | 133,452 |
| ROM evict last only | 90,083† | 145,022 | 58,598 | 88,816† | 134,565† |
| `-dlcm=ca` | 66,233 | 105,533 | 50,702 | 76,440 | 88,582 |
| `-dscm=wb` | 89,683 | 144,209 | 58,491 | 87,862 | 133,671 |
| `-dlcm=ca -dscm=wb` | 66,448 | 105,545 | 50,738 | 76,467 | 99,710 |
| `-dlcm=cg` | 62,215 | 100,067 | 46,672 | 71,824 | 94,670 |
| `-dscm=cs` | 88,826 | 139,646 | 58,029 | 87,465 | 130,587 |
| `-dscm=wt` | 89,762 | 144,542 | 57,439† | 88,600 | 134,652† |
| 1 MiB persisting ROM window | 89,598 | 144,468 | 58,459 | 88,601† | 134,732† |

- For opcodes below `0x40`, dispatching on the low three bits with `brx.idx` reduced `BRA` from 398 to 392. It introduced an indexed constant load and a second `BRX`. PPO was within 0.1% of baseline.
- Broad inline PTX used `add.cc` and `addc` for carry, `lop3` for half carry, `bfe` and `bfi` for packed fields, `prmt` for register reads and `shf.r.clamp` for fetch. The original half-carry XOR already compiled to one `LOP3.LUT`. The rewrite raised `PRMT` from 11 to 68 and the instruction count to 3,928.
- ROM `.L1::evict_last.L2::256B` produced ten `LDG.E.EL.LTC256B` loads. Streaming hints used `.L1::evict_first` on actions, serial writes and packed pixels. Removing the prefetch alone barely changed PPO. Changing eight RAM loads to `.ca` or `.cg` produced `LDG.E.U8.STRONG.SM` or `.STRONG.GPU`. With the same ROM and streaming hints, reverting just the RAM cache operators restored PPO to 133,452 SPS.
- The global `-dlcm` flags affected all 155 non-ROM loads. Store flags `wb`, `wt` and `cs` selected `.STRONG.SM`, `.STRONG.SYS` and `.EF` on all 190 stores. The driver accepted a 1 MiB persisting ROM window with hit ratio 1 and rounded the L2 reservation to 1.5 MiB. Its PPO median was 0.26% above baseline, smaller than the 0.83% spread across baseline runs.

### PTX validation

The standalone, targeted inline and CUDA C++ live kernels each matched the previous interpreter on all 524,288 diverged lane-decisions and passed all 27 [PPO tests](../tests/test_blood_ppo.py). The ABI v7 CPU and CUDA traces matched on all 27 cases over ten steps and the full 64 KiB address space. The CLI exercises the generic emulator. The standalone PTX replaced only the live entry, so its CLI control used the unchanged reference build.

## Stacked interpreter results

The table reports decisions per second (SPS) over 16 decisions on the shared GB10. The 16K and 32K vectors have 16,384 and 32,768 machines. Full PPO uses 32,768 machines and four epochs. The first two rows repeat the published results below. The remaining rows each use one run per case on the Kanto checkout with Swarm 3 applied, the same diverged snapshot and identical action generation. A and B each start from Swarm 3. Timings exclude setup and lock waits. Small differences can reflect device clocks.

| Build | Fresh 16K | Fresh 32K | Diverged 16K | Diverged 32K | Full PPO |
| --- | ---: | ---: | ---: | ---: | ---: |
| Original `b417323` | 64,208 | 103,184 | 43,537 | 63,827 | 97,928 |
| Swarm 3 `326bef8` | 75,718 | 115,105 | 48,925 | 71,782 | 110,384 |
| Swarm 3, local rerun | 76,101 | 118,483 | 48,719 | 71,980 | 110,461 |
| A (guarded backward JR) | 78,847 | 126,494 | 48,991 | 71,942 | 118,390 |
| B (packed decode, fetch and load path) | 73,024 | 117,591 | 49,055 | 76,314 | 109,751 |
| A + B | 80,005 | 130,935 | 52,282 | 79,084 | 121,914 |
| A + B at 64 registers | 77,448 | 126,719 | 50,812 | 76,887 | 119,545 |
| A + B + direct LDH and stack (C) | 80,220 | 130,341 | 52,566 | 79,733 | 121,746 |
| A + B + direct accesses and probe removal (C) | 84,865 | 137,965 | 56,645 | 84,170 | 128,894 |
| A + B with checks moved to individual instructions | 85,186 | 137,437 | 54,526 | 82,498 | 127,359 |
| **Final** (previous row + live probe removal from C) | 89,893 | 144,640 | 58,598 | 88,724 | 134,008 |
| Final + MBC3 mask (D) | 89,037 | 143,819 | 58,706 | 88,809 | 133,808 |
| Final + AND A and JR fusion (D) | 86,576 | 139,636 | 56,976 | 86,240 | 129,774 |
| Final with byte fetches instead of aligned loads | 90,083 | 145,359 | 58,536 | 89,027 | 134,808 |

| Case | Final SPS | Final FPS | vs. `b417323` | vs. `326bef8` | vs. local rerun |
| --- | ---: | ---: | ---: | ---: | ---: |
| Fresh 16K | 89,893 | 2,157,430 | +40.00% | +18.72% | +18.12% |
| Fresh 32K | 144,640 | 3,471,363 | +40.18% | +25.66% | +22.08% |
| Diverged 16K | 58,598 | 1,406,356 | +34.59% | +19.77% | +20.28% |
| Diverged 32K | 88,724 | 2,129,369 | +39.01% | +23.60% | +23.26% |
| Full PPO 32K × 16 | 134,008 | 3,216,191 | +36.84% | +21.40% | +21.32% |

The PPO iteration took 3,912.364 ms, down from 4,746.355 ms in the local rerun. Scheduling and emulation fell from 4,436.512 ms to 3,597.459 ms.

### What changed

- **A. Guarded loops.** A matching tag on a taken backward JR starts a check. The next trip runs normally. Skipping requires exact equality of PC, SP, all eight register bytes, ROM mapping, MBC3 low bank, RAM offset, IF, the eight WRAM bytes below SP and any extra changed byte. The interpreter can track one such byte in ordinary WRAM or HRAM. An untracked write, device read, mutable instruction fetch, interrupt, interrupt-control instruction, another fold or a frame transition cancels the check. No tags or snapshots enter the ABI. Each lane temporarily borrows its own hot state planes and leaves the scheduling counter intact.
- **Timing.** A check requires IME, a running LCD, disabled STAT sources and timer, no pending enabled IRQ, no reload or delayed IME, and no scanline capture. The loop must retire at most 192 instructions per trip and have more than 512 cycles available after the current 12-cycle branch. For a proven period of `dt` cycles, take `(min(frame_remaining, until_vblank) - 13) / dt` complete trips and account for every guest instruction. The usual clock update advances DIV and the PPU. The instruction crossing the event always runs normally. Only taken backward branches check for repetition. The instructions that can invalidate the check clear it directly.
- **B. Decode and loads.** BC and DE share a word. HL is a separate word. Register and ALU selections use shifts, masks and selects. The live ROM path fetches one aligned word, plus a second only when the three bytes span words, then uses a funnel shift. Bank ends keep the bytewise fallback. A single live data-read path covers indirect loads, register-memory operands, CB operations and stack reads. It excludes HALT and untaken returns. The generic CLI keeps demand-driven reads, boot mapping, MBC1 and RTC semantics.
- **C. Plain memory and probes.** Direct LDH and WRAM stack pairs did not give a consistent gain. The final build keeps ordinary bus handling for these accesses. It omits the HRAM/LCD poll and descending fill probes only in live emulation, where the CPU profile found no hits. The general WRAM poll stays enabled. The CLI keeps both probes. In two alternating CLI runs on 16,384 lanes with two warmups, 12 timed decisions and packed rendering, saved Tetris improved from 6.02–6.03M to 7.23–7.24M FPS. Tetris boot measured 16.19–16.29M before and 16.35–16.44M after.
- **D. Mapper and flag tests.** The power-of-two MBC3 bank mask and the AND A plus JR Z/NZ fusion were separate trials on the final stack. Neither showed a consistent advantage across workloads.

### ROM fetch width

The standalone byte-fetch control was within 0.6% of the final build on all five workloads. To reduce clock variation, two more 32K runs alternated the two kernels on identical actions under the same lock. The second run reversed the order. Each run timed 16 decisions per build, yielding the lock after every four pairs. Both runs ended with identical machine state. Aligned loads won all four paired comparisons by about 0.1–0.3%, a small part of the total gain.

| Workload | Aligned SPS, first run | Byte SPS, first run | Aligned SPS, reversed | Byte SPS, reversed |
| --- | ---: | ---: | ---: | ---: |
| Fresh 32K | 144,974 | 144,826 | 145,106 | 144,678 |
| Diverged 32K | 88,869 | 88,679 | 88,793 | 88,523 |

### Direct HRAM and WRAM accesses

This six-decision comparison isolates the two direct accesses in C after moving the loop checks. Entries are SPS on 32,768 machines. The direct LDH change alone was within 1.2% of the control. Adding both direct accesses to the final build lost 2.9% on diverged lanes.

| Build | Fresh | Diverged |
| --- | ---: | ---: |
| A + B with checks moved to individual instructions | 206,645 | 82,963 |
| Add direct LDH only | 207,566 | 83,908 |
| Add direct WRAM stack only | 205,620 | 80,890 |
| Add both direct accesses | 206,250 | 81,963 |
| Remove live probes only (final) | 211,502 | 89,350 |
| Remove live probes and add both direct accesses | 209,684 | 86,716 |

### Register and lane sweep

The entries are fresh / diverged SPS for the first four 32K decisions with A + B, before moving the checks and removing probes. This short window emphasizes initially synchronized lanes. Compare within this table. The 48-register prototypes were timed for the sweep and disqualified for spills.

| Registers | 16 lanes | 22 lanes | 32 lanes | Stack / spill stores / spill loads (B) |
| ---: | ---: | ---: | ---: | ---: |
| 80 | 164,390 / 83,105 | 198,812 / 85,325 | 226,721 / 80,667 | 0 / 0 / 0 |
| 64 | 175,507 / 86,800 | 214,213 / 85,612 | 222,379 / 79,311 | 0 / 0 / 0 |
| 48 | 164,740 / 85,132 | 155,460 / 83,238 | 185,296 / 76,863 | 40 / 88 / 156 |

The 64-register cap with 16 lanes gave the highest short diverged result, but fell behind the default on fresh throughput. At the normal lane width it lost all five full comparisons. The shipped launch keeps the 80-register cap and Swarm 3's adaptive lane count, 16 at 16K and 32 at 32K.

### Code size and correctness

On `sm_121`, the live kernel shrank from 5,520 to 3,912 static SASS instructions (−29.1%). The table counts instructions from `cuobjdump --dump-sass`. Both final emulator kernels use 80 registers, a zero-byte stack frame and zero spill stores and loads. The 240-byte wire state and the host API stay at ABI v7.

| Live kernel | Instructions | MOV | BRA | BRX | LDG |
| --- | ---: | ---: | ---: | ---: | ---: |
| Swarm 3 | 5,520 | 853 | 746 | 3 | 238 |
| A | 5,888 | 905 | 767 | 3 | 261 |
| B | 4,176 | 429 | 430 | 1 | 157 |
| A + B | 4,472 | 456 | 457 | 1 | 180 |
| A + B with checks moved to individual instructions | 4,424 | 436 | 457 | 1 | 180 |
| **Final** | **3,912** | **396** | **398** | **1** | **165** |

The live comparisons against both `b417323` and `326bef8` matched all 524,288 lane-decisions per build with zero traps. Separate GPU comparisons covered 16,384 single-instruction cases with varying fetch alignments, bank ends, address wrap, register flags and trap opcodes. A CPU build of the live interpreter matched 480 synthetic loop cases and 256,512 randomized decisions against the pre-stack version. The new PPO tests compare against scanline recording, which disables guarded skipping, including colliding tags, changed RAM, clock reads, DMA, interrupts, stack limits, counter wrap and mixed save states.

Blood check and lint passed. All 35 core and CLI tests, 10 CUDA tests and 26 PPO tests passed, including CUDA synchronization debugging. The 10-step full-memory comparison and the five-step Warp CUDA comparison each matched 27/27 traces.

## Swarm 3 matched 16-decision results

These runs on the shared GB10 compare against `b417323` with the same actions, images and profiling boundaries. FPS is SPS × 24 before rounding. The last column isolates scheduling feedback by comparing against the build with only VBlank regrouping and WRAM polling. These rates can vary with device clocks and lane histories.

| Case | Envs | Before SPS | Before FPS | After SPS | After FPS | Total gain | Feedback gain |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Fresh | 16,384 | 64,208 | 1,540,985 | 75,718 | 1,817,227 | +17.93% | +10.24% |
| Fresh | 32,768 | 103,184 | 2,476,425 | 115,105 | 2,762,514 | +11.55% | +3.81% |
| Diverged | 16,384 | 43,537 | 1,044,886 | 48,925 | 1,174,200 | +12.38% | +5.41% |
| Diverged | 32,768 | 63,827 | 1,531,840 | 71,782 | 1,722,769 | +12.46% | +6.72% |
| Full PPO | 32,768 | 97,928 | 2,350,283 | 110,384 | 2,649,205 | +12.72% | +5.94% |

The first optimized fresh 32,768 run included an 879.687 ms step. After two repeats, the table reports the median of 102,420, 115,105 and 118,223 SPS. All other entries use one run each.

Full PPO time fell from 5,353.785 to 4,749.694 ms, including 5,031.095 to 4,441.023 ms for scheduling and emulation. The older [live table](PPO.md#live-emulation) used different action histories and measurement windows.

## Swarm 3 changes kept

1. **Regroup at VBlank.** After retiring the VBlank interrupt and any simultaneous frame transition, live lanes resume the interpreter at a common vector. The active mask permits partial warps, traps, and lanes with interrupts disabled. No lane consumes another lane's state.
2. **Skip complete WRAM polling trips.** The decoder recognizes a backward taken `JR NZ` over `LD HL,d16`, `XOR A` and one to sixteen `OR (HL)` or `INC HL` instructions in a single immutable ROM bank. It recomputes the OR from ordinary WRAM, so jumping directly to the branch works. It requires a nonzero result and no pending interrupt, timer reload, delayed IME or enabled STAT source. Complete trips end strictly before the timer edge, VBlank and frame boundary. Other paths still decode normally.
3. **Group similar work.** Reuse the sort buffer to store the previous decision's saturated HALT count and retired instruction count in units of 1,024, indexed by logical lane. The next key orders by map, HALTs, instruction bin, low PC byte and action. Fresh or reset machines fall back to the original map, SP, PC and action key. The change affects execution order only. The machine layout, logical lane order, observations and ABI v7 stay unchanged.

## Swarm 3 prototype measurements

A CPU profile of 24 lanes over the 112 random decisions counted 265,800,083 decoded opcodes. Bank 0 supplied 47.84%. The hottest PCs included 0x019A and 0x019C, each decoded 1,737,191 times. Their frequency motivated the bank cache and polling experiments.

The tables show throughput changes, computed as reference time divided by prototype time minus one. These short screens used one to three diverged decisions on 32,768 machines, the same states and actions within each comparison, and a stable CUB sort. The action source was a separate MT19937 stream seeded with 1234. Each set lists variants and results in matching order. Small changes are within timing noise. Only the combined production changes received the full parity and 16-decision comparisons.

### Against the original interpreter

| Prototype | Throughput change |
| --- | ---: |
| VBlank regrouping alone over three decisions | +5.72% |
| General WRAM polling alone | +4.22% |
| VBlank with fixed-length / general WRAM polling | +7.94%, +9.32% |
| 16 KiB shared ROM bank 0 at 64 / 128 threads per block | -34.81%, -0.39% |
| Cold mapper, RTC and miscellaneous helpers out of line | -29.04% |
| Aligned 32-bit reads with funnel shift | +0.84% |
| Deferred clock updates until the next event / persistent grid with warp work queue | -17.54%, -22.08% |
| Strided RAM fill / direct WRAM stack / direct HRAM LDH | -1.43%, +0.63%, +1.80% |
| Active lanes per warp at 24 / 16 / 8 | -9.96%, -21.41%, -32.95% |
| 32 threads per block / removing frame synchronization | -1.75%, -7.61% |
| Group every 8 / 4 / 1 frame(s) instead of 24 | -5.02%, -6.45%, -5.51% |
| Sort by HALT, battle, PC, map and bank / PC, HALT, bank and SP | -2.25%, +0.04% |
| Menu and dialogue / LCD phase / action before SP and PC | -2.14%, -4.95%, -7.35% |
| Stack word at SP + 10 / SP + 12 | -2.79%, -3.90% |
| Synchronize inside interrupt dispatch / on HALT | -20.30%, -45.60% |
| Ballot at VBlank / add WRAM polling / also regroup at RETI / HRAM calls / frame ends | -20.99%, -19.68%, -39.80%, -20.16%, +6.87% |

### Against VBlank regrouping alone

| Prototype | Throughput change |
| --- | ---: |
| Shared HRAM / single or repeated POP-based VRAM copy | -2.35%, -2.47%, -2.24% |
| Direct MBC3 switch / common opcode fast path / predecoded ROM | -2.41%, -2.58%, -2.42% |
| Register-based LY wait / LY wait with WRAM poll and strided fill / WRAM poll with direct stack and LDH | +0.38%, +3.11%, +4.24% |
| Cache a frame / dot deadline | -0.05%, +0.48% |
| Delay instruction / cycle / both 64-bit counter updates | +0.66%, +1.18%, +0.54% |
| Register caps at 64 / 72 / 88 / 96 vs 80 | -3.95%, -0.59%, -0.50%, +0.14% |

### Against VBlank regrouping and WRAM polling

The scheduling rows compare the second diverged decision, when prior work is available. The fresh rows compare the first four decisions. A separate experiment feeding prior work from CPU traces predicted an 11.74% gain from combining HALT counts and instruction bins. Collecting the same information in the live kernel needs no host transfer or extra allocation.

| Prototype | Throughput change |
| --- | ---: |
| Active mask in place of full mask / no barrier / also regroup at frame end / barrier at bottom | -0.02%, -33.96%, -2.40%, -24.81% |
| Compare registers and memory to detect repeating states | -1.78% |
| Two cheaper repeat detectors | +0.23%, +1.00% |
| Prior instruction count / 1,024-instruction bins / 4,096 with SP | +1.51%, +2.23%, +0.40% |
| SP first / 16,384-instruction bins / action before SP | +0.46%, -4.69%, -2.79% |
| Prior HALTs with 1,024-instruction bins / action before PC / coarser bins with SP | +9.57%, +9.43%, +2.34% |
| Fresh four steps, sleep count / HALT opcodes / HALTs counted in the handler | +8.87%, +9.19%, +8.63% |
| Fresh four steps relative to HALT-first, SP replaces PC / instruction count first | -2.62%, +1.96% |

## Swarm 3 verification

On SM 12.1, ptxas used 80 registers per thread for both emulator kernels, with zero stack bytes, spill stores and spill loads. Moving cold functions out of line increased the live kernel's stack frame to 104 bytes. Capping the register count at 64 reduced throughput.

The 10-step CPU comparison over 0x0000–0xFFFF and five-step Warp CUDA comparison each matched 27/27 traces. The live kernel also matched the original on 32,768 diverged machines for 16 successive decisions. After every decision, the comparison checked all 60 machine state words, RAM, cartridge RAM, serial bytes, trap counts and packed pixels. Both builds recorded zero traps. An additional CPU comparison of the two interpreter versions matched all 20,000 generated WRAM loop cases, including variable lengths, bank crossings, timer and IRQ settings and counter wrap. The Blood tests cover entering the WRAM loop at its branch, a zero result, and timer, VBlank and frame boundaries. The PPO tests cover sorted partial warps, mixed traps and HALTs, segmented versus eager training and synchronization debugging.
