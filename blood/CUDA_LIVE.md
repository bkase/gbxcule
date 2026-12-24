# Live CUDA emulation on GB10

[The benchmark](../tools/bench_blood_live.py) uses the same live machines, action timing and GPU scheduler as [Blood PPO](PPO.md). Each decision holds one action for eight frames and releases it for sixteen. The live cases time the scheduling kernel, stable sort and emulator with CUDA events. The PPO case measures active wall time for a complete first iteration including policy, rendering, rewards, resets, bootstrap, GAE, four epochs of updates and the final metrics copy.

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

## Workloads

- **Fresh** starts every lane from the parcel save. A NumPy generator seeded with 1234 supplies independent uniform actions for 16 decisions. The sort is initialized without stepping the emulator.
- **Diverged** restores a local machine image from `target/blood_diverged.pt` (about 1.6 GiB). Snapshot preparation replays the first 145 decisions of the recorded greedy delivery once. It interleaves replicas at steps 0, 10, 29, 70, 119 and 145, then runs 112 random decisions per lane with independent xorshift32 state seeded by 1234 plus the lane index. The benchmark uses the same random actions as fresh. The smaller vector takes the first half of the snapshot. The first timed decision has no scheduling history. All subsequent decisions use feedback.
- **Full PPO** starts from the parcel save and samples the pooled policy. At 32,768 lanes, all machines remained in the lab for the first 16 decisions. The diverged case measures the cost of the broader mix separately. It is a controlled sample of live gameplay and does not estimate the frequency of each map under a particular training policy.

The 32,768-lane snapshot contained 7,730 lab, 3,595 Pallet, 12,405 Route 1, 4,307 Viridian, 4,728 Mart and three other lanes. There were 7,281 in battle and 8,219 with a nonzero text ID or input lock. No lane was halted at the sampled boundary. In a separate CPU screening decision, 27,763 lanes executed HALT and all took VBlank. The snapshot used for these measurements was prepared on the CPU with the pre-change interpreter. GPU preparation reproduced every state plane, RAM, cartridge RAM and serial byte for a 256-lane sample.

## Matched 16-decision results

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

## Changes kept

1. **Regroup at VBlank.** After retiring the VBlank interrupt and any simultaneous frame transition, live lanes resume the interpreter at a common vector. The active mask permits partial warps, traps, and lanes with interrupts disabled. No lane consumes another lane's state.
2. **Skip complete WRAM polling trips.** The decoder recognizes a backward taken `JR NZ` over `LD HL,d16`, `XOR A` and one to sixteen `OR (HL)` or `INC HL` instructions in a single immutable ROM bank. It recomputes the OR from ordinary WRAM, so jumping directly to the branch works. It requires a nonzero result and no pending interrupt, timer reload, delayed IME or enabled STAT source. Complete trips end strictly before the timer edge, VBlank and frame boundary. Other paths still decode normally.
3. **Group similar work.** Reuse the sort buffer to store the previous decision's saturated HALT count and retired instruction count in units of 1,024, indexed by logical lane. The next key orders by map, HALTs, instruction bin, low PC byte and action. Fresh or reset machines fall back to the original map, SP, PC and action key. The change affects execution order only. The machine layout, logical lane order, observations and ABI v7 stay unchanged.

## Prototype measurements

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

## Verification

On SM 12.1, ptxas used 80 registers per thread for both emulator kernels, with zero stack bytes, spill stores and spill loads. Moving cold functions out of line increased the live kernel's stack frame to 104 bytes. Capping the register count at 64 reduced throughput.

The 10-step CPU comparison over 0x0000–0xFFFF and five-step Warp CUDA comparison each matched 27/27 traces. The live kernel also matched the original on 32,768 diverged machines for 16 successive decisions. After every decision, the comparison checked all 60 machine state words, RAM, cartridge RAM, serial bytes, trap counts and packed pixels. Both builds recorded zero traps. An additional CPU comparison of the two interpreter versions matched all 20,000 generated WRAM loop cases, including variable lengths, bank crossings, timer and IRQ settings and counter wrap. The Blood tests cover entering the WRAM loop at its branch, a zero result, and timer, VBlank and frame boundaries. The PPO tests cover sorted partial warps, mixed traps and HALTs, segmented versus eager training and synchronization debugging.
