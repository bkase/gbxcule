# Does bypassing PyTorch speed up Blood PPO on GB10?

**Yes for isolated policy work. The live emulator limits the training gain.** With zero frames the native engine ran **2.69–3.16×** as fast as the CUDA Graphs control. At 32,768 × 16 this saved about 155 ms out of 243 ms. The complete fresh PyTorch iteration took 3,902 ms. Even making that entire 243 ms free would only raise throughput by about 6.7% if the other costs stayed fixed. The fresh run gained 4.49% in decisions per second. The diverged runs differed by only 0.50% at the median, well within run-to-run variation.

For simulation-heavy training, optimize the emulator first. The native path is more attractive for frequent cold starts, repeated optimization on saved experience, more PPO epochs or fewer frames per action. The comparison includes data layout, pooling reuse, embedding gradients, shuffling, optimizer fusion and graph structure. It cannot attribute the whole difference to Python dispatch.

## Measurements

DGX Spark GB10, sm_121, CUDA 13.0.88, NVIDIA cuBLAS 13.0.0.19 in both processes, Blood 0.0.21 with thin LTO, PyTorch 2.9.1+cu130. PyTorch warned that its advertised support ends at 12.0. Both paths ran on 12.1. The emulator and RL sources are byte-identical to `d86999d`. The base already contained the two changes as `044160d` and `42477e1`. The [per-process measurements](gbxcule_rl_native/gb10.csv) include every timed sample in the comparison. In the CSV, `first_ns` is time to the first completed iteration and timed columns are active duration in nanoseconds.

### Policy, sampling, bootstrap, GAE and four epochs, zero frames

Active wall milliseconds for a complete iteration, including shuffles, clipping, AdamW and the metrics read. The table shows the median of three timed iterations after one warmup per process. The emulator is allocated and reset in both processes, then held still. Both paths use the parcel start image and RAM for every observation, a fixed reward sequence `((i % 13) - 6) / 128` and no terminals. This isolates the training path and favors repeated embedding indices. It does not measure emulation or game progress.

| Environments × steps | PyTorch ms | Native ms | Speedup |
| ---: | ---: | ---: | ---: |
| 1,024 × 16 | 8.640 | 2.945 | 2.93× |
| 1,024 × 32 | 17.444 | 5.515 | 3.16× |
| 4,096 × 16 | 30.627 | 10.353 | 2.96× |
| 4,096 × 32 | 60.006 | 21.639 | 2.77× |
| 16,384 × 16 | 122.116 | 43.055 | 2.84× |
| 16,384 × 32 | 241.475 | 88.590 | 2.73× |
| 32,768 × 16 | 243.292 | 88.696 | 2.74× |
| 32,768 × 32 | 479.966 | 178.125 | 2.69× |

### Live policy training, 16 decisions per lane

SPS counts decisions per second. FPS counts emulated frames per second and equals unrounded SPS × 24. Each process times its first complete iteration. Every run reported **zero traps**. Rates include live scheduling, emulation, packed rendering, reward, exploration, masked restore, policy, GAE, shuffling, all minibatches, optimizer and final metrics. Small differences can reflect GPU clocks and trajectories. Except for the 32K diverged case, each row is one run per engine. Treat changes of a few percent cautiously.

| Start | Lanes | PyTorch SPS | Native SPS | PyTorch FPS | Native FPS | SPS change |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| fresh | 1,024 | 13,083 | 13,287 | 313,985 | 318,882 | +1.56% |
| fresh | 4,096 | 32,555 | 33,029 | 781,320 | 792,684 | +1.45% |
| fresh | 16,384 | 85,228 | 87,887 | 2,045,483 | 2,109,279 | +3.12% |
| fresh | 32,768 | 134,375 | 140,403 | 3,225,003 | 3,369,667 | +4.49% |
| diverged | 1,024 | 11,078 | 11,206 | 265,862 | 268,955 | +1.16% |
| diverged | 4,096 | 26,606 | 26,898 | 638,546 | 645,562 | +1.10% |
| diverged | 16,384 | 55,093 | 56,681 | 1,322,235 | 1,360,356 | +2.88% |
| diverged | 32,768 | 77,635 | 78,025 | 1,863,246 | 1,872,606 | +0.50% |

The initial 32K diverged pair showed an unusually large 40.30% gain. To check it, I repeated both engines twice. The three PyTorch active times were 8.515, 6.216, 6.753 seconds, and native took 6.069, 6.719, 8.141 seconds. The row uses the median duration for each engine. All six runs produced the same total reward to two decimals. The repeat pairs favored PyTorch by elapsed time. The changes in native throughput relative to PyTorch were +40.30%, −7.49% and −17.05%. The timing data alone cannot explain the variation. This case shows no reliable live advantage for either engine.

- **Fresh** broadcasts the parcel save loaded from the same ROM. Each decision holds the sampled action for eight frames and releases it for sixteen.
- **Diverged** uses the first N lanes of the same [32K mixed-map snapshot](CUDA_LIVE.md#workloads). This preserves the machine state after 112 random decisions across six route prefixes. Both hosts initialize fresh episode tables and refresh observations with one untimed render, NOOP reward calculation and masked restore, without advancing emulation. The initial scheduling history is zero. Sampled actions drive every timed frame. This is a controlled workload with mixed histories. A particular policy may visit these maps at different rates.
- The comparison uses the same initial parameters and nonzero xorshift states in both processes, seeded from 1234. Each policy samples its own actions. For example, the two 1,024-lane fresh runs accumulated 38.33 and 38.31 reward. Small BF16 differences at rollout shapes can change sampled actions. Each engine also shuffles independently. The measurements cover throughput. They do not establish learning curve parity.

### Process startup and memory

Cold seconds run from the launch wrapper immediately before exec through the first completed iteration including metrics. Each case starts a new process. File and driver caches can already be warm. The PyTorch path includes `uv run --no-sync` and imports. The native path reads 316,872 bytes of exported parameters. Max RSS comes from `getrusage` in the respective process. Sizes are MiB. All rows use 16 steps. For 32K diverged, startup uses the median and memory uses the maximum over the three processes per engine.

| Workload | Lanes | Torch cold s | Native cold s | Torch RSS | Native RSS | Torch tensors | Native buffers |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| isolated | 1,024 | 1.626 | 0.506 | 1,332.7 | 529.0 | 189.0 | 178.5 |
| isolated | 4,096 | 1.690 | 0.519 | 1,332.6 | 529.3 | 469.1 | 423.2 |
| isolated | 16,384 | 1.876 | 0.604 | 1,332.4 | 529.3 | 1,589.3 | 1,402.2 |
| isolated | 32,768 | 1.935 | 0.714 | 1,332.6 | 529.1 | 3,082.7 | 2,744.1 |
| fresh | 1,024 | 2.825 | 1.733 | 1,337.8 | 529.5 | 189.0 | 178.5 |
| fresh | 4,096 | 3.628 | 2.516 | 1,337.4 | 529.8 | 469.1 | 423.2 |
| fresh | 16,384 | 4.708 | 3.611 | 1,308.9 | 530.5 | 1,589.3 | 1,402.2 |
| fresh | 32,768 | 5.655 | 4.331 | 1,309.2 | 530.5 | 3,082.7 | 2,744.1 |
| diverged | 1,024 | 3.034 | 1.976 | 1,337.2 | 538.8 | 189.0 | 178.5 |
| diverged | 4,096 | 4.228 | 2.999 | 1,336.7 | 539.6 | 469.1 | 423.2 |
| diverged | 16,384 | 7.031 | 5.329 | 1,308.0 | 545.1 | 1,589.3 | 1,402.2 |
| diverged | 32,768 | 9.615 | 7.617 | 1,308.9 | 545.9 | 3,082.7 | 2,744.1 |

**Peak CUDA device allocations in Nsight** were 290.7 MiB for PyTorch and 186.6 MiB for native at 1,024 × 16. At 32,768 × 16 the respective peaks were **3,448.7 and 2,752.2 MiB**. The separate trace includes allocator reservations, library allocations and device statics. The 1K traces used an uninterrupted live iteration. The native 1K trace forced time-limit resets every third decision. The earlier 32K memory traces used four-decision segments with the default horizon. Each 32K trace recorded three explicit synchronization events at segment boundaries.

Graph segmentation affects allocator reservations. In the final fresh 32K run, PyTorch reported 4,248 MiB reserved with one decision per graph, compared with 3,432 MiB reserved in the earlier profile. The CSV includes these peak reservations for the timed runs. The table's last two columns track PyTorch peak allocated tensor bytes and the native sum of persistent cudaMalloc requests, including the GEMM/sort workspace. They exclude driver/context overhead. On GB10, CUDA memory and RSS share physical memory and must not be added together.

### Numerical checks

Both fixtures start from the same 79,218 FP32 parameters. The control writes the packed observations, 48 RAM features, actions, old log probabilities, rewards, dones, rollout values and bootstrap values. The native executable recomputes normalized advantages and returns, then runs the captured update with the identity permutation. The checker compares all 16,384 × 9 outputs and every parameter before clipping, after clipping and after the first AdamW step. Entries are maximum absolute errors.

| Quantity | Live 1,024 × 16 | Mixed-stage stress batch |
| --- | ---: | ---: |
| Normalized advantages | 0 | 0 |
| GAE returns | 0 | 0 |
| Logits | 0 | 0 |
| Value predictions | 0 | 0 |
| Policy loss | 6.40284e-10 | 5.58794e-08 |
| Value loss including coefficient | 5.82077e-11 | 4.76837e-07 |
| Entropy | 2.38419e-07 | 1.90735e-06 |
| Raw gradients | 2.91038e-10 | 1.30385e-08 |
| Clipped gradients | 2.91038e-10 | 1.62981e-09 |
| Updated weights | 7.45058e-09 | 1.19209e-07 |

The live batch comes from the actual graphed PyTorch rollout. The synthetic stress batch uses both stage heads, randomized pixels and RAM, terminal masks, GAE and perturbed old log probabilities. Its pre-clip gradient norm was 4.20115, with 66.22% of ratios outside [0.8, 1.2]. The live gradient norm was 0.09103. Loss reductions and embedding scatter use atomics, so last digits can vary. The gamma and lambda product uses double precision before casting to the CUDA kernel argument, matching the Python reference. The checker rejects nonfinite values and errors above 1e-6 for GAE, 1e-5 for outputs or gradients, 2e-5 for losses and 2e-6 for weights.

**Library sensitivity matters.** A control experiment using the system's cuBLAS 13.1.1 for native and 13.0.0 for PyTorch passed forward parity but failed backward parity. The largest raw-gradient error was 0.001953125 and the largest updated-weight error was 0.00028875. cuBLAS logs showed different split-K counts and reduction precision for weight gradients. A separate 32,768 × 16 isolated pilot also favored 13.0. It took 87.908 ms versus 92.293 ms for 13.1.1, with one warmup and three timed iterations each. That pilot used a float product for the GAE decay in both native builds. All reported comparisons against PyTorch use the corrected double product. The comparison copies NVIDIA's two cuBLAS libraries from the pinned environment. It does not load libtorch, ATen, Python or a Python extension into the Blood process.

## Implementation

- The [Blood entry point](gbxcule_rl_native/src/main.blood) loads the MBC3 ROM and PyBoy save via `gbxcule_core` in Warp timing, encodes the same state wire as the emulator CLI and owns the trainer through a linear handle and [C ABI](gbxcule_cuda/csrc/gbxcule_ppo_native.h). It supports independent native initialization, warmup and timed iterations, and emits JSON Lines.
- The [runtime](gbxcule_cuda/csrc/gbxcule_ppo_native.cu) compiles the original live emulator and RL kernels in the same CUDA translation unit. It uses one nonblocking stream, persistent allocations and CUDA Graphs. Stable signed CUB radix sort groups live work keys. A second radix sort uses a different bijective integer mixing key each epoch to permute all samples without replacement. Each update advances a device cursor. The PyTorch control uses the existing `torch.randperm` and minibatch graphs.
- [Tensor Core GEMMs](gbxcule_cuda/csrc/gbxcule_ppo_gemm.cuh) use cuBLASLt's heuristic plans with fused bias and ReLU. Visual 360→96 and RAM 96→96 write into adjacent slices of a 192-wide tensor. The RAM input packs 48 features plus map/x/y/stage embeddings of widths 16/8/8/16. Fusion maps 192→128 and the final projection 128→18. A single kernel selects one nine-wide head and widens it to FP32. The common sampling, GAE and analytical clipped PPO derivative kernels are unchanged.
- [Custom kernels](gbxcule_cuda/csrc/gbxcule_ppo_kernels.cuh) cache pooled BF16 inputs once per observation and reuse the packed frame buffer. Minibatches gather the cached inputs and feature data. cuBLAS computes BF16 weight and activation gradients with FP32 accumulation. Bias reductions round back to BF16, embedding gradients accumulate in FP32, and a global norm reduction feeds the fused FP32 AdamW update and BF16 weight refresh.
- Settings follow [BloodPPO](../src/gbxcule/rl/blood_ppo.py) and the default parcel environment. Minibatch 16,384, four epochs, learning rate 0.00025, γ 0.999, λ 0.98, clip 0.2, value coefficient 0.5, entropy coefficient 0.01, max gradient norm 0.5, AdamW β=(0.9, 0.999), ε=1e-8 and zero weight decay. Reward scale 1, horizon 2,048, snow table 8,192. This prototype covers the pooled feed-forward policy. It has no CNN, GRU, Dyna, Kanto curriculum or training resume support.

### Synchronization and GPU sharing

The benchmark wraps every GPU command in `flock /tmp/t3-gb10-gpu.lock`. Live rollouts use four-decision graph segments at 1K and 4K, and single-decision segments at 16K and 32K. Between segments both hosts drain the stream, release the inherited lock, sleep briefly and reacquire it. Those waits outside GPU execution are excluded from active and cold times. All four epochs still run once on the complete rollout. Isolated cases use short groups of replays. The lock is released between cases.

During profiling, one native 32K CUDA Graph took 5.08 s under the lock, exceeding the requested four-second ceiling. That profile supplies no throughput numbers. I stopped the pending sweeps, shortened the large live segments from four decisions to one and added an opt-in three-second process alarm, enabled in the benchmark script. Both engines disarm the timer while waiting for the lock and rearm it on reacquisition. The tables use the reruns under that guard.

A separate Nsight Systems 2025.3.2 run at 1,024 × 16 measured the uninterrupted enqueue range, from before rollout to after the final metrics kernels. Native made ten graph launches (one rollout, four shuffles, four updates and one finish), with **zero synchronization events, host transfers or allocations in that range**. PyTorch also had zero synchronization events, with five graph launches and 58 other kernel launches. The metrics download and wait occur after enqueue. The native trace recorded 5,120 resets and zero traps. A two-iteration unprofiled smoke test with a three-decision horizon advanced optimizer steps from four to eight and recorded 1,024 resets in the second iteration.

Blood check and lint were clean. All 48 Blood tests passed, including 10 CUDA tests. The repository CPU suite passed 507 tests with 100 skipped and two warnings.

## Reproduce

Run from the repository root with the local Red ROM and parcel save. Compile outside the GPU lock. The standalone executable needs only Blood at build time, CUDA and standard system libraries. The default native initializer uses the same distributions as the model, with a different RNG from PyTorch. The standalone commands below use the system cuBLAS. For the verified reduction behavior, point `LD_LIBRARY_PATH` at NVIDIA cuBLAS 13.0.0.19, or use the benchmark runner below.

```sh
export PATH="$HOME/.blood/bin:$HOME/.local/bin:/usr/local/cuda/bin:$PATH"
blood/build_native_ppo.sh
GB_PPO_GUARD=1 flock /tmp/t3-gb10-gpu.lock target/gb-ppo --num-envs 1024 --steps 16 --segment-steps 4
GB_PPO_GUARD=1 flock /tmp/t3-gb10-gpu.lock target/gb-ppo --isolated --warmup 1 --iterations 3
blood test -k 'gbxcule_rl_native.'
blood/test_cuda.sh
```

The [comparison harness](../tools/bench_native_ppo.py) uses Python only for the PyTorch control, fixture export and offline comparison. Reuse an existing `target/blood_diverged.pt` or prepare it once with the command below. The [runner](bench_native_ppo.sh) handles the GPU lock for verification, benchmarks and profiling. Avoid an outer lock.

```sh
export PATH="$HOME/.blood/bin:$HOME/.local/bin:/usr/local/cuda/bin:$PATH"
uv sync --frozen --python 3.11
blood/build_rl.sh
export GBXCULE_SKIP_WARP_WARMUP=1
# Only if the local snapshot is missing
flock /tmp/t3-gb10-gpu.lock uv run --no-sync python tools/bench_blood_live.py prepare --segment-steps 1
CUDA_VISIBLE_DEVICES="" uv run --no-sync python tools/bench_native_ppo.py prepare
blood/bench_native_ppo.sh verify
blood/bench_native_ppo.sh torch isolated
blood/bench_native_ppo.sh native isolated
blood/bench_native_ppo.sh torch live
blood/bench_native_ppo.sh native live
blood/bench_native_ppo.sh trace
```

Use `ENVS=1024` to select a smaller sweep. The `verify` command requires only the ROM and save in addition to the prepared libraries. The diverged benchmark also needs the snapshot. To repeat the 32K pair, run `ENVS=32768 blood/bench_native_ppo.sh torch live` and `ENVS=32768 blood/bench_native_ppo.sh native live`. The profiler command needs Nsight Systems and sqlite3. It runs the 1K profiles. On a shared GPU, use `--segment-steps 1` for any additional large live profiles. All binary fixtures and traces stay under the ignored `target/` directory.
