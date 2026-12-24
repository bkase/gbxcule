# Live Blood PPO for Oak's Parcel

The trainer runs Pokémon Red from a post-boot DMG state on the GB10. Each policy chooses one of the eight Puffer actions from the current observation. Each decision advances 24 frames with the button released after frame 8. The trainer collects a rollout, computes generalized advantage estimates (GAE), and trains on all transitions in each PPO epoch.

## Run

Use the repository's CUDA-enabled uv environment, a local `red.gb` and the parcel states. The shared library builds independently of the Blood CLI. Rebuild after changing either CUDA source.

```sh
export PATH="$HOME/.blood/bin:$HOME/.local/bin:/usr/local/cuda/bin:$PATH"
blood/build_rl.sh
flock /tmp/t3-gb10-gpu.lock uv run --no-sync python tools/rl_train_blood_parcel.py \
    --num-envs 4096 --steps-per-rollout 8 --minibatch-size 16384 \
    --ppo-epochs 4 --debug-sync --profile --checkpoint /tmp/parcel.pt
```

The first JSON line contains the settings. Each subsequent line reports one iteration with elapsed time, environment steps/s, emulated frames/s, PPO losses, entropy, clipping fraction, summed reward, parcel pickups, deliveries, completed episodes and visited map IDs. Use `--iterations` for continuing trajectories. The trainer writes checkpoints at `--checkpoint-every` intervals and at the end if `--checkpoint` is supplied. `--resume` restores parameters, Adam moments and the environment step count. It starts fresh episodes and uses the current command's learning rate. Match the saved architecture and sequence settings.

The minibatch size must divide the rollout size. The default policy averages 4×4 patches while decoding packed pixels, then combines a visual MLP, a map embedding and a RAM encoder. `--cnn` uses all 80×72 pixels with a learned 8×8 patch projection and a channels-last convolution. `--sequence 8` adds a GRU with eight-step truncated backpropagation. The sequence length must divide both the rollout length and the minibatch size. Recurrent minibatches shuffle intact sequences and zero memory at every terminal transition.

## Device execution

- PyTorch owns the ROM, the initial machine, all live machines and the rollout buffers. The C ABI receives borrowed pointers and the current PyTorch CUDA stream. The live bridge accepts MBC3 with 32 KiB RAM and no RTC. Other cartridge types continue to use the regular emulator.
- The GPU groups similar program counters, stack pointers, maps and current actions by sorting **indices**. RAM stays in logical environment order. Smaller batches use fewer active lanes per warp to keep more warps available as machines diverge. `--no-group` runs machines in index order. No future policy actions are required.
- The renderer writes 1,440 packed bytes per machine directly to the next rollout slot. The post-step kernel reads compact WRAM, writes the 32 features listed in [FEATURES](../src/gbxcule/rl/blood_parcel_env.py), records reward and done, and updates device counters. All 320 event bytes remain available through `env.events`. Done is the mask for the vectorized reset kernel. On a terminal step, reward and done describe the transition while pixels and features already describe the reset machine.
- Exploration uses one 16-bit epoch per hashed location, 2,048 locations per environment by default. At 16,384 environments this takes 64 MiB, down from 2 GiB. Collisions can suppress novelty bonuses. Raise `--snow-size` to a power of two up to 65,536 to reduce collisions. Pickup refreshes exploration history unless `--no-curiosity-reset` is set. Epoch wrap clears only that machine's table on the GPU.
- Reward defaults are 0.01 for a new location, 0.05 per increase in the maximum occupied bag slots, 5 for first pickup and 10 for delivery. Dialogue and step rewards default to zero. Dialogue can pay at most once per episode even if enabled. Each weight has a corresponding `--*-reward` flag. Delivery or the episode limit (`--max-steps`, default 2,048) ends the episode. Both cut GAE and recurrent state.
- BF16 autocast uses FP32 trainable parameters. One kernel samples from eight logits with persistent per-environment RNG state and writes the action, log probability and value. One thread per environment computes GAE in reverse, reducing moments for a separate normalization pass. A fused analytical PPO derivative supplies autograd with the gradient at the joint policy/value head. Optimization uses global gradient clipping and fused, capturable AdamW with zero weight decay.
- CUDA Graphs capture rollout plus GAE and a full minibatch update, including backward and Adam. Shuffling uses device permutations each epoch. `--no-graphs` selects eager execution. Construct and run `BloodPPO` on the same CUDA stream. `iteration()` returns a device tensor. The CLI reads it once after all epochs. Loading, initial capture, checkpoint I/O and logging are outside the device-only loop.

## Verification

```sh
export PATH="$HOME/.blood/bin:$HOME/.local/bin:/usr/local/cuda/bin:$PATH"
blood/build_rl.sh
export GBXCULE_SKIP_WARP_WARMUP=1
flock /tmp/t3-gb10-gpu.lock uv run --no-sync pytest -q tests/test_blood_ppo.py -k 'not warp_step_parity'
flock /tmp/t3-gb10-gpu.lock uv run --no-sync pytest -q tests/test_blood_ppo.py -k warp_step_parity
```

The tests compare decoded shades and layouts, GAE, sampling probabilities and PPO gradients against PyTorch. They check all three parcel states, masked restore, epoch overflow, dialogue and bag exploits, uneven batches and graph/eager agreement. Warp parity covers four live decisions across all eight actions, including a time-limit reset. It checks packed pixels, WRAM, event bytes, coordinates, rewards and dones using the larger snow table and no dialogue bonus. Throughput tests use the smaller table and the policy above.

`--debug-sync` sets `torch.cuda.set_sync_debug_mode("error")` around the full iteration, restoring the prior mode before the metrics read. Nsight Systems provided an independent check on the GB10. The CUDA profiler range covered a warmed eager iteration followed by a graph iteration, each with 4,096 environments × 8 decisions × 24 frames, a three-step episode limit, four epochs and minibatches of 4,096. The trace contained 33 graph launches, **zero synchronization API calls, zero host transfers and zero CUDA allocations**. All 94 asynchronous copies were device to device. Setup, warm-up and the final metrics read were outside the range.

A separate trace of the original Warp trainer's first two decisions at 128 environments and four updates showed 2 context synchronizations, 25 stream synchronizations, 257 host-to-device and 280 device-to-host copies. The context waits include the time spent emulating. The trainer also branches on device `any()` results and reads counters per step and four scalars per minibatch. These traces check execution behavior at different sizes and are independent of the throughput measurements.

## GB10 training measurements

These runs used the DGX Spark GB10 (`sm_121`), CUDA 13.0, PyTorch 2.9.1+cu130, Blood 0.0.21, the parcel start state, seed 1234, 32 decisions per environment and four PPO epochs. The installed PyTorch build warns that its advertised device range ends at 12.0. The kernels and tests ran on 12.1.

Both trainers use the same action codec and frame schedule. Warp uses the original FP32 `DualLobeActorCritic`, 4,096-sample minibatches and original rewards. Its disabled-AMP context previously re-enabled gradients inside `no_grad()`, which broke backward on the first update. Replacing it with `nullcontext()` lets the original trainer finish. Blood uses the pooled BF16 policy, 16,384-sample minibatches, CUDA Graphs, compact exploration and one-time bonuses. A separate Blood run also uses 4,096-sample minibatches. These are throughput comparisons of training pipelines. The policies choose different actions. They do not establish equivalent learning curves or a solved quest.

Wall time includes policy and sampling, live emulation, packed rendering, environment logic, GAE with normalization, shuffling, forward and backward passes and optimizer updates. Blood includes the final metrics transfer. Initialization, capture, checkpoints and time waiting for the shared GPU are excluded. Warp ran with external CUDA-event markers, yielding the GPU after each already-synchronous step and after groups of eight minibatches. Blood ran the 32-step graph uninterrupted. The first iteration starts from identical machines, so expect throughput to change as histories diverge.

For a short comparison, run each trainer from the repository root. Raise the environment count and rollout length for the full workload on an available GPU. For Warp set total steps to the product of environment count, rollout length and iteration count.

```sh
export PATH="$HOME/.blood/bin:$HOME/.local/bin:/usr/local/cuda/bin:$PATH"
flock /tmp/t3-gb10-gpu.lock uv run --no-sync python tools/rl_train_ppo_parcel.py \
    --rom red.gb --state states/rl_oak_parcel/start.state --profile \
    --num-envs 4096 --steps-per-rollout 1 --total-env-steps 4096 \
    --minibatch-size 4096 --ppo-epochs 4 --checkpoint-every 0 --run-root /tmp/warp-ppo
flock /tmp/t3-gb10-gpu.lock uv run --no-sync python tools/rl_train_blood_parcel.py \
    --num-envs 4096 --steps-per-rollout 1 --minibatch-size 4096 \
    --iterations 1 --ppo-epochs 4 --profile --debug-sync
```

### First iteration

SPS counts environment decisions. Emulated FPS is SPS × 24, computed before rounding. Speedup uses equal environment counts. [Warp 1.11 cannot allocate the flat RAM array at 32,768](README.md#cuda).

| Envs | Warp SPS | Warp FPS | Blood SPS | Blood FPS | Speedup | Blood SPS at matched minibatch |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 4,096 | 592 | 14,200 | 25,963 | 623,108 | 43.9× | 25,867 |
| 8,192 | 1,112 | 26,698 | 33,383 | 801,187 | 30.0× | 35,518 |
| 16,384 | 1,174 | 28,183 | 46,558 | 1,117,389 | 39.6× | 49,950 |
| 32,768 | — | — | 78,515 | 1,884,369 | — | — |

Each stage below is milliseconds per iteration with its share of wall time. Policy includes action sampling and the bootstrap forward pass. Emulation includes scheduling. Reward and reset include the detectors, exploration and metrics. PPO includes shuffling, backward and optimization. Timing overhead, logging transfers and rounding account for small differences between stage sums and totals. The extra Warp row shows a second iteration with continuing trajectories. The matched Blood rows use 4,096-sample minibatches.

| Pipeline and envs | Total | Emulate | Render | Reward and reset | Policy | GAE | PPO |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Warp 4,096 | 221,531.7 | 214,788 (97.0%) | 1,083 (0.49%) | 35.6 (0.02%) | 871.5 (0.39%) | 3.945 (0.0018%) | 4,741 (2.1%) |
| Warp 4,096 second | 225,641.2 | 219,514 (97.3%) | 1,081 (0.48%) | 18.7 (0.0083%) | 523.2 (0.23%) | 0.974 (0.0004%) | 4,499 (2.0%) |
| Warp 8,192 | 235,656.3 | 223,183 (94.7%) | 2,274 (0.96%) | 19.5 (0.0083%) | 1,096 (0.47%) | 0.971 (0.0004%) | 9,074 (3.9%) |
| Warp 16,384 | 446,463.8 | 421,588 (94.4%) | 4,662 (1.0%) | 26.8 (0.0060%) | 2,278 (0.51%) | 1.002 (0.0002%) | 17,894 (4.0%) |
| Blood 4,096 | 5,048.4 | 4,988 (98.8%) | 13.1 (0.26%) | 1.661 (0.03%) | 3.128 (0.06%) | 0.066 (0.0013%) | 42.5 (0.84%) |
| Blood 8,192 | 7,852.7 | 7,730 (98.4%) | 29.1 (0.37%) | 3.145 (0.04%) | 6.623 (0.08%) | 0.066 (0.0008%) | 84.0 (1.1%) |
| Blood 16,384 | 11,261.0 | 11,022 (97.9%) | 56.8 (0.50%) | 5.510 (0.05%) | 14.1 (0.13%) | 0.121 (0.0011%) | 162.0 (1.4%) |
| Blood 32,768 | 13,355.0 | 12,871 (96.4%) | 118.0 (0.88%) | 9.963 (0.07%) | 28.6 (0.21%) | 0.232 (0.0017%) | 327.3 (2.5%) |
| Blood 4,096 matched | 5,067.2 | 4,987 (98.4%) | 12.9 (0.26%) | 1.676 (0.03%) | 3.067 (0.06%) | 0.043 (0.0008%) | 62.8 (1.2%) |
| Blood 8,192 matched | 7,380.7 | 7,221 (97.8%) | 28.6 (0.39%) | 2.918 (0.04%) | 6.043 (0.08%) | 0.066 (0.0009%) | 122.2 (1.7%) |
| Blood 16,384 matched | 10,496.3 | 10,174 (96.9%) | 57.7 (0.55%) | 4.676 (0.04%) | 14.5 (0.14%) | 0.119 (0.0011%) | 244.9 (2.3%) |

Three independent first iterations at 32,768 environments on the final build gave 78,760, 78,515 and 77,205 SPS. The tables use the median run for that size. An earlier build before adapting warp width reached 84,013 SPS on one run. Smaller rows each use one first iteration per configuration. At 8,192 and 16,384, the smaller minibatch runs spent longer on PPO but less on emulation. Emulation time varied more than the difference in optimizer cost.

### Live emulation

These are the mean times for the emulator portion of **one** policy decision across the vector. They include generating and sorting scheduling keys on the GPU. The render and training costs are in the end-to-end tables.

| Environments | Mean ms per vector step | Emulation FPS |
| ---: | ---: | ---: |
| 4,096 | 155.872 | 630,670 |
| 8,192 | 241.550 | 813,943 |
| 16,384 | 344.451 | 1,141,574 |
| 32,768 | 402.215 | 1,955,255 |

### Longer rollouts

For GPU sharing, the benchmark harness split longer rollouts into 16-decision graph segments. It synchronized and released the lock between segments, excluding lock waits from elapsed time. GAE and all four PPO epochs ran once per complete rollout. The regular trainer captures the entire rollout in one graph. The second 64-step iteration continued from the states and policy produced by the first.

| Envs | Decisions | Iteration | SPS | FPS | Total ms | Emulation ms | PPO ms |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 32,768 | 64 | 1 | 62,390 | 1,497,362 | 33,613.5 | 32,585.5 | 730.5 |
| 32,768 | 64 | 2 | 67,785 | 1,626,844 | 30,938.2 | 29,972.8 | 666.4 |
| 32,768 | 128 | 1 | 68,549 | 1,645,164 | 61,187.4 | 57,515.4 | 3,073.0 |

An earlier build measured 76,051 SPS and 67,540 SPS over two 64-step iterations. In the first iteration, emulation took 26.62 s on the earlier run and 32.59 s on the final run. Treat these single samples as a guide to costs. They cannot isolate the effect of rollout length from variability in emulator runtime.

### Performance choices

**Scheduling.** With 4,096 environments and 20 random decisions, four active lanes per warp reached 662K FPS versus 371K for full warps. At 8,192 environments the best tested width was eight lanes, and at 16,384 it was sixteen. At 32,768 all lanes are active. In a 20-step scheduling test at 32,768, splitting actions into intervals of eight, four or one frame produced identical RAM, cart RAM, state planes, packed output and features. Over the last ten decisions, regrouping once per decision reached 1.90M FPS versus 1.84M, 1.83M and 1.84M for those shorter intervals. The live step sorts once.

**Unpacking.** At 16,384 images, ten CUDA-event repetitions after warm-up averaged 7.74 ms for the existing int64-indexed LUT with FP32 normalization, 5.36 ms for LUT plus BF16 normalization and 1.05 ms for full-resolution native BF16 decoding. The fused 4×4 pooling path took 0.175 ms and produces one sixteenth as many values. Full-resolution speedups were 7.4× and 5.1× respectively.

**Policies and updates.** This microbenchmark held emulator frames at zero to isolate policy costs, with 16,384 environments, eight decisions and four epochs. Policy time includes bootstrap and sampling. Update time covers all 131,072 samples four times. These are CUDA-event milliseconds per iteration.

| Model | Minibatch | Graphs | Policy ms | Update ms |
| --- | ---: | --- | ---: | ---: |
| Pooled | 4,096 | Yes | 3.76 | 62.83 |
| Pooled | 8,192 | Yes | 3.78 | 46.86 |
| Pooled | 16,384 | Yes | 3.71 | 42.18 |
| Pooled | 32,768 | Yes | 3.71 | 39.55 |
| Pooled | 16,384 | No | 4.26 | 60.01 |
| Full CNN | 16,384 | Yes | 28.71 | 238.78 |
| Pooled + GRU, length 8 | 16,384 | Yes | 7.68 | 77.85 |

The 16,384 default gives twice as many optimizer steps as 32,768 for a small increase in iteration time. Use the CNN or GRU to test whether finer spatial detail or episode memory improves learning.

With live emulation enabled at the same batch dimensions and 16,384-sample minibatches, four epochs delivered 77,597 SPS for the pooled model, 75,283 for the GRU and 69,660 for the CNN. Two epochs on the pooled model reached 78,714 SPS. Halving the PPO work saved only 21 ms of the 1,689 ms pooled iteration. All of these short runs start from the same state, so their absolute rates are higher than the longer, more divergent rollouts.
