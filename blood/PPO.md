# Live Blood PPO for Oak's Parcel

The default PPO trainer for the pooled feed-forward policy is the zero-PyTorch native Blood + CUDA executable `target/gb-ppo` ([native PPO architecture and GB10 benchmarks](NO_PYTORCH.md)). It compiles directly against the PTX-derived `sm_121` emulator kernels, runs without Python or PyTorch, and supports loading/saving raw FP32 parameter files via `--weights` and `--save-weights`.

```sh
export PATH="$HOME/.blood/bin:$HOME/.local/bin:/usr/local/cuda/bin:$PATH"
blood/build_native_ppo.sh
GB_PPO_GUARD=1 flock /tmp/t3-gb10-gpu.lock target/gb-ppo \
    --num-envs 32768 --steps 16 --segment-steps 1 --iterations 1 \
    --save-weights target/native_ppo_weights.bin
```

Use the PyTorch trainer (`tools/rl_train_blood_parcel.py`, below) when you specifically need `--dyna`, `--cnn`, or `--sequence` (GRU).

The policy starts in Oak's Lab at (5, 4) with a level 5 starter, an empty bag and zero quest flags. Every 24 emulated frames the network sees the latest image and RAM features and emits eight logits. One sampled action or the argmax drives the same live machine for eight frames, followed by sixteen released frames. All training episodes begin at `states/rl_oak_parcel/start.state`. The other saved states are detector test fixtures only.

## Verified run on GB10

The evaluated checkpoint trained from random weights on the local English Red ROM (SHA-256 `5ca7ba01642a3b27b0cc0b5349b52792795b62d3ed977e98a09390659af96b7b`). The initial save's SHA-256 was `c152482e04c9032df7830f62d0e5635b586c03777a06a14c4a78ed472d003dfe`. The exported policy's SHA-256 was `1c916e9ff66e880e643f7a42e997eb95a275aca1da4e34062d46b56b04863094`. ROM, checkpoints and footage stay local.

| Policy | Pickup | Delivery | Pickup steps, min / median / mean | Delivery steps, min / median / mean |
| --- | ---: | ---: | ---: | ---: |
| Sampled, seeds 18971–19226 | 256/256 | 256/256 | 134 / 205 / 201.50 | 400 / 509 / 510.77 |
| Greedy | 256/256 | 256/256 | 170 / 170 / 170 | 518 / 518 / 518 |

Each trial started at the same save with a limit of 1,536 decisions. The greedy trials repeat a deterministic trajectory. The sampled trials vary the action RNG. These results describe this ROM and initial state. Both evaluations require an occupied bag slot containing item 0x46 with D74E bit 1 set, then D74E bit 0 and the ordered outward and return map visits. Each successful run ended with D74E = 0x03.

| Cumulative decisions | Training observation |
| ---: | --- |
| 573,440 | First rollout reaching Viridian City |
| 1,212,416 | First pickup |
| 3,342,336 | First delivery |
| 3,604,480 | 167 deliveries during the preceding 30 iterations. A frozen stochastic test at a shorter 768-step limit delivered 196/256 |
| 4,587,520 | 860 more deliveries in 30 iterations, 414/443 finished episodes delivered in the last ten |
| 5,046,272 | One generation of greedy policy search, 76/1,024 candidates delivered in 448 steps |

The 160 PPO iterations took about 399 seconds of active training time. The final search added 39 seconds, for 438 seconds at about 11,528 decisions/s including live emulation and updates. This excludes initialization, checkpoint I/O, other experiments and shared GPU waits. A separate short throughput check at 32,768 lanes × 16 steps with four epochs, Dyna and synchronization debugging reached 94,863 decisions/s. The solving run used 1,024 lanes. In separate 1,048,576-decision baseline trials, the full CNN and a 32-step GRU each reached Route 1 with zero pickups. The solved policy uses pooled images and no GRU.

## Evaluate and record

```sh
export PATH="$HOME/.blood/bin:$HOME/.local/bin:/usr/local/cuda/bin:$PATH"
flock /tmp/t3-gb10-gpu.lock uv run --no-sync python tools/eval_blood_parcel.py \
    --episodes 256 --seed 18971 --policy stochastic
flock /tmp/t3-gb10-gpu.lock uv run --no-sync python tools/eval_blood_parcel.py \
    --episodes 256 --policy argmax
flock /tmp/t3-gb10-gpu.lock uv run --no-sync python tools/render_blood_parcel_video.py \
    --argmax --stride 6
```

These tools default to `target/oaks_parcel_solved.pt`. The renderer needs ffmpeg with libx264, ffprobe and DejaVu fonts. The same CUDA emulator that supplies packed policy observations latches native PPU scanlines every six frames. The renderer scales the 160 × 144 image by four using nearest neighbor, places a HUD below it, and uniformly samples the recording for a 30 fps video up to one minute long. It independently reads the live machine's WRAM after each action, including the terminal state. Route checks run after play. The renderer writes `target/oaks_parcel_rl_delivery.mp4`, the full decision and RAM log `target/oaks_parcel_rl_delivery.json`, and eight PNGs in `target/oaks_parcel_milestones/`.

The recorded greedy episode entered Pallet at step 8, Route 1 at 27, Viridian at 117 and the Mart at 145. Pickup occurred at 170 (D74E = 0x02). The return reached Viridian at 174, Route 1 at 200, Pallet at 340 and the lab at 362. The parcel left the bag at 411. The quest flag changed at 518 (D74E = 0x03), after the dialogue. The verified file has 1,800 H.264 frames, 640 × 720 with the HUD, 30 fps, yuv420p, 60 seconds, and no audio.

## Train from scratch

Use the CUDA-enabled uv environment, a local `red.gb`, and the parcel start state. Build the shared library from the repository root after changing CUDA sources. This example releases the GPU between segments. Each resume starts new episodes and restores learned parameters, optimizer moments, training step count and empirical dynamics.

```sh
export PATH="$HOME/.blood/bin:$HOME/.local/bin:/usr/local/cuda/bin:$PATH"
blood/build_rl.sh
run_parcel_segment() {
    flock /tmp/t3-gb10-gpu.lock uv run --no-sync python tools/rl_train_blood_parcel.py \
        --seed 333 --num-envs 1024 --minibatch-size 2048 --ppo-epochs 3 \
        --lr .001 --entropy-coef .02 --gamma .997 --gae-lambda .96 \
        --max-steps 1536 --stagger --dyna --debug-sync \
        --checkpoint target/parcel.pt "$@"
}
run_parcel_segment --iterations 40 --steps-per-rollout 16 --fit-discount .98 --fit-sharpness 150
for segment in 1 2; do
    run_parcel_segment --iterations 30 --steps-per-rollout 32 --resume target/parcel.pt \
        --fit-discount .992 --fit-sharpness 400
done
run_parcel_segment --iterations 30 --steps-per-rollout 32 --resume target/parcel.pt \
    --end-on-faint --fit-discount .996 --fit-sharpness 850
run_parcel_segment --iterations 30 --steps-per-rollout 32 --resume target/parcel.pt \
    --end-on-faint --fit-discount .992 --fit-sharpness 650 --lr .0005 --entropy-coef .01
flock /tmp/t3-gb10-gpu.lock uv run --no-sync python tools/tune_blood_parcel.py \
    --checkpoint target/parcel.pt --output target/oaks_parcel_solved.pt
```

Greedy policy search perturbs only the two network output biases with Gaussian noise. The scale varies linearly from 0 to 1.3 across 1,024 candidates. Each candidate plays from the initial save with fixed weights and argmax. Among deliveries, the score minimizes steps plus 180 times the noise scale. Candidate 28 delivered at step 422 during this short search. The exported checkpoint uses the original training horizon. This changes the time fraction input, so the full evaluation and recording finish at step 518. The inference file contains network parameters and settings without optimizer or transition tables.

For the evaluated policy, the 40 short rollouts were followed by two 30-iteration segments with 32 steps per rollout, fit discount 0.992 and sharpness 400. These first 100 iterations used the development version of the same training method, with default AdamW decay on the auxiliary network and natural game handling of fainting. The final two segments used the current trainer with faint termination. The commands above use the current trainer, which uses zero weight decay.

Training is stochastic, and GPU reductions and the initial exploration order affect the number of iterations to success. A second run entirely with the current code used faint termination throughout and the 0.996/850 schedule immediately after the short rollouts. It reached pickup by 950,272 decisions and made its first 32 deliveries at 2,621,440 decisions. Evaluate each new checkpoint independently. Repeat a training segment with `--resume` before tuning if deliveries have yet to appear.

Short rollouts with 1,024 environments let the network learn from new locations often. This trades peak throughput for more updates per decision. The first episode in each lane gets a different time limit with `--stagger`. Subsequent episodes use the full limit. Evaluation always starts every lane at step zero with the full budget.

The trainer emits one JSON settings record followed by iteration records. `picked` and `delivered` count transitions during that rollout. Rates and return statistics use only episodes that finished during the rollout, including those that started earlier. They are null when none finished. Map lists are split by stage and include all IDs, including outbound 0, 12, 1, 42 and inbound 1, 12, 0, 40. These lists are diagnostics. Training receives no route, map-specific reward, expert data, scripted actions or intermediate save states.

## What learns

- The PPO actor and critic share BF16 image and RAM encoders. The packed image represents 80 × 72 pixels at four shades mapped to [0, 1]. The default uses 4 × 4 average pooling. `--cnn` instead projects 8 × 8 patches and applies a channels-last convolution. The RAM encoder combines [48 features](../src/gbxcule/rl/blood_parcel_env.py) with learned embeddings for map, x, y and stage. Features include movement, facing, previous action, reward, time, HP, battle, text, menu and quest bits. The text ID can persist during movement, so the model also sees border tiles and menu state. Stage-specific actor and value heads separate the outward and return journeys on the same tiles.
- `--sequence 32` adds a GRU with 32-step truncated backpropagation. Minibatches shuffle intact sequences. Both the rollout length and minibatch size must be divisible by sequence length. The minibatch size must divide the rollout size. Terminal transitions reset memory and cut GAE.
- `--dyna` adds a second neural policy trained from the actor's own one-step experience. After the PPO epochs, a [CUDA kernel](gbxcule_cuda/csrc/gbxcule_dyna.cu) accumulates transition counts for stage, map, position and mode (four facings, text or menu). It excludes automatic resets. Up to 8,192 locations and six outcomes per state-action pair fit in the model. Overflow of the location table fails training. `dropped_outcomes` reports unrepresented outcomes.
- Each of 192 Bellman sweeps estimates the discounted value of reaching a quest event in the current stage or collecting a single novelty payoff, `1 / (1 + visits / 32)`. The sweeps integrate over the observed successor frequencies. At a new location a count bonus favors less tried actions. Otherwise the targets use a softmax of relative action advantages with `--fit-sharpness` controlling the scale. A [two-hidden-layer MLP](../src/gbxcule/rl/blood_dyna.py) learns the distribution with 48 gradient updates on the observed states. It uses separate and joint location embeddings, shared hidden layers and mode-specific outputs. Only learned neural weights participate at inference. No transition counts, planning or external action selection are used during play.
- The fitted logits stay frozen during rollout and PPO updates. PPO learns a bounded additive correction to these logits, using the full observation. It supplies all battle logits. Every decision is taken from the combined neural distribution. For exploration the trainer defaults to +0.03 per new location, +0.5 for the first visit to any map in that stage, +15 for pickup, and +75 for delivery. Dialogue, generic items, unrelated event flags, level changes and survival give no reward in this recipe. The critic learns from rewards scaled by 0.1. Reported returns are unscaled.
- Each lane tracks tile visits in an 8,192-entry epoch table and map visits in a 256-bit set. Tile hash collisions can suppress novelty. In the recorded run the outbound leg used 110 distinct slots for 111 unique locations and the return leg used 108 slots for 108 locations. The map set is exact. Pickup advances the epoch and clears the set once, so returning through previously visited maps is rewarding. The pickup stage stays latched through the handoff even when the bag empties. `--no-curiosity-reset` preserves both histories. `--end-on-faint` ends an episode when party slot one's HP falls to zero, preventing a blackout trip home.

## Device execution

PyTorch owns the live MBC3 machines, start state, ROM, rollout buffers and optimizers. CUDA kernels operate on borrowed pointers on the current PyTorch stream. Scheduling sorts indices by program state, map and the current action. RAM stays in logical lane order. Packed rendering writes 1,440 bytes per machine to the rollout. The post kernel saves terminal signals before masked restore. The optional recorder retains physical terminal RAM for independent inspection.

The sampler uses persistent per-lane RNG state. Fused GAE computes normalized advantages, and a fused PPO derivative handles clipping, entropy and value loss. FP32 parameters, global gradient clipping and fused AdamW support CUDA Graphs. The trainer captures rollout, minibatch updates and the optional policy fit separately. `--no-graphs` selects eager execution. `--debug-sync` enables PyTorch's synchronization error mode during the complete iteration. Logging reads the metrics tensor once afterward. The trainer reports approximate KL divergence, explained variance, battle starts and ends, faints and level changes.

## Verification

```sh
export PATH="$HOME/.blood/bin:$HOME/.local/bin:/usr/local/cuda/bin:$PATH"
blood/build_rl.sh
export GBXCULE_SKIP_WARP_WARMUP=1
flock /tmp/t3-gb10-gpu.lock uv run --no-sync pytest -q tests/test_blood_ppo.py -k 'not warp_step_parity'
flock /tmp/t3-gb10-gpu.lock uv run --no-sync pytest -q tests/test_blood_ppo.py -k warp_step_parity
```

The tests compare decoded shades and layouts, GAE, sampling probabilities and PPO gradients against PyTorch. They check all three parcel states, masked restore, epoch overflow, dialogue and bag exploits, uneven batches and graph/eager agreement. Warp parity covers four live decisions across all eight actions, including a time-limit reset. It checks packed pixels, WRAM, event bytes, coordinates, rewards and dones using the larger snow table and no dialogue bonus. The recording test checks native frame sampling against the live emulator. Other tests cover stage-specific map novelty, terminal RAM, faint termination, empirical value backups and graph capture with Dyna.

`--debug-sync` sets `torch.cuda.set_sync_debug_mode("error")` around the full iteration, restoring the prior mode before the metrics read. The original PPO implementation also had an independent Nsight Systems check on the GB10, before adding the auxiliary policy. The CUDA profiler range covered a warmed eager iteration followed by a graph iteration, each with 4,096 environments × 8 decisions × 24 frames, a three-step episode limit, four epochs and minibatches of 4,096. The trace contained 33 graph launches, **zero synchronization API calls, zero host transfers and zero CUDA allocations**. All 94 asynchronous copies were device to device. Setup, warm-up and the final metrics read were outside the range.

A separate trace of the original Warp trainer's first two decisions at 128 environments and four updates showed 2 context synchronizations, 25 stream synchronizations, 257 host-to-device and 280 device-to-host copies. The context waits include the time spent emulating. The trainer also branches on device `any()` results and reads counters per step and four scalars per minibatch. These traces check execution behavior at different sizes and are independent of the throughput measurements.

## Historical GB10 training measurements before stage conditioning and Dyna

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

The [live emulation benchmark](CUDA_LIVE.md) measures the first 16 decisions and a separate sample after 112 random decisions across the lab, Pallet, Route 1, Viridian and the Mart. It includes a matched before/after profile of a full 32,768 × 16 PPO iteration. The historical table above used a different workload.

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
