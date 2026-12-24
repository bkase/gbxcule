# Training and testing the C.1 cartridge policy

The two actors accept a batch of 138 unsigned bytes and their own recurrent memory. The first 110 bytes are sampled tile IDs, including the two repeated dialogue rows. The next 24 summarize visible sprites in OAM order. The last four describe the previous ghost action, release, LCDC and scroll phase. [The CPU reference](../src/gbxcule/rl/haunted_spec.py) and [the CUDA extractor](gbxcule_cuda/csrc/gbxcule_haunted.cu) implement the same [OBS_V1 specification](HAUNTED_CARTRIDGE.md).

## Reproduce the runs

Use the English Red ROM and the local post-boot Oak's Lab start state. The environment checks their SHA-256 values. Build outside the GPU lock. Run from the repository root on the GB10.

```sh
export PATH="$HOME/.blood/bin:$HOME/.local/bin:/usr/local/cuda/bin:$PATH"
uv sync --frozen
blood/build_rl.sh
export GBXCULE_SKIP_WARP_WARMUP=1 OMP_NUM_THREADS=4
uv run --no-sync python -m pytest -q tests/test_haunted_rl.py -k 'not cuda'
uv run --no-sync flock --no-fork /tmp/t3-gb10-gpu.lock python -m pytest -q tests/test_haunted_rl.py -k cuda
```

Use `flock --no-fork` so the Python process inherits the lock. The trainer and evaluator synchronize CUDA work and call `share_gpu()` about every two seconds. They retain the machine vectors and optimizer across releases. SPS counts decisions for all emulated lanes, including padding after early success. The timer excludes time waiting to reacquire the GPU.

### PPO teacher

The recorded experiment initialized the asymmetric critic from the `fit.keys` and `fit.rows` transition counts of the earlier [Blood PPO parcel experiment](PPO.md). The counts-only file is local to this worktree. Omit `--critic-counts` to start with an empty table. The cold start can take more iterations. The actor always starts with random weights for this command.

```sh
run_haunted_gpu() {
    uv run --no-sync flock --no-fork /tmp/t3-gb10-gpu.lock python -u "$@"
}
root=target/haunted_checkpoints
run_haunted_gpu tools/train_haunted_cart.py --iterations 160 --save-every 25 --retain-snapshots \
    --critic-counts "$root/critic/parcel_counts.pt" --output "$root/one"
```

The actor embeds each OBS_V1 byte, updates short-term memory and learns a recurrent gate between policies. A loss on the time of the pickup reward teaches the gate. The actor estimates it from screens at inference. The separate value network learns discounted returns from compact training state. A second training loss fits both heads to Bellman advantages from the empirical transition counts. The count updates use the actual buttons, including overrides. PPO policy gradients exclude forced human and sticky steps. Terminal transitions cut GAE and reset the recurrent state.

Rewards cover new event bits, new locations and map visits, party level gain, damage, victories, pickup, delivery and badges. Actor inputs exclude coordinates, events, rewards and all other game state in WRAM. The GPU observation test flips every byte of WRAM and checks equality.

### Online DAgger student

The teacher saves screen and private memory pairs in `experience.pt`. This initializes replay. During training the student drives every live machine and the teacher supplies soft action targets at the visited screens. The first two commands use the 100th and 160th teacher iterations. Keep `--retain-snapshots` on for the teacher to save intermediate replays. The local copies from the original training run have been named to match these commands.

```sh
run_haunted_gpu tools/train_haunted_cart.py --student --seed 8201 \
    --teacher "$root/one/teacher-0100.pt" --experience "$root/one/experience-0100.pt" \
    --iterations 60 --rollout 8 --updates 72 --batch 1024 --lr .003 \
    --save-every 10 --output "$root/s1"
run_haunted_gpu tools/train_haunted_cart.py --student --seed 7813 \
    --teacher "$root/one/teacher.pt" --experience "$root/one/experience.pt" \
    --iterations 50 --rollout 10 --updates 96 --batch 1536 --lr .0025 \
    --density .30 --threshold 1.1 --save-every 10 --output "$root/s2"
```

The parcel students have width 64, 128 hidden units, four contiguous MT4 decay bands and eight experts in one layer. A shared scalar Int8 embedding table keeps every spatial position. A sparse encoder row learns a slow-band write from the distribution of the teacher's gate activations. The row's five inputs and embedding indices are selected from the training screens. In the hardened model the slowest MT4 decay retains small writes because rounding 8 × 240 / 256 gives 8. These cells use exactly the same matrix operations as every other state cell.

The first 40% of optimizer updates use float projections. The remaining 60% switch both ternary weights and Int8 activations on together. Row thresholds and scales are calibrated once at the switch. A density budget can further restrict nonzero weights. The gbtrain STE primitives use ties-to-even quantization. The hard forward also enforces the cartridge's signed division, integer square root, saturation, residual and LUT conventions. The QAT gradient passes through the smooth norm and tanh GELU. The on-device actor uses the independent integer kernel after hardening.

For a separate timing experiment, the next run uses a sample from frame six of the previous command. The teacher sees the fresh screen at commitment. Half of the machines collect on-policy teacher examples and half follow the student. All trajectories remain subject to motor noise and human takeovers. At test time every lane runs only the hardened student.

```sh
run_haunted_gpu tools/train_haunted_cart.py --student --seed 7813 \
    --teacher "$root/one/teacher.pt" --experience "$root/one/experience.pt" \
    --iterations 60 --rollout 12 --updates 72 --batch 1536 --lr .0025 \
    --density .30 --threshold 1.1 --save-every 10 --output "$root/s3" \
    --capture 6 --mentor-lanes 512
```

The compiler input is the checkpoint **directory** containing `manifest.json` and SHA-256-checked little-endian binaries. The PyTorch teacher, value network, dynamics, replay data and latent student weights stay on the training machine.

### Paired evaluation

```sh
run_haunted_gpu tools/eval_haunted_cart.py "$root/s1/hard-0060" \
    --sampling-scale .015 .02 .025 .03 .037 --seed 38271 --seeds 64 \
    --limit 3072 --output "$root/s1/eval.json"
run_haunted_gpu tools/eval_haunted_cart.py "$root/s2/hard-0050" \
    --capture 24 6 --sampling-scale .025 .032 --seed 43761 --seeds 64 \
    --limit 2048 --output "$root/s2/eval.json"
```

Evaluation reloads only the binary checkpoint. CUDA produces integer logits, experts and next state. Sampling uses the same eight xorshift16 draws and signed Gumbel table as the SM83 reference. Pass a scale of zero for greedy argmax. A larger positive scale reduces exploration.

Each cohort uses the same consecutive seeds. Clean play samples the policy without motor noise. Sticky play repeats the previous ghost action with probability 0.15. Sabotaged play adds 10–40 human decisions after each interval of 100–300 ghost decisions. Bursts mix walking, turns, interactions and Start/A/B mashing. The ghost memory, previous ghost action and sampling RNG pause during each takeover. Only the first subsequent ghost observation has its release bit set.

Each machine starts at the same original save, advances continuously and receives eight held frames and sixteen released frames per decision. Capture 24 samples at the end of the decision. Capture 6 models the earlier sample needed to pipeline SM83 inference. Initial observations and takeover releases use the current hardware state. This timing experiment omits variable instruction cost and the actual cartridge hook. Booting the patched ROM is a separate check.

A successful seed must first have the occupied parcel slot and pickup flag, then both flags and an empty parcel slot. Time limits count as failures. Output includes the first tick for each milestone and per-seed counts in the order human decisions, releases, sticky decisions and total decisions. Counts stop at the first confirmed goal.

### Continuing toward Badge 1

```sh
run_haunted_gpu tools/train_haunted_cart.py --goal badge --teacher "$root/one/teacher.pt" \
    --critic-counts target/kanto/scout --output "$root/badge" \
    --save-every 40 --retain-snapshots --iterations 120 --limit 5000 --rollout 24 --epochs 3 \
    --batch 2048 --lr .001 --seed 1022
```

The optional archive argument here is the earlier [Kanto RL](KANTO.md) rollout directory. That earlier search used regional priorities. Here it provides a training-only transition prior, so this run measures warm-started online learning. No regional objective is supplied to the new trainer. The trainer treats each segment as independent observations of transitions, stopping the import at the first badge. The recorded run imported 614,400 transitions across 3,805 observed locations. The actor receives no action tape, map coordinates or branch identifiers. It retains the first teacher and learns a continuation and a second screen-based gate. The training labels follow the delivery reward. Use `--goal badge` with the student and evaluator to keep playing after delivery. The evaluator counts Route 2, Viridian Forest, Pewter and badge bit zero only after a confirmed parcel delivery.

## GB10 measurements

All rates below use the English Red ROM in the Blood CUDA emulator, with the binary integer network running on the GPU. They measure continuous play from the specified Oak's Lab state at a fixed 24 frames per command. Running the compiled SM83 code introduces a variable delay, so its results need to be measured separately.

The files are local under `target/haunted_checkpoints/` in the training worktree. Each model below has a `manifest.json` and a directory of tensors in the compiler's `haunted_ckpt.v1` format. Keep each manifest with its sibling binaries. All the data, weights and ROM inputs stay outside git.

### Parcel S1

Use `s1/hard-0060/` at scale 0.020 and capture 24. Its manifest SHA-256 is `639a092281d980198596234835515e7e5484ef1ce55290e735089c0dea4cfefa`. The scale sweep in `s1/eval.json` used paired seeds 38271–38334 and a 3,072-decision limit. All 64 seeds reached pickup in each of the three 0.020 cohorts. The median time to delivery among successes was 651 clean decisions, 732.5 sticky and 813 sabotaged. The last cohort included 6,629 human decisions, 256 releases and 8,932 sticky decisions.

| Scale | Clean | Sticky | Sticky plus hijacks |
| --- | ---: | ---: | ---: |
| 0.015 | 60/64 | 64/64 | 62/64 |
| 0.020 | 61/64 | 64/64 | 63/64 |
| 0.025 | 58/64 | 55/64 | 64/64 |
| 0.030 | 63/64 | 59/64 | 61/64 |
| 0.037 | 61/64 | 61/64 | 63/64 |

The PPO teacher took 2,621,440 decisions at 9,616 active SPS. S1 trained for 491,520 decisions and 4,320 gradient updates at 4,651 active SPS. The evaluation ran 2,949,120 decisions at 10,878 active SPS, including lanes already finished. Active time was 271.12 seconds with 690.1 seconds spent yielding and waiting for the lock. The longest measured evaluation interval between handoffs was 2.089 seconds.

### Sparse parcel S2

Use `s2/hard-0050/` at scale 0.032 when the cartridge needs sparser projections. Its manifest SHA-256 is `883ca1d13d81f85eb207551835a45ecee2c06e7293c56da0d7c63109dfe39e63`. S2 trained for 512,000 decisions and 4,800 gradient updates at 4,264 active SPS. Evaluation ran 1,572,864 decisions at 8,676 active SPS. The paired trials in `s2/eval.json` used seeds 43761–43824 and a 2,048-decision limit.

| Capture frame | Scale | Clean | Sticky | Sticky plus hijacks |
| ---: | ---: | ---: | ---: | ---: |
| 24 | 0.025 | 61/64 | 59/64 | 53/64 |
| 24 | 0.032 | 60/64 | 57/64 | 59/64 |
| 6 | 0.025 | 8/64 | 8/64 | 4/64 |
| 6 | 0.032 | 1/64 | 2/64 | 6/64 |

The early capture has a large accuracy cost. Do not infer native ROM success rates from the frame-24 trials. At frame 24 and scale 0.032, the heavy trials included 6,006 human decisions, 239 releases and 8,054 sticky decisions.
