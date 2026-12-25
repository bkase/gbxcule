# Neural cartridge lab

The release earns Boulder, Cascade and Thunder from blank SRAM on two physical input schedules. PyBoy hold22 reaches Rock Tunnel. Blood CPU hold18 reaches Route 9. **No Lavender, Celadon or Erika win has been observed.** The program runs entirely on the emulated SM83. I did not test physical flash hardware.

## Build and play

Start with a clean US Red image at `red.gb`. The linker checks its SHA-256. No saved game, training archive, GPU or instrumented emulator is needed to link or play the release.

```bash
export PATH="$HOME/.blood/bin:$HOME/.local/bin:/usr/local/cuda/bin:$PATH"
export CUDA_VISIBLE_DEVICES="" GBXCULE_SKIP_WARP_WARMUP=1
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
uv sync --frozen
uv run --frozen python -m tools.haunted_neural_rl.native release
sha256sum target/haunted_neural_red.*
```

Start the ROM with a fresh battery file in an emulator supporting MBC5 and 128 KiB SRAM. Hold SELECT to pause the agent and play. SELECT itself is stripped from the game input. Releasing it resumes the policy. The takeover can change the subsequent outcome.

| Local artifact | Bytes | SHA-256 |
| --- | ---: | --- |
| `target/haunted_neural_red.gb` | 8,388,608 | `b2e0c286f2ff2733f34992aa95b39a7bf9a3fa0e573dd62e7875b0858227ceb6` |
| `target/haunted_neural_red.bps` | 5,752,185 | `28c758b8c5ddff00e03fb95b14b8e1f48de269a6da697551d70d8c374efd0f27` |
| `target/haunted_neural_red.ips` | 5,753,732 | `3acc90344973d336fb8bd52b51e476b74073dde7622b0667aae21b030ee93c78` |

The two [checkpoint files](../tools/haunted_neural_rl/checkpoint/) add 112,452 bytes to the existing [Wave 2 checkpoint](../tools/haunted_wave2/checkpoint/). A clean export of the tracked source and weights with only the base game added regenerated all three artifacts byte for byte. Both patch decoders also regenerated the ROM. The ROM and patches remain local.

## Native evidence

The [PyBoy trace](../tools/haunted_neural_rl/traces/confirmP_hold22.npz) and [Blood trace](../tools/haunted_neural_rl/traces/confirmB_hold18.npz) contain every committed decision, the ROM hash, frame-indexed physical inputs and input digest. The table gives the first observed committed frame. A dash indicates an event absent at the limit. The long runs started with every SRAM byte at FF. A separate test compares startup under zero, FF and deterministic random fills.

| Observation | PyBoy hold22 | Blood hold18 |
| --- | ---: | ---: |
| Parcel delivered | 29,756 | 30,563 |
| Brock | 133,804 | 142,280 |
| Misty | 962,405 | 974,153 |
| S.S. Ticket | 1,303,728 | 1,311,062 |
| HM01 in bag | 1,481,241 | 1,378,484 |
| Cut in lead moves | 1,492,850 | 1,392,955 |
| Left captain for upper deck | 1,493,821 | 1,394,105 |
| Main deck | 1,497,553 | 1,399,753 |
| Dock | 1,501,091 | 1,405,268 |
| Vermilion | 1,502,684 | 1,406,861 |
| Vermilion Center HP and PP restored | 1,505,439 | 1,410,267 |
| Crossed the tree square | 1,546,329 | 1,474,681 |
| Gym | 1,546,517 | 1,474,842 |
| Beyond the barrier | 1,585,281 | 1,608,669 |
| Leader battle | 1,587,069 | 1,618,864 |
| Thunder Badge | 1,592,708 | 1,623,441 |
| Left gym | 1,593,244 | 1,641,415 |
| Crossed tree again | 1,602,395 | 1,645,175 |
| Underground Path | 1,604,243 | 1,648,553 |
| Returned to Cerulean | 1,606,463 | 1,651,003 |
| Route 9 | 1,607,742 | 1,651,964 |
| Route 10 | 1,648,172 | — |
| Rock Tunnel | 1,696,488 | — |
| Frame limit | 1,750,000 | 1,830,000 |
| Verified commits | 63,224 | 65,928 |
| SELECT polls | 38,376 | 40,065 |
| Release observations | 168 | 175 |

The scorer checks the lead move, actual traversal of (15,18) in Vermilion, gym entry and the earned badge independently. It reads evaluator-side telemetry after the joypad poll. The private actor sees the C.1 OBS_V2c capture and its own recurrent state. All map IDs, coordinates, badge flags, HP, PP and inventory used as labels or milestones stay on the training or evaluation side.

### Matched schedules

These are deterministic regression runs with the same generators and limits as [Wave 2](HAUNTED_WAVE2.md). They include schedules used for training and model selection. They are unsuitable for estimating independent success probabilities.

| Suite | Delivered | Brock | Misty | Wave 2 Misty | Ticket | Cut | Thunder |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Blood, 1.60M frames | 8/10 | 5/10 | 4/10 | 1/10 | 3/10 | 0/10 | 0/10 |
| PyBoy, 1.98M frames | 8/8 | 6/8 | 6/8 | 4/8 | 5/8 | 1/8 | 1/8 |

The long Blood win uses hold18, outside the ten-profile suite and beyond the suite's frame cap. The PyBoy win is also in the eight-profile set. The fast PyBoy sampling interval is four frames, so some marker times differ by up to three frames. The full PyBoy probe is authoritative for timing. The matched Blood runs checked 568,567 commits. The earlier version without the return key reproduced 1/10 Cascade. Four losses left expert 8 active back on Route 3. The learned reset recovered hold5, hold6 and hold20. Hold22 remained stuck later. Hold23 retained its original win. The PyBoy gains came on select and hold7.

### Timing, inputs and bus isolation

The sampler uses seed 61 and scale 0.17. The agent holds its decision for 24 frames. SRAM bank 4 carries state and scratch. The persistent bits occupy the first two disconnected state bytes. Pending writes commit with the action, so interruption can discard the entire update. The inherited ROM0 wrapper reads physical keys, forwards the other held buttons during SELECT, and sets the release feature. The verifier recomputes every hidden byte, expert, logit, action, RNG change and release indication at committed decisions. It checks the human input and the published state during takeovers.

PyBoy measured a mean of 80,866.96 and a peak of **107,661 full M-cycles** from capture to commit. Its active peak was 91,516. It checked 63,264 captures and 2,939,520 register samples. Blood's divider estimate peaked at 98,944 active M-cycles. Only PyBoy measures the full interval. These are measured peaks, with no worst-case guarantee for unseen screens. The build uses 351 of 448 expansion banks and leaves 97 unused.

The [scratch Blood guard](../tools/haunted_neural_rl/guard.py) forces scalar bus access in expansion banks and the fixed trampoline. It traps reads and writes to C000–DFFF, echo RAM through FDFF and DMA sourced from those pages. The verified release executed with **zero trapped game-WRAM reads or writes**. Four deliberately invalid programs prove that direct read, direct write, indirect echo read and indirect write are detected. Normal game execution, including the game's own routines and host telemetry, is outside this policy guard. Early exploratory runs only instrumented the scalar bus. The ledger identifies those records separately. The final runs all used the strengthened build.

## What was learned

The policy combines a frozen 14-expert MT4 prefix with 71 new experts in two directories of 34 and 37. The extension uses supervised event fits, demonstration windows, noisy live reinforcement learning, replay relabeling and ternary quantization-aware training. This was a hybrid training experiment with strong supervision. A blank battery at evaluation does not imply learning the game from scratch.

1. **Visual key fitting.** The earlier nurse projection is replaced in its entirety. Greedy exponential-loss minimization over one-hot capture tokens selected a seven-coordinate prototype and threshold five from HP and PP restoration windows and hard negatives. The first fit with only 15 positives accepted two hits and fired too often. The retained fit included 10,220 neighboring positive screens. A second multiple-instance fit compared nine offsets across three Cut acquisitions to expert 11's pre-Cut observations. It selected offset two and a 20-of-20 key. These coordinates and tokens come from data. No hand-written tile tests, quest script or ROM collision tables are in the new inference path.
2. **Persistent state.** A positive teaching key initializes 16 binary latches. Before that, the existing MT4 channels still use their original decay. After handoff, the new bits never decay. A ternary command vector learned with a straight-through estimator sets, resets or holds each bit. The loss combines action cross-entropy and next-state error. Labels for the eight assignment codes come from supervised trajectory segments. Once the model is compiled, it learns no new weights on the Game Boy.
3. **Associative recall.** This is hard top-one attention, the zero-temperature limit of a modern Hopfield update. The low latch bit partitions the directory. Each expert competes on 40 categorical matches plus six points per equal latch bit. Distinct codes within a directory differ in eight places. A correct code therefore gets a 48-point advantage even before screen matching. Within the winning expert, 64 stored keys compete over 70 features selected for variation inside that neighborhood. Farthest-first vector quantization and hard negative replay fit the prototypes. Ties choose the earliest row. The two learned cross-directory writes have an additional fitted confirmation feature drawn from all 138 inputs.
4. **Neural readout.** Each retrieved value is a 24-dimensional ternary embedding. Its expert computes a ternary 24 by 32 projection, thresholds at zero, then applies a ternary 32 by 8 action projection at gain three. SM83 executes the sums and signed logits. Every decision uses the cartridge’s own network and sampler. The [linker](../tools/haunted_neural_rl/link.py) checks captured-input bounds, dimensions, signed trits and valid gate destinations. Unused MT4 projection slots pay for the entry and recovery checks while retaining the earlier poll phase.
5. **Consolidation.** Freeze whole groups of weights and keys while learning later groups. Protect previously visited successful rows when fitting isolated new values by integer coordinate descent. Cross-directory writes can still fire at the wrong time. The failed victory transfer below is an example. The recovery key compares the most repeated screens after a hold5 whiteout with earlier successful visits and protected runs. The difference between the two recurrent state modes selected a single stale MT4 cell to clear on recall.

## Real GB10 experience and failure analysis

The Blood C.1 environment supplies fresh transitions and stochastic human controls on CUDA. The privileged critic fits discounted first-arrival values with discount 0.995 over modal **observed** state-action outcomes. Demonstration transitions establish warps. Live movement samples fill in local alternatives. It does not read collision data from the ROM. Gym interaction supervision includes stationary A presses followed by visual changes. Training also uses manually chosen demonstration windows, action distributions for menus, explicit context targets and corrections on failed trajectories. The released model is a neural policy trained with those labels, a fitted critic and return-selected combat policies.

The first dock objective left disconnected states. Splitting the goal and aggregating failed bag visits got the agent to Vermilion. Equal-distance latch codes repaired the tree transition. Retraining the switch search caused an earlier regression, so consolidation kept the first 22 extension experts from `binary` and only later groups from `bag2`. The live actor then supplied combat and inventory failures. The elite404 candidate distilled the top three paired returns into experts 42, 43, 44 and 46. A second correction learned to dismiss the Blood battle menu while excluding every used row of the successful PyBoy trajectory.

The next directory learned the return crossing, the Underground Path and Route 9. A hold18 victory loop needed one more write. It worked on both cold boots, but on the archive it changed context as early as step 27,390. We fit a confirmation key for each of the two writes using two native successes and ten early false matches. Both cold-boot decision arrays were identical before and after confirmation. The extra test recovered the GPU performance below.

| Gym experiment | Clean | Sticky | Sabotage | Total out of 648 |
| --- | ---: | ---: | ---: | ---: |
| Live parameter exploration, `fight` | 32 | 29 | 27 | 88 |
| Distilled combat before exit training, `combat` | 50 | 56 | 45 | 151 |
| Exit write without confirmation, `victory_control` | 0 | 1 | 4 | 5 |
| Release with confirmation, `confirm_combat` | 50 | 56 | 45 | 151 |

These paired C.1 runs start at archive indices 28621, 28684 and 28720. Each uses 72 trials per start per profile, seed 5471 and horizon 570. They evaluate the gym segment. The final result varies by start, with 63, 79 and 9 wins out of 216 each. Gains on these replay anchors do not establish generalization to other teams or positions. A separate nine-start sweep at seed 5270 and horizon 600 improved from 0 to 17 wins at 28621 out of 72. It observed a return to town from the clinic on 72/72, gym entry from the pre-tree position on 10/72, and gym entry from just after cutting on 72/72.

## Ablations and remaining failures

The [counterfactual harness](../tools/haunted_neural_rl/ablate.py) injects captured observations and private state at the encoder boundary only in an isolated microbenchmark. The normal gameplay verifier never injects either. The independent NumPy implementation, PyTorch CPU, CUDA and the linked SM83 agreed exactly on eight signed logits, expert ID and 128 state bytes for all 47 cases with each of two builds. The actions below are greedy choices. Gameplay uses the stochastic integer sampler.

| Intervention | Control | Learned policy |
| --- | --- | --- |
| Same cabin observation after the move reward | Erased bits route to expert 11 and Up | Expert 20 chooses Down. The preceding acquisition observation chose B and latched the new context. |
| Same two Center views | Pre-heal state chooses A and Up | Post-heal state chooses Down on both |
| Late depleted-move views | Neutralizing the last coarse key routes to expert 76 and chooses A on all four | Expert 84 chooses Down on 4/4 empty and A on all 12 edited nonempty controls |
| Held-out Route 3 return | Retaining the stale state routes to expert 8 | Learned reset recovers expert 0 on the next screen |
| Wrong and right victory prompts | The first-hop winners coincide | The learned confirmation holds the two early states and transfers the two positive states |

The cabin experiment also ran live on the GPU. Both arms replay the same native move-acquisition observation to produce the same initial state. The control then erases just its two latch bytes. Future writes remain enabled. The C.1 worlds start on archived post-Cut snapshots 26440 and 26459. With 24 trials at each start under each of three noise profiles, seed 5270 and 300 decisions, **1/144** erased versus **144/144** intact trajectories reached the next deck. Only 40 intact lanes reached the main deck in that short interval. The longer nine-start evaluation reached town from these two starts on 29/144 lanes within 600 decisions.

A second paired CUDA test used the earlier `late` checkpoint, with the same clinic contexts as the release. It started at 26780 with 176 trials per profile, seed 859 and 160 decisions. Both arms healed 528/528. Freezing state writes led to **0/528** full heals followed by a town visit. With writes enabled the result was **528/528**. The two release cold boots also gained both HP and PP and departed.

The PP specialist learned the two informative capture coordinates from 921 nonempty observations. It inferred zero units from nonempty multiples of ten and zero tens from single digits. The four historical empty observations were held out of feature calibration. Product-code supervision supplies the switch label. The previous early-game specialist already classifies these probes correctly. The measured gain is in the new late context. At PyBoy frame 1,701,108 the agent chose Down at zero Cut PP with 10 Bide PP. Bide fell to 9 and 8 at frames 1,701,186 and 1,702,231. The agent still stalled in a wild battle at Rock Tunnel (15,5), level 38, HP 86/119. Blood ended on Route 9 at (14,15), level 37, HP 48/118. Beads bd-beyl tracks both failures and the route to Erika.

## Reproduction and audit

The [experiment ledger](../tools/haunted_neural_rl/experiments.jsonl) contains the fits, policy failures, population trials, continuations, cold boots and paired tests. The labels `final` and `victory` refer to earlier checkpoints. The release cold boots are `confirmP_hold22` and `confirmB_hold18`. The matched release suites use `confirmedP_` and `confirmed_`. The records marked `saved_pyboy_continuation` start from saved states for fast selection. Only the separate power-on rows substantiate the cold-boot results. `binaryB_hold18` exposed an evaluation slice error which hid delivery from the scorer. The fixed evaluator restricts the early scorer to its original memory span.

All 52 CUDA jobs used advisory exclusive locks on `/tmp/t3-gb10-gpu.lock` inside Python. Each slice synchronizes before unlock and yields. GPU initialization is timed too. Maximum measured hold was **0.894 seconds** across the run. The three-second ceiling is checked after synchronization, so an unusually slow operation would fail the run and be logged. Compilation, native evaluation, linking and offline work ran outside the lock with GPU visibility disabled. The ledger includes 3,624,384 CUDA environment transitions including smoke tests. CUDA rollout SPS uses elapsed leased rollout time, excluding queuing and initial setup. Training SPS counts row updates, or gate updates for isolated transfers. CPU evaluation SPS counts decisions per wall second. A null GPU hold denotes a CPU-only record.

| GPU job | Environment steps/s | Peak hold in seconds |
| --- | ---: | ---: |
| `fight` | 8,233 | 0.327 |
| `confirm_combat` | 7,986 | 0.728 |
| `confirmed_live` | 7,455 | 0.370 |
| `cabin_erase` | 1,949 | 0.416 |
| `cabin_retain` | 2,735 | 0.442 |
| `center` | 8,857 | 0.322 |
| `retained` | 8,498 | 0.310 |

The CUDA wheel emitted a warning about SM 12.1 being above its reported 12.0 maximum. The Blood library compiled for sm_121. The real GPU jobs completed and the locked parity test passed.

### Build the guarded verifier and rerun

Use the environment from the build section. The script builds the C.1 shared library and the instrumented Blood CLI in a temporary copy. It needs the Blood toolchain, CUDA toolkit and the repository's uv environment.

```bash
bash tools/haunted_neural_rl/build.sh --rebuild
uv run --frozen python -m tools.haunted_neural_rl.native confirmP --backend pyboy --profiles hold22 --frames 1750000
uv run --frozen python -m tools.haunted_neural_rl.native confirmB --backend blood --profiles hold18 --frames 1830000
uv run --frozen python -m tools.haunted_neural_rl.native confirmed --backend blood --profiles hold19 hold24 hold20 hold17 hold25 hold22 hold5 hold21 hold23 hold6 --frames 1600000 --jobs 5
uv run --frozen python -m tools.haunted_neural_rl.native confirmedP --backend pyboy --profiles clean select hold18 hold6 hold21 hold22 hold7 hold25 --frames 1980000 --jobs 5 --fast
uv run --frozen python -m tools.haunted_neural_rl.evidence confirmP_hold22 confirmB_hold18
uv run --frozen python -m tools.haunted_neural_rl.ablate
uv run --frozen pytest -q tests/test_haunted_neural_rl.py tests/test_haunted_wave2.py tests/test_haunted_rl.py -k 'not cuda'
uv run --frozen ruff check tools/haunted_neural_rl tests/test_haunted_neural_rl.py
uv run --frozen pyright tools/haunted_neural_rl tests/test_haunted_neural_rl.py
env -u CUDA_VISIBLE_DEVICES .venv/bin/python -m pytest -q -s tests/test_haunted_neural_rl.py -k cuda
```

The tests include the release digest, both patch round trips, boot initialization, hold and release, deliberate bus faults, ternary and latch invariants, native and tensor interventions, evidence checks and a live C.1 smoke run. There were 46 passing CPU cases and one passing locked GPU case. The other suites' CUDA cases were excluded.

### Replay the training experiments

Training and archive-based evaluation need local data beyond the deployed weights. Set `WAVE1_DATA` to the directory containing the read-only `haunted_h3` snapshot arrays, and `W2` to the Wave 2 working data directory containing `hist.npz` and the calibration recordings. The large arrays and exploratory rollouts stay outside Git. The release has no runtime dependency on them. The following commands use the internal cooperative lease, so run them directly.

```bash
env -u CUDA_VISIBLE_DEVICES .venv/bin/python -m tools.haunted_neural_rl.gpu check_combat --policy release --starts 28621 28684 28720 --trials 72 --horizon 570 --seed 5471
env -u CUDA_VISIBLE_DEVICES .venv/bin/python -m tools.haunted_neural_rl.gpu check_live --policy release --starts 26440 26459 26505 26780 26854 27057 27131 27410 28621 --trials 24 --horizon 600 --seed 5270
for mode in erase retain; do
  env -u CUDA_VISIBLE_DEVICES .venv/bin/python -m tools.haunted_neural_rl.gpu "check_cabin_$mode" --cabin "$mode" --starts 26440 26459 --trials 24 --horizon 300 --seed 5270
done
```

The run names below identify local caches in `target/neural`. The training modules evolved during the experiments. Rebuilding the byte-exact release from the shipped checkpoint is independent of regenerating those intermediate models. Repeating the historical fits requires the corresponding cached intermediate trajectories and checkpoints.

- [fit.py](../tools/haunted_neural_rl/fit.py) and [return_key.py](../tools/haunted_neural_rl/return_key.py) produce the two stages of the prefix calibration. These commands update the checkpoint directory. Preserve the release files before retraining.
- [gpu.py](../tools/haunted_neural_rl/gpu.py) collects the `explore`, `live1`, `gymset`, `fight` and `route9` data. [critic.py](../tools/haunted_neural_rl/critic.py), [train.py](../tools/haunted_neural_rl/train.py) and [east.py](../tools/haunted_neural_rl/east.py) fit the core and extended directories. The ledger records the archive intervals, seeds and sample counts.
- [consolidate.py](../tools/haunted_neural_rl/consolidate.py) selects paired returns and distills the action distribution. [replay.py](../tools/haunted_neural_rl/replay.py), [transfer.py](../tools/haunted_neural_rl/transfer.py), [relabel.py](../tools/haunted_neural_rl/relabel.py) and [adapt.py](../tools/haunted_neural_rl/adapt.py) aggregate failures with protected prefixes. [pp.py](../tools/haunted_neural_rl/pp.py) fits the late PP specialist. The final [confirmation fit](../tools/haunted_neural_rl/confirm.py) consumes `victory.npz`, both victory recordings and the archive to create `confirm1.npz`.
