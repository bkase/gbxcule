# Wave 2 haunted cartridge through HM01 Cut

The [release checkpoint](../tools/haunted_wave2/checkpoint/manifest.json) earned **Boulder and Cascade, received HM01 and taught Cut** from a blank cartridge in both PyBoy and Blood CPU. The captain's cabin is the last verified location. Teaching Cut and using it on the tree are separate milestones. The cartridge still needs to leave the ship, cut the tree, solve the gym and defeat Surge. There is no power-on evidence for badges three through five or for Rock Tunnel.

The result is schedule dependent. In the matched Wave 1 batches, PyBoy earned Cascade on **4 of 8** schedules, unchanged from North2. Blood earned Cascade on **1 of 10**, down from 3 of 10. The strongest verified Blood schedule, hold18, was outside that batch. These are deterministic regressions, not independent random trials.

## Cold-boot evidence

Every native run starts at power-on with SRAM filled with FF. Neither emulator loads a save, a snapshot or a demonstration. The only external control is a predetermined sequence of physical inputs. Both hold schedules interrupt the ghost with the original sabotage windows, followed by SELECT alone for 120 frames and SELECT plus Right for 120 frames every 10,700 frames from frame 45,000. The cartridge masks SELECT, forwards Right, freezes the ghost and marks the first observation after release.

| First verified decision at the event | PyBoy hold22 | Blood CPU hold18 |
| --- | ---: | ---: |
| Pewter Center HP and PP restored together | 96,600 | 96,410 |
| Boulder Badge | 133,804 | 142,280 |
| Cerulean Center HP and PP restored together | 460,089 | 404,998 |
| Cascade Badge | 962,405 | 974,153 |
| Route 24 | 1,249,592 | 1,253,687 |
| Route 25 | 1,273,609 | 1,277,851 |
| Bill's house | 1,300,508 | 1,307,512 |
| S.S. Ticket in bag | 1,303,728 | 1,311,062 |
| Burgled house | 1,325,680 | 1,331,702 |
| TM28 Dig after the Rocket | 1,332,790 | 1,336,014 |
| Route 5 | 1,335,272 | 1,337,927 |
| Underground Path | 1,336,501 | 1,340,317 |
| Route 6 | 1,337,733 | 1,342,528 |
| Vermilion City | 1,439,940 | 1,352,038 |
| S.S. Anne 1F | 1,449,076 | 1,363,529 |
| S.S. Anne 2F | 1,452,909 | 1,365,354 |
| Rival battle on 2F | 1,455,648 | 1,368,154 |
| Captain's cabin | 1,461,033 | 1,375,323 |
| HM01 in bag | 1,481,241 | 1,378,484 |
| Cut in lead's moves | **1,492,850** | **1,392,955** |

The [PyBoy trace](../tools/haunted_wave2/traces/poweron_cutP_hold22.npz) covers 1,990,000 frames, 73,111 verified decisions, 43,652 SELECT polls and 190 release observations. The [Blood trace](../tools/haunted_wave2/traces/poweron_cutB_hold18.npz) covers 1,630,000 frames, 59,210 verified decisions, 35,741 SELECT polls and 157 release observations. The PyBoy shift-18 run also learned Cut at frame 1,896,993. The clean PyBoy run reached Route 24. The Blood select run earned Cascade but never received the ticket.

The verifier recomputes the integer logits, expert, private state, action, RNG and takeover behavior at each commit. The PyBoy probe additionally checks captured hardware observations and register preservation. The hold22 run checked 73,155 captures and 3,235,793 register samples. Its full capture-to-commit cost averaged **77,673.02 M-cycles** and peaked at **107,661**. That is the largest measured full cost across all three verified release PyBoy profiles. The Blood hold18 DIV estimate peaked at 98,944 active M-cycles. Blood does not measure the full interval. These are observed peaks, with no exhaustive upper bound for unseen inputs.

The matched batches measure progression separately from instruction-by-instruction verification. Fast PyBoy samples committed decisions every four frames, so its event timestamps can be up to three frames later than the probe. Item acquisition checks a live bag slot. The move check requires move ID 15 in the lead's move list. The badge byte 3 has two bits set.

## What changed

- The actor receives 138 bytes of OBS_V2c. Visible tile and sprite samples, display registers, the previous action and the release flag drive a ternary encoder, 128 private MT4 cells, a sparse router and one selected expert. The ROM contains no game-memory reader in the policy, no coordinates, story counters, action tape or replay cursor. Training, scoring and the verifier can inspect game memory. Their results never feed back into a native run.
- The asymmetric critic computes first-arrival values over observed state-action transitions, using empirical collision costs and collapsing transient warp coordinates. The training set combines the 91,232-decision archive's early game, the Wave 1 recordings, new Blood CUDA exploration, paired noisy rollouts and native failures. Offline fitted values, contextual action returns, imitation and iterative DAgger relabeling supervise the student. The last rounds use hard ternary CPU updates restricted to the affected expert. There is no online weight update on the cartridge.
- A fitted five-tile nurse confirmation cue sets a signed memory value. The battle menu resets it. This lets the same city and Center screens suggest different actions before and after treatment. The cue separated all 860 positive calibration screens from 86,334 negative examples. Actual HP and PP increases at constant maximum HP are checked independently during scoring. All five fully verified release runs restored both at Pewter and Cerulean.
- Expert 12 distinguishes an empty PP box from a nonzero multiple of ten. The four old North2 terminal screens choose Down greedily, and changing only the tens glyph to 1, 2 or 3 restores the attack. Expert 13 learns when to flee. The sampled policy can still try a depleted move. PyBoy hold22 chose Down on 6 of 6 empty observations and Blood hold18 on 4 of 5. The longer PyBoy shift-18 recovery chose Down on 838 of 858 and eventually boarded. There is no guarantee against cycling when every damaging move is spent.
- The Moon critic initially failed to connect a transient warp. Correcting it raised label coverage from 0 to 99.52%. The port critic excludes later, post-Cut shortcuts. After boarding, the ship cue can saturate the no-op channel. Training an eighth residual with replayed visual memory raised first-deck top-action agreement from 1 of 34 to 31 of 34 on the demonstration. The final inventory fit uses successful menu screens and stalled native screens. Missing cursor rows cause ambiguity. Both successful hold runs also taught Bide and Dig.
- The release has one block, width 128, hidden width 160 and **14 experts**. A local linker skips zero residuals, specializes copies and materializes only the required normalized columns while preserving the complete RMS sum. Fixed code slots isolate updates to the two late experts from earlier polling times. It uses **65 of 448 expansion banks**, leaving 383. The original Wave 1 linker and observation specification are unchanged.

## Live GPU evaluation

The [release swarm](../tools/haunted_wave2/traces/swarm_trace_cutLive.npz) samples 64 lanes every four steps. The full evaluation ran 14 anchors × 3 profiles × 16 lanes × 1,040 decisions, or **698,880 machine steps at 7,774.75 SPS**. These conditional trials initialize machines at archive boundaries and recover actor memory by replaying only screen observations. The sampling seeds start at 44,791. Sticky repeats the last action with probability 0.15. Sabotage adds 10–45 step physical takeovers with 100–300 step gaps, including SELECT. The run logged 66,241 sticky actions, 25,886 human steps and 12,716 SELECT steps.

| Start index and measured result | Clean | Sticky | Sabotage |
| --- | ---: | ---: | ---: |
| 12069, Cascade after arrival | 3/16 | 0/16 | 1/16 |
| 12766, Cascade from the fight | 11/16 | 12/16 | 12/16 |
| 13263, Cerulean HP and PP restored | 15/16 | 16/16 | 14/16 |
| 21071, S.S. Ticket acquired | 16/16 | 16/16 | 16/16 |
| 24117, S.S. Anne boarded | 16/16 | 16/16 | 15/16 |
| 24606, reached 2F | 16/16 | 16/16 | 16/16 |
| 24606, reached captain in horizon | 0/16 | 0/16 | 0/16 |
| 25780, HM01 acquired | 13/16 | 15/16 | 15/16 |
| 25897, Cut learned after HM01 | 2/16 | 3/16 | 3/16 |
| 28621, Thunder Badge | 1/16 | 1/16 | 1/16 |

The [48 Vermilion Gym lanes](../tools/haunted_wave2/traces/anchor_cutLive_28621.npz) include all three of the release's anchor-only Thunder wins. The regular 64-lane sample missed these lanes. This additional extraction uses the same stored GPU observations, controls, post-step metrics and four-step interval. The dense cache did not retain damage, so the extra trace omits that field. Regenerate it with `uv run python -m tools.haunted_wave2.anchor cutLive 28621` after the evaluation.

The earlier 15-expert river experiment earned Thunder from the gym anchor on 17/18, 17/18 and 15/18 lanes. That policy failed to progress reliably from power-on. Its [separate trace](../tools/haunted_wave2/traces/swarm_trace_riverLive.npz) is useful for visualizing the later curriculum only.

**Shared GPU exception.** GPU jobs used the inherited flock and cooperative yields. Two measured holds exceeded three seconds during host contention. Ridge evaluation peaked at 3.392 s and port training at 9.522 s. Subsequent fitting switched to CPU. The release GPU evaluation used a 0.2 s yield threshold and measured a 0.386 s maximum hold. Two aborted cave preparations also charged offline CPU time to the lease timer on exception. Those failed in the unlocked CPU phase.

## Remaining failures

The retained checkpoint is item4000. On both long hold runs the actor repeatedly revisited the captain and the bag after learning Cut. A follow-up projection kept the Center response and detected the teaching prompt, but that prompt also appeared for Bide. The shore experiments still taught Cut on PyBoy while the Blood rival battle regressed. Stronger cancellation in jetty prevented teaching on both backends. Beads issue bd-3tjo tracks the return trip, tree and gym.

The PyBoy 10, 11, 17, 18 and 30 shift regressions all delivered by frame 32,196, closing the original Pallet regression bd-swna. The four archived PP stalls and the long journeys beyond Route 25 cover bd-2lzb. Blood shift 17 can still miss the early transition (bd-1ldt). In the matched Blood runs, hold5, hold6, hold20 and hold22 reached the gym but later stalled on Route 3 after whiteouts (bd-4owp). The release improves depth on particular schedules without an overall Cascade consistency gain.

## Reproduction

Use the clean US Red image in the worktree, the repository's uv environment and the Blood toolchain. Build outside the GPU lock. Building the cartridge and running the native tests do not require any archive data.

```bash
export PATH="$HOME/.blood/bin:$HOME/.local/bin:/usr/local/cuda/bin:$PATH"
uv sync --frozen
bash tools/haunted_wave2/build.sh
uv run python -m tools.haunted_wave2.native release --compile-only --patches
uv run python -m tools.haunted_wave2.native cutP --verify --profiles hold22 18 clean --jobs 3 --frames 1990000
uv run python -m tools.haunted_wave2.native cutB --verify --backend blood --profiles hold18 select --jobs 2 --frames 1630000
uv run python -m tools.haunted_wave2.native matchP --profiles clean select hold18 hold6 hold21 hold22 hold7 hold25 --frames 1980000 --jobs 4
uv run python -m tools.haunted_wave2.native matchB --backend blood --profiles hold19 hold24 hold20 hold17 hold25 hold22 hold5 hold21 hold23 hold6 --frames 1600000 --jobs 4
uv run python -m tools.haunted_wave2.native regression --profiles 10 11 17 18 30 --frames 100000
```

The output is `target/haunted_wave2_red.gb` with sibling BPS and IPS patches. Both patch decoders reproduce the exact 8 MiB ROM, SHA-256 `4f673e60928fd0e93ed91d49731ab675b4cc0d7e3af736ee0bad7909ebaad5c0`. Only the compact weights and traces are versioned. Run names identify files in `target/haunted_wave2_work`. The runner appends local metrics to `ledger.jsonl`. The published ledger also annotates failures and outcomes.

For GPU evaluation, set `WAVE1_DATA` to a target directory containing the Wave 1 `haunted_h3` replay arrays. Training additionally uses the Wave 1 `haunted_experiments` cache, the calibration recordings named in the modules and intermediate checkpoints. Those large machine states and training caches are local inputs. To regenerate the screen history and run the exact release evaluation with the prebuilt CUDA library, use the following commands.

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
uv run python - <<'PY'
import numpy as np
from tools.haunted_scaling import forks
from tools.haunted_wave1.critic import history
from tools.haunted_wave2 import ROOT, SOURCE
forks.OUT = SOURCE / "haunted_h3"
ROOT.mkdir(parents=True, exist_ok=True)
x, s, a, g = history(4)
np.savez(ROOT / "hist.npz", x=x, s=s, a=a, g=g)
PY
flock --no-fork /tmp/t3-gb10-gpu.lock .venv/bin/python -m tools.haunted_wave2.gpu eval cutLive --starts 1762 4559 9189 12069 12766 13263 17722 21071 21362 24117 24606 25780 25897 28621 --trials 16 --horizon 1040 --seed 44791
GBXCULE_SKIP_WARP_WARMUP=1 uv run pytest -q tests/test_haunted_wave2.py tests/test_haunted_rl.py -k 'not cuda'
flock --no-fork /tmp/t3-gb10-gpu.lock .venv/bin/python -m tools.haunted_wave2.gpu test
uv run ruff check tools/haunted_wave2 tests/test_haunted_wave2.py
uv run pyright tools/haunted_wave2 tests/test_haunted_wave2.py
```

The last two CPU fits were repeated with one BLAS and OpenMP thread. Both intermediate checkpoints and the final manifest and tensors matched byte for byte. The commands below start from the cached portt and laket models, their PyTorch weights, port and lake data, hist.npz and the harborB, deck and cabin recordings listed in the ledger. They show the last fitting stages only. A clean checkout can build the released cartridge directly from the committed tensors.

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
uv run python - <<'PY'
from tools.haunted_wave2.recover import calibrate
from tools.haunted_wave2.ship import train
calibrate("repeatDeck", 1400, 0.12)
train("repeatItem", "repeatDeck1400", 4000,
      ["deckP_hold22", "deckB_hold18"], ["cabinP_hold22", "cabinB_hold18"])
PY
diff -qr tools/haunted_wave2/checkpoint target/haunted_wave2_work/repeatItem4000
```

Power-on NPZ files contain one row per committed decision and a separate frame-indexed physical input vector. The release files also include lead HP, PP and moves for verifying restoration and teaching. The highP and highB traces are earlier Ridge controls and carry a different ROM digest. Swarm NPZ files are step by sampled lane with the original lane IDs. A value of −1 for the expert denotes human control. The release ledger gives the start order and trial count for interpreting lane IDs.

## Native schedules for the release

Each entry is the first observed decision frame for that event. The final column counts release observations. The two matched batches use the original Wave 1 limits and input generators. A dash means the event was absent before the limit. The five regression checks end at 100,000 frames.

| Run | Profile | Delivery | Boulder | Cascade | HP + PP | Ticket | Ship | HM01 | Cut | Releases |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| cutP | hold22 | 29,756 | 133,804 | 962,405 | 460,089 | 1,303,728 | 1,449,076 | 1,481,241 | 1,492,850 | 190 |
| cutP | 18 | 28,395 | 132,188 | 949,618 | 309,521 | 1,277,597 | 1,845,579 | 1,895,574 | 1,896,993 | 8 |
| cutP | clean | 29,262 | 142,756 | 855,609 | 338,394 | — | — | — | — | 0 |
| cutB | hold18 | 30,563 | 142,280 | 974,153 | 404,998 | 1,311,062 | 1,363,529 | 1,378,484 | 1,392,955 | 157 |
| cutB | select | 28,541 | 118,242 | 1,084,124 | 474,832 | — | — | — | — | 158 |
| matchP | clean | 29,264 | 142,756 | 855,612 | 338,396 | — | — | — | — | 0 |
| matchP | select | 427,668 | 532,148 | — | — | — | — | — | — | 191 |
| matchP | hold18 | 28,396 | 147,968 | 1,229,456 | 879,356 | 1,533,460 | — | — | — | 189 |
| matchP | hold6 | 29,508 | — | — | — | — | — | — | — | 189 |
| matchP | hold21 | 182,916 | — | — | — | — | — | — | — | 189 |
| matchP | hold22 | 29,756 | 133,804 | 962,408 | 460,092 | 1,303,728 | 1,449,052 | 1,481,244 | 1,492,852 | 189 |
| matchP | hold7 | 30,308 | 140,748 | — | — | — | — | — | — | 189 |
| matchP | hold25 | 28,324 | 140,092 | 1,018,296 | 448,720 | 1,325,560 | — | — | — | 189 |
| matchB | hold19 | 32,008 | — | — | — | — | — | — | — | 154 |
| matchB | hold24 | 30,881 | — | — | — | — | — | — | — | 154 |
| matchB | hold20 | 31,128 | 138,158 | — | — | — | — | — | — | 154 |
| matchB | hold17 | — | — | — | — | — | — | — | — | 154 |
| matchB | hold25 | 26,850 | — | — | — | — | — | — | — | 154 |
| matchB | hold22 | 33,681 | 143,274 | — | — | — | — | — | — | 154 |
| matchB | hold5 | 28,266 | 124,658 | — | — | — | — | — | — | 154 |
| matchB | hold21 | — | — | — | — | — | — | — | — | 154 |
| matchB | hold23 | 28,292 | 150,214 | 1,299,938 | 870,565 | 1,554,623 | — | — | — | 154 |
| matchB | hold6 | 28,370 | 139,942 | — | — | — | — | — | — | 154 |
| regression | 10 | 29,520 | — | — | — | — | — | — | — | 8 |
| regression | 11 | 32,196 | — | — | — | — | — | — | — | 8 |
| regression | 17 | 31,120 | — | — | — | — | — | — | — | 8 |
| regression | 18 | 28,396 | — | — | — | — | — | — | — | 8 |
| regression | 30 | 28,804 | — | — | — | — | — | — | — | 8 |

## Experiment ledger

All 131 entries are also in [experiments.jsonl](../tools/haunted_wave2/experiments.jsonl). GPU results give counts in clean / sticky / sabotage order for a common lane count per group. The anchor indices for Cascade, Ticket, HM01 and Thunder are 12766, 21071, 25780 and 28621 respectively. A dash means that the trial did not instrument the quantity or that the metric does not apply. Every native record includes per-profile frame marks.

SPS counts sampled examples per second for fits, live machine steps per second of active GPU time for rollouts, and aggregate committed decisions per wall second for native batches. The JSON preserves unrounded measurements. The cycle column uses the measured peak full cost where available. A D suffix marks a DIV-based peak estimate of active work only. The two earliest prototypes only logged DIV means, marked M. Bank counts are additional 16 KiB banks. Counts from cue fitting describe the fit pool. They do not measure generalization.

| Run | Method | SPS | Banks | M-cycles | Hypothesis | Result |
| --- | --- | ---: | ---: | ---: | --- | --- |
| survey | walk | 37,451.72 | — | — | Explore off-policy transitions through four badges | 516,096 transitions. 51,466 actions repeated. |
| visual | fit | — | — | — | Separate reward dialogues from early and off-policy observations | 13 candidate separators. Indices and margins in the ledger. |
| visual2 | fit | — | — | — | Separate reward dialogues from early and off-policy observations | 13 candidate separators. Indices and margins in the ledger. |
| dawn | train | 391,990.16 | — | — | Calibrate the first three experts on sampled Wave 1 predictions | 2,600 updates. Final sampled label match 97.4% to 98.2%. |
| dawn1 | pyboy | 3,679.00 | 37 | 71,523 M | Check the first three compressed stages at power-on | 8 runs, 5 deliveries, 0 Boulder, 0 Cascade, 0 Cerulean HP + PP restores, 0 tickets, 0 boardings, 0 HM01, 0 Cut. |
| examples | critic | — | — | — | Reuse observed actions after stochastic detours and learn the return from healing | 368,749 observed edges. 195 collision penalties. |
| river | train | 1,784,090.96 | — | — | Train all 15 candidate experts on asymmetric action targets | 3,400 updates. Final sampled label match 82.0% to 100.0%. |
| river1 | pyboy | 4,797.00 | 57 | 76,628 M | Check a full replacement of North2 with the new 15-way policy | 10 runs, 3 deliveries, 0 Boulder, 0 Cascade, 0 Cerulean HP + PP restores, 0 tickets, 0 boardings, 0 HM01, 0 Cut. |
| riverLive | eval | 13,439.56 | — | — | Measure integer recovery under stickiness and takeover | 1,347,840 steps, 18 per group. Cascade 5/4/2, Ticket —, HM01 —, Thunder 17/17/15. |
| delta | pyboy | 4,301.97 | 57 | 90,240 D | Repair the early latches with native false positives | 9 runs, 5 deliveries, 0 Boulder, 0 Cascade, 0 Cerulean HP + PP restores, 0 tickets, 0 boardings, 0 HM01, 0 Cut. |
| ford | train | 816,707.51 | — | — | Refit the first six stages using mentor labels | 4,350 updates. Final sampled label match 93.0% to 100.0%. |
| ford1 | combine | — | — | — | Retain successful earlier experts while updating the downstream policy | Assembled a candidate for the following boot comparison. |
| f1 | pyboy | 4,049.47 | 58 | 87,808 D | Measure the six-bank mentor transfer under the new router | 10 runs, 8 deliveries, 1 Boulder, 0 Cascade, 0 Cerulean HP + PP restores, 0 tickets, 0 boardings, 0 HM01, 0 Cut. |
| basefast | pyboy | 3,573.76 | 41 | 119,360 D | Control with the North2 weights and the same sample harness | 10 runs, 10 deliveries, 9 Boulder, 0 Cascade, 0 Cerulean HP + PP restores, 0 tickets, 0 boardings, 0 HM01, 0 Cut. |
| bridge | combine | — | — | — | Retain native early activations with cancellation of inactive cues | Assembled a candidate for the following boot comparison. |
| b1 | pyboy | 3,412.20 | 66 | 102,144 D | Preserve native early activations with inverse cue projections | 10 runs, 9 deliveries, 0 Boulder, 0 Cascade, 0 Cerulean HP + PP restores, 0 tickets, 0 boardings, 0 HM01, 0 Cut. |
| b2 | pyboy | 3,796.31 | 66 | 111,552 D | Swap the early and late Cerulean tie priorities and restore OAM | 6 runs, 5 deliveries, 1 Boulder, 0 Cascade, 0 Cerulean HP + PP restores, 0 tickets, 0 boardings, 0 HM01, 0 Cut. |
| b3 | pyboy | 4,354.85 | 66 | 111,552 D | Restore original healing and badge separators and embeddings | 6 runs, 6 deliveries, 2 Boulder, 0 Cascade, 0 Cerulean HP + PP restores, 0 tickets, 0 boardings, 0 HM01, 0 Cut. |
| b4 | pyboy | 4,307.03 | 66 | 114,752 D | Reduce interference from inactive new action channels | 6 runs, 6 deliveries, 5 Boulder, 0 Cascade, 0 Cerulean HP + PP restores, 0 tickets, 0 boardings, 0 HM01, 0 Cut. |
| b5 | pyboy | 4,259.98 | 66 | 116,800 D | Calibrate the healing scale and the tens projection | 6 runs, 6 deliveries, 4 Boulder, 0 Cascade, 0 Cerulean HP + PP restores, 0 tickets, 0 boardings, 0 HM01, 0 Cut. |
| lake | critic | — | — | — | Reuse observed actions after stochastic detours and learn the return from healing | 612,184 observed edges. 1,556 collision penalties. |
| clock5 | pyboy | 521.41 | 66 | 127,982 | Count full capture through commit work on bridge5 | Reached delivery. |
| laket | train | 907,313.60 | — | — | Jointly fit seven stages while retaining the early policies | 4,200 updates. Final sampled label match 86.2% to 98.4%. |
| laken | pyboy | 5,057.45 | 53 | 112,704 D | Check seven new specialists against long cave encounters | 7 runs, 7 deliveries, 4 Boulder, 0 Cascade, 0 Cerulean HP + PP restores, 0 tickets, 0 boardings, 0 HM01, 0 Cut. |
| p1 | pyboy | 3,722.16 | 53 | 104,064 D | Restore the old cave expert at native timing | 9 runs, 9 deliveries, 6 Boulder, 0 Cascade, 0 Cerulean HP + PP restores, 0 tickets, 0 boardings, 0 HM01, 0 Cut. |
| lakeLive | eval | 10,877.11 | — | — | Measure integer recovery under stickiness and takeover | 1,128,960 steps, 16 per group. Cascade 9/13/7, Ticket 9/13/13, HM01 16/16/16, Thunder —. |
| p2 | pyboy | 6,480.23 | 54 | 114,752 D | Try the first route and menu recalibration before PP specialization | 10 runs, 10 deliveries, 7 Boulder, 0 Cascade, 0 Cerulean HP + PP restores, 0 tickets, 0 boardings, 0 HM01, 0 Cut. |
| pulse | specialist | — | — | — | Separate a learned PP-box detector from progression and fit the tens and units together | 180,000 specialist training examples. |
| pulset | train | 141,526.13 | — | — | Teach all four cursors to leave a depleted move and use a live move | 2,600 updates. Final sampled label match 99.2% to 99.2%. |
| p3 | pyboy | 5,449.69 | 56 | 109,312 D | Use a dedicated PP expert and separate digit embeddings | 10 runs, 10 deliveries, 7 Boulder, 0 Cascade, 0 Cerulean HP + PP restores, 0 tickets, 0 boardings, 0 HM01, 0 Cut. |
| escape | specialist | — | — | — | Conserve PP on frequent wild encounters with a non-absorbing probability of fighting | 11,564 specialist training examples. |
| escapet | train | 132,873.10 | — | — | Learn the expected value of Fight versus Run from encounters | 2,200 updates. Final sampled label match 84.6% to 84.6%. |
| pulseLive | eval | 8,363.29 | — | — | Measure integer recovery under stickiness and takeover | 689,472 steps, 12 per group. Cascade 8/9/8, Ticket 6/10/9, HM01 12/12/12, Thunder —. |
| slim | pyboy | 830.17 | 58 | 108,429 | Probe sparse norm and conditional copy timing | 2 runs, 1 delivery, 1 Boulder, 0 Cascade, 0 Cerulean HP + PP restores, 0 tickets, 0 boardings, 0 HM01, 0 Cut. |
| p4 | pyboy | 6,868.79 | 58 | 103,936 D | Add a wild encounter expert and relocate the ship cue | 10 runs, 6 deliveries, 2 Boulder, 0 Cascade, 0 Cerulean HP + PP restores, 0 tickets, 0 boardings, 0 HM01, 0 Cut. |
| p5 | pyboy | 7,323.63 | 58 | 101,184 D | Restore OAM 103 and move the ship cue onto channel 112 | 10 runs, 5 deliveries, 4 Boulder, 0 Cascade, 0 Cerulean HP + PP restores, 0 tickets, 0 boardings, 0 HM01, 0 Cut. |
| drift | specialist | — | — | — | Use a negative Start residual and reduce repeated escape attempts against common trainers | 11,564 specialist training examples. |
| driftt | train | 126,212.13 | — | — | Retain escape behavior with the restored OAM feature | 2,800 updates. Final sampled label match 95.6% to 95.6%. |
| p6 | pyboy | 5,809.23 | 58 | 106,112 D | Remove Start interference when fleeing and refit wild responses | 10 runs, 10 deliveries, 8 Boulder, 0 Cascade, 0 Cerulean HP + PP restores, 0 tickets, 0 boardings, 0 HM01, 0 Cut. |
| p7 | pyboy | 6,337.48 | 58 | 106,432 D | Trade activation capacity and REST strength for latency | 10 runs, 10 deliveries, 6 Boulder, 0 Cascade, 0 Cerulean HP + PP restores, 0 tickets, 0 boardings, 0 HM01, 0 Cut. |
| port8 | distill | 700,267.49 | — | — | Prune the two high-cost early experts with on-policy KL targets | Final batch agreement 99.22%, 95.16%. |
| moves9 | specialist | — | — | — | Expose PP detector from Viridian onwards and spend Rage PP before status moves | 180,000 specialist training examples. |
| p8 | pyboy | 6,989.11 | 58 | 99,712 D | Validate KL-distilled cave and forest specialists | 10 runs, 10 deliveries, 6 Boulder, 0 Cascade, 0 Cerulean HP + PP restores, 0 tickets, 0 boardings, 0 HM01, 0 Cut. |
| swift | train | 72,168.85 | — | — | Refit the PP expert with backup choices on long cave visits | 3,100 updates. Final sampled label match 99.2% to 99.2%. |
| fallback | specialist | — | — | — | Estimate wild probability and condition trainer recovery on the visible cursor and previous action | 11,564 specialist training examples. |
| p9 | pyboy | 5,619.30 | 58 | 101,376 D | Refit PP choices including Rage and rare backup moves | 10 runs, 9 deliveries, 8 Boulder, 0 Cascade, 0 Cerulean HP + PP restores, 0 tickets, 0 boardings, 0 HM01, 0 Cut. |
| ocean | pyboy | 2,488.16 | 58 | 105,984 D | Extend four runs to isolate the slow cave exits | 4 runs, 4 deliveries, 4 Boulder, 0 Cascade, 0 Cerulean HP + PP restores, 0 tickets, 0 boardings, 0 HM01, 0 Cut. |
| smokeB | blood | 1,613.89 | 58 | 91,136 D | Check Blood joypad return instrumentation and private RAM | Reached delivery. |
| trailhead | train | 113,402.25 | — | — | Try fight fallback on visually ambiguous wild and trainer screens | 3,200 updates. Final sampled label match 93.5% to 93.5%. |
| swiftLive | eval | 10,556.12 | — | — | Measure integer recovery under stickiness and takeover | 1,227,648 steps, 16 per group. Cascade 13/11/13, Ticket 0/0/0, HM01 16/16/16, Thunder 0/0/0. |
| cave | critic | — | — | — | Revalue observed cave collisions with empirical rejected-action costs and confirmed warps | 233,777 observed edges. No connected route. Only fossil interactions trained. |
| canyon | distill | 360,933.14 | — | — | Distill the cave with the available fossil interactions | Final batch agreement 98.82%, 86.22%. |
| p10 | pyboy | 5,710.57 | 58 | 100,864 D | Allow a fallback after an unsuccessful escape | 10 runs, 9 deliveries, 8 Boulder, 0 Cascade, 0 Cerulean HP + PP restores, 0 tickets, 0 boardings, 0 HM01, 0 Cut. |
| p11 | pyboy | 5,050.21 | 58 | 101,056 D | Check fossil interaction supervision without connected paths | 10 runs, 9 deliveries, 6 Boulder, 0 Cascade, 0 Cerulean HP + PP restores, 0 tickets, 0 boardings, 0 HM01, 0 Cut. |
| cave2 | critic | — | — | — | Revalue observed cave collisions with empirical rejected-action costs and confirmed warps | 233,777 observed edges. 99.52% coverage, 7,636 training rows. |
| p12 | pyboy | 6,680.99 | 58 | 103,808 D | Use a stricter nurse cue and preserve the ship offset | 10 runs, 9 deliveries, 5 Boulder, 0 Cascade, 0 Cerulean HP + PP restores, 0 tickets, 0 boardings, 0 HM01, 0 Cut. |
| ridge | distill | 603,626.42 | — | — | Distill the cave again with connected first-arrival values | Final batch agreement 99.20%, 66.76%. |
| ridgeB | blood | 3,660.09 | 58 | 101,056 D | Validate repaired cave movement on Blood CPU | 7 runs, 6 deliveries, 6 Boulder, 0 Cascade, 2 Cerulean HP + PP restores, 0 tickets, 0 boardings, 0 HM01, 0 Cut. |
| p13 | pyboy | 3,932.85 | 58 | 103,360 D | Recheck all five early shift regressions plus longer schedules | 10 runs, 10 deliveries, 8 Boulder, 3 Cascade, 5 Cerulean HP + PP restores, 0 tickets, 0 boardings, 0 HM01, 0 Cut. |
| north4 | combine | — | — | — | Warm-start navigation after the second badge from the previous long-horizon policies with PP and escape experts retained | Assembled a candidate for the following boot comparison. |
| ridgeLive | eval | 8,036.94 | — | — | Measure integer recovery under stickiness and takeover | 1,148,160 steps, 16 per group. Cascade 11/13/12, Ticket 16/15/16, HM01 16/16/16, Thunder 0/0/0. GPU hold exceeded budget at 3.392 s. |
| highB | blood | 912.19 | 58 | 98,944 D | Compare all committed decisions on the Blood Bill trials | 2 runs, 2 deliveries, 2 Boulder, 2 Cascade, 2 Cerulean HP + PP restores, 1 ticket, 0 boardings, 0 HM01, 0 Cut. |
| p14 | pyboy | 1,727.02 | 59 | 105,472 D | Restore North2 post-Cascade weights as a control | 4 runs, 4 deliveries, 4 Boulder, 3 Cascade, 3 Cerulean HP + PP restores, 0 tickets, 0 boardings, 0 HM01, 0 Cut. |
| highP | pyboy | 936.68 | 58 | 107,661 | Verify three extended Ridge cold boots and count full cycles | 3 runs, 3 deliveries, 3 Boulder, 3 Cascade, 3 Cerulean HP + PP restores, 2 tickets, 0 boardings, 0 HM01, 0 Cut. |
| fixedP | pyboy | 1,747.02 | 63 | 91,648 D | Isolate the post-Cascade bank from changes in polling phase | 2 runs, 2 deliveries, 2 Boulder, 2 Cascade, 2 Cerulean HP + PP restores, 0 tickets, 0 boardings, 0 HM01, 0 Cut. |
| port | critic | — | — | — | Restrict inter-map warps to the pre-Cut phase and reprice collisions after the ticket | 400,974 observed edges. 1,204,853 of 1,211,873 off-policy rows labeled. |
| longB | blood | 1,187.99 | 58 | 98,944 D | Check whether more time resolves the post-ticket Cerulean stall | Reached delivery, Boulder, Cascade, HP + PP, Ticket. |
| portt | train | 27,409.83 | — | — | Fit the ticket to dock expert using the revised transition costs | 4,600 updates. Final sampled label match 96.4% to 96.4%. GPU hold exceeded budget at 9.522 s. |
| harborB | blood | 1,555.96 | 62 | 98,944 D | Follow the phase-specific port critic after Bill on Blood | Reached delivery, Boulder, Cascade, HP + PP, Ticket. |
| harborP | pyboy | 1,769.98 | 62 | 93,248 D | Measure first Rocket, Dig and Route 5 transitions | 2 runs, 2 deliveries, 2 Boulder, 2 Cascade, 2 Cerulean HP + PP restores, 2 tickets, 0 boardings, 0 HM01, 0 Cut. |
| south600 | calibrate | 201,378.70 | — | — | Give more weight to successful southbound transitions after the Rocket and recover a battle menu | CPU fit from portt at 600 updates. |
| south1200 | calibrate | 211,998.59 | — | — | Give more weight to successful southbound transitions after the Rocket and recover a battle menu | CPU fit from portt at 1,200 updates. |
| southB | blood | 1,595.49 | 62 | 98,944 D | Check the Blood bag correction and the southbound transition | Reached delivery, Boulder, Cascade, HP + PP, Ticket, ship. |
| southP | pyboy | 1,816.70 | 62 | 93,248 D | Check menu recovery and boarding on two PyBoy profiles | 2 runs, 2 deliveries, 2 Boulder, 2 Cascade, 2 Cerulean HP + PP restores, 2 tickets, 2 boardings, 0 HM01, 0 Cut. |
| verifyPort | pyboy | 991.33 | 62 | 107,661 | Probe timing after moving expert 10 out of line | 2 runs, 2 deliveries, 2 Boulder, 2 Cascade, 2 Cerulean HP + PP restores, 2 tickets, 0 boardings, 0 HM01, 0 Cut. |
| southHalf | pyboy | 1,642.24 | 62 | 93,248 D | Measure boarding at the first CPU calibration checkpoint | 2 runs, 2 deliveries, 2 Boulder, 2 Cascade, 2 Cerulean HP + PP restores, 2 tickets, 2 boardings, 0 HM01, 0 Cut. |
| southVerifyB | blood | 2,213.33 | 62 | 98,944 D | Verify the southern route on both Blood schedules | 2 runs, 2 deliveries, 2 Boulder, 2 Cascade, 2 Cerulean HP + PP restores, 1 ticket, 1 boarding, 0 HM01, 0 Cut. |
| deck700 | calibrate | 116,178.70 | — | — | Extend movement to the next deck | CPU fit from portt at 700 updates. |
| deck1400 | calibrate | 132,856.13 | — | — | Extend movement to the next deck | CPU fit from portt at 1,400 updates. |
| deckB | blood | 855.75 | 62 | 98,944 D | Check if post-terminal movement activates the ship expert | Reached delivery, Boulder, Cascade, HP + PP, Ticket, ship. |
| southVerifyP | pyboy | 1,402.01 | 62 | 107,661 | Verify the southern route and all captures on PyBoy | 3 runs, 3 deliveries, 3 Boulder, 3 Cascade, 3 Cerulean HP + PP restores, 2 tickets, 2 boardings, 0 HM01, 0 Cut. |
| deckP | pyboy | 1,142.11 | 62 | 93,248 D | Measure boarding movement across the first deck | 2 runs, 2 deliveries, 2 Boulder, 2 Cascade, 2 Cerulean HP + PP restores, 2 tickets, 1 boarding, 0 HM01, 0 Cut. |
| cabin1600 | calibrate | 196,157.60 | — | — | Train all eight action residuals on exact boarding states and correct on-policy detours | CPU fit from deck1400 at 1,600 updates. |
| cabin3200 | calibrate | 199,683.27 | — | — | Train all eight action residuals on exact boarding states and correct on-policy detours | CPU fit from deck1400 at 3,200 updates. |
| cabinB | blood | 1,700.96 | 65 | 98,944 D | Recover the second deck and reach the captain on Blood | Reached delivery, Boulder, Cascade, HP + PP, Ticket, ship, HM01. |
| cabinHalfB | blood | 1,672.82 | 65 | 98,944 D | Check HM acquisition at half the ship updates on Blood | Reached delivery, Boulder, Cascade, HP + PP, Ticket, ship, HM01. |
| cabinP | pyboy | 1,631.64 | 65 | 93,248 D | Test both ship approaches through HM acquisition on PyBoy | 2 runs, 2 deliveries, 2 Boulder, 2 Cascade, 2 Cerulean HP + PP restores, 2 tickets, 2 boardings, 2 HM01, 0 Cut. |
| item2000 | calibrate | 124,628.41 | — | — | Learn the bag, cursor and move selection after the captain | CPU fit from deck1400 at 2,000 updates. |
| item4000 | calibrate | 145,352.64 | — | — | Learn the bag, cursor and move selection after the captain | CPU fit from deck1400 at 4,000 updates. |
| aceB | blood | 1,258.21 | 65 | 98,944 D | Verify every Blood commit through the rival and captain | 2 runs, 2 deliveries, 2 Boulder, 2 Cascade, 2 Cerulean HP + PP restores, 1 ticket, 1 boarding, 1 HM01, 0 Cut. |
| cabinHalfP | pyboy | 397.79 | 65 | 107,661 | Check full timing and HM acquisition at half the ship updates | Reached delivery, Boulder, Cascade, HP + PP, Ticket, ship, HM01. |
| itemB | blood | 667.02 | 65 | 98,944 D | Can a partially observed bag policy teach Cut in Blood? | Reached delivery, Boulder, Cascade, HP + PP, Ticket, ship, HM01, Cut. Taught other moves too. |
| aceP | pyboy | 958.44 | 65 | 107,661 | Verify the ship policy, full cycles and repeated SELECT in PyBoy | 3 runs, 3 deliveries, 3 Boulder, 3 Cascade, 3 Cerulean HP + PP restores, 2 tickets, 1 boarding, 1 HM01, 0 Cut. |
| itemP | pyboy | 454.96 | 65 | 91,584 D | Can a partially observed bag policy teach Cut in PyBoy? | Reached delivery, Boulder, Cascade, HP + PP, Ticket, ship, HM01, Cut. Taught other moves too. |
| cutB | blood | 1,358.59 | 65 | 98,944 D | Verify the item expert, HM01 and the learned move on Blood | 2 runs, 2 deliveries, 2 Boulder, 2 Cascade, 2 Cerulean HP + PP restores, 1 ticket, 1 boarding, 1 HM01, 1 Cut. |
| pairedB | blood | 3,235.20 | 65 | 100,864 D | Replay the ten North2 Blood schedules at 1.6M frames | 10 runs, 8 deliveries, 5 Boulder, 1 Cascade, 1 Cerulean HP + PP restore, 1 ticket, 0 boardings, 0 HM01, 0 Cut. |
| pairedP | pyboy | 2,487.13 | 65 | 101,632 D | Replay the eight North2 northExtra schedules at 1.98M frames | 8 runs, 8 deliveries, 6 Boulder, 4 Cascade, 4 Cerulean HP + PP restores, 3 tickets, 1 boarding, 1 HM01, 0 Cut. |
| cutP | pyboy | 1,424.12 | 65 | 107,661 | Verify the item expert, HM01 and the learned move on PyBoy | 3 runs, 3 deliveries, 3 Boulder, 3 Cascade, 3 Cerulean HP + PP restores, 2 tickets, 2 boardings, 2 HM01, 2 Cut. |
| cutLive | eval | 7,774.75 | — | — | Evaluate the release tensors across fourteen Kanto anchors | 698,880 steps, 16 per group. Cascade 11/12/12, Ticket 16/16/16, HM01 13/15/15, Thunder 1/1/1. Cut from the post-HM anchor 2/3/3. |
| shore2600 | calibrate | 200,688.60 | — | — | Share a prompt latch between nursing and the return route | CPU fit from deck1400 at 2,600 updates. |
| shore5200 | calibrate | 203,016.72 | — | — | Share a prompt latch between nursing and the return route | CPU fit from deck1400 at 5,200 updates. |
| regression | pyboy | 1,847.65 | 65 | 93,376 D | Re-run the five original PyBoy shifts with the release ROM | 5 runs, 5 deliveries, 0 Boulder, 0 Cascade, 0 Cerulean HP + PP restores, 0 tickets, 0 boardings, 0 HM01, 0 Cut. All five deliveries by frame 32,196. |
| matchB | blood | 5,188.78 | 65 | 100,864 D | Compare the Cut policy with the ten North2 Blood schedules | 10 runs, 8 deliveries, 5 Boulder, 1 Cascade, 1 Cerulean HP + PP restore, 1 ticket, 0 boardings, 0 HM01, 0 Cut. Four whiteouts returned to Route 3. |
| shoreB | blood | 1,719.51 | 65 | 98,944 D | Separate the return journey with a shared visual prompt on Blood | Reached delivery, Boulder, Cascade, HP + PP, Ticket, ship. Whiteout before the captain. |
| shoreP | pyboy | 875.37 | 65 | 91,584 D | Separate the return journey with a shared visual prompt on PyBoy | Reached delivery, Boulder, Cascade, HP + PP, Ticket, ship, HM01, Cut. Repeated a teaching menu after Cut. |
| shoreHalfB | blood | 1,608.57 | 65 | 98,944 D | Check the earlier return policy on Blood | Reached delivery, Boulder, Cascade, HP + PP, Ticket, ship. |
| matchP | pyboy | 3,168.49 | 65 | 101,632 D | Compare the Cut policy with the exact North2 northExtra schedules | 8 runs, 8 deliveries, 6 Boulder, 4 Cascade, 4 Cerulean HP + PP restores, 3 tickets, 1 boarding, 1 HM01, 1 Cut. Matched the prior Cascade rate. |
| shoreHalfP | pyboy | 890.51 | 65 | 91,584 D | Check the earlier return policy on PyBoy | Reached delivery, Boulder, Cascade, HP + PP, Ticket, ship, HM01, Cut. |
| jetty3000 | calibrate | 166,292.12 | — | — | Dismiss repeated confirmation screens after a successful teach | CPU fit from deck1400 at 3,000 updates. |
| jetty6000 | calibrate | 167,353.78 | — | — | Dismiss repeated confirmation screens after a successful teach | CPU fit from deck1400 at 6,000 updates. |
| jettyB | blood | 1,718.29 | 65 | 98,944 D | Cancel menu repeats in the return policy on Blood | Reached delivery, Boulder, Cascade, HP + PP, Ticket, ship, HM01. Cancellation suppressed teaching. |
| jettyP | pyboy | 896.44 | 65 | 91,584 D | Cancel menu repeats in the return policy on PyBoy | Reached delivery, Boulder, Cascade, HP + PP, Ticket, ship, HM01. Cancellation suppressed teaching. |
| repeatDeck700 | calibrate | 161,774.13 | — | — | Check exact checkpoint reproduction with single-threaded CPU fitting | CPU fit from portt at 700 updates. Byte-identical to the original checkpoint. |
| repeatDeck1400 | calibrate | 168,979.86 | — | — | Check exact checkpoint reproduction with single-threaded CPU fitting | CPU fit from portt at 1,400 updates. Byte-identical to the original checkpoint. |
| repeatItem2000 | calibrate | 178,058.02 | — | — | Check exact checkpoint reproduction with single-threaded CPU fitting | CPU fit from repeatDeck1400 at 2,000 updates. Byte-identical to the original checkpoint. |
| repeatItem4000 | calibrate | 178,640.55 | — | — | Check exact checkpoint reproduction with single-threaded CPU fitting | CPU fit from repeatDeck1400 at 4,000 updates. Byte-identical to the original checkpoint. |
| seedCache | diagnostic | — | — | — | Use every Wave 1 calibration recording | Excluded a zero-length r8seed recording before fitting. |
| visualWindow | diagnostic | — | — | — | Use the complete reward windows to label cues | An empty window left no valid fit. Clipped to the available archive and retried. |
| refit | diagnostic | — | — | — | Check the return cue across shifted starts | Candidate separators matched as few as 1 of 82 windows. Ran a second fit. |
| refit2 | diagnostic | — | — | — | Rebalance the shifted start windows | Retained the return projection in cues.json. This was a separator search, not a boot rate. |
| cityfit | diagnostic | — | — | — | Separate arrival, badge dialogue and PP menus | PP projection recognized all 7,562 positives against 41,800 negatives. Refit arrival and badge gates. |
| city2 | diagnostic | — | — | — | Mine extra negative screens near the cave | No candidate covered every arrival window. Kept the previous arrival fit. |
| nurse | diagnostic | — | — | — | Use confirmed Center arrivals as positive windows | Only 9 of 860 positives were separated from 86,402 negatives. |
| nurse2 | diagnostic | — | — | — | Shorten the exclusion interval around healing | Still 9 of 860 positives against 86,387 negatives. |
| nurse3 | diagnostic | — | — | — | Separate confirmation screens from outdoor hard negatives | 860 of 860 positives and zero of 86,334 negatives in the fit. Selected the margin-76 projection. |
| caveShape | diagnostic | — | — | — | Add off-policy cave actions to the critic | Stopped in offline preprocessing due to mismatched lane shapes. No trained candidate. |
| caveWarp | diagnostic | — | — | — | Preserve map changes when combining transitions | Offline warp assertion failed. Reconstructed the warp from the last grounded transition. |
| deckReplay | diagnostic | — | — | — | Compare first-deck successful movements with exact MT4 replay | Top action matched 1 of 34 for south1200, 2 for deck700, 7 for deck1400, 32 for cabin1600 and 31 for cabin3200. These are training-data checks. |
| nurseCut | diagnostic | — | — | — | Combine healing and a post-Cut screen in the existing projection | None of the five-site proposals separated both post-Cut examples from the entire earlier trace. |
| jointReturn | diagnostic | — | — | — | Search wider signed projections against both post-Cut windows | No joint solution in this search. The later screen fit moved the target to the visible move-teaching prompt. |
| prompt | diagnostic | — | — | — | Preserve all earlier nurse responses while detecting a move-teaching prompt | 60 five-site fits against 76 distinct positives and 22,079 negatives. The new prompt also fires for other moves, including Bide. |

### First milestone frames in earlier native runs

These are the earliest frames observed within each batch. Different profiles can supply different columns. The ledger keeps individual schedules separate.

| Run | Delivery | Boulder | Cascade | HP + PP | Ticket | Ship | HM01 | Cut |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| dawn1 | 31,236 | — | — | — | — | — | — | — |
| river1 | 29,692 | — | — | — | — | — | — | — |
| delta | 29,992 | — | — | — | — | — | — | — |
| f1 | 27,840 | 116,612 | — | — | — | — | — | — |
| basefast | 27,768 | 100,412 | — | — | — | — | — | — |
| b1 | 25,576 | — | — | — | — | — | — | — |
| b2 | 26,856 | 128,648 | — | — | — | — | — | — |
| b3 | 27,976 | 148,480 | — | — | — | — | — | — |
| b4 | 24,928 | 131,000 | — | — | — | — | — | — |
| b5 | 27,356 | 143,728 | — | — | — | — | — | — |
| clock5 | 30,089 | — | — | — | — | — | — | — |
| laken | 26,876 | 127,068 | — | — | — | — | — | — |
| p1 | 27,972 | 110,456 | — | — | — | — | — | — |
| p2 | 27,080 | 112,852 | — | — | — | — | — | — |
| p3 | 26,348 | 95,352 | — | — | — | — | — | — |
| slim | 29,768 | 113,412 | — | — | — | — | — | — |
| p4 | 30,324 | 149,884 | — | — | — | — | — | — |
| p5 | 26,868 | 99,604 | — | — | — | — | — | — |
| p6 | 26,752 | 123,596 | — | — | — | — | — | — |
| p7 | 26,948 | 146,736 | — | — | — | — | — | — |
| p8 | 26,192 | 105,212 | — | — | — | — | — | — |
| p9 | 27,516 | 113,424 | — | — | — | — | — | — |
| ocean | 27,092 | 123,596 | — | — | — | — | — | — |
| smokeB | 88,137 | — | — | — | — | — | — | — |
| p10 | 27,516 | 113,424 | — | — | — | — | — | — |
| p11 | 27,516 | 127,924 | — | — | — | — | — | — |
| p12 | 27,360 | 101,592 | — | — | — | — | — | — |
| ridgeB | 28,370 | 118,242 | — | 404,998 | — | — | — | — |
| p13 | 28,396 | 111,176 | 855,612 | 309,524 | — | — | — | — |
| highB | 28,541 | 118,242 | 974,153 | 404,998 | 1,311,062 | — | — | — |
| p14 | 28,396 | 120,152 | 968,804 | 313,788 | — | — | — | — |
| highP | 28,395 | 132,188 | 855,609 | 309,521 | 1,277,623 | — | — | — |
| fixedP | 29,264 | 133,804 | 855,744 | 338,396 | — | — | — | — |
| longB | 30,563 | 142,280 | 974,153 | 404,998 | 1,311,062 | — | — | — |
| harborB | 30,563 | 142,280 | 974,153 | 404,998 | 1,311,062 | — | — | — |
| harborP | 28,396 | 132,188 | 949,620 | 309,524 | 1,277,600 | — | — | — |
| southB | 30,563 | 142,280 | 974,153 | 404,998 | 1,311,114 | 1,415,220 | — | — |
| southP | 28,396 | 132,188 | 949,620 | 309,524 | 1,277,600 | 1,331,004 | — | — |
| verifyPort | 28,395 | 132,188 | 949,618 | 309,521 | 1,277,597 | — | — | — |
| southHalf | 28,396 | 132,188 | 949,620 | 309,524 | 1,277,600 | 1,327,912 | — | — |
| southVerifyB | 28,541 | 118,242 | 974,153 | 404,998 | 1,311,114 | 1,415,220 | — | — |
| deckB | 30,563 | 142,280 | 974,153 | 404,998 | 1,311,062 | 1,363,529 | — | — |
| southVerifyP | 28,395 | 132,188 | 855,609 | 309,521 | 1,277,597 | 1,331,004 | — | — |
| deckP | 28,396 | 132,188 | 949,620 | 309,524 | 1,277,600 | 1,449,052 | — | — |
| cabinB | 30,563 | 142,280 | 974,153 | 404,998 | 1,311,062 | 1,363,529 | 1,381,076 | — |
| cabinHalfB | 30,563 | 142,280 | 974,153 | 404,998 | 1,311,062 | 1,363,529 | 1,377,693 | — |
| cabinP | 28,396 | 132,188 | 949,620 | 309,524 | 1,277,600 | 1,449,052 | 1,464,740 | — |
| aceB | 28,541 | 118,242 | 974,153 | 404,998 | 1,311,062 | 1,363,529 | 1,381,076 | — |
| cabinHalfP | 29,756 | 133,804 | 962,405 | 460,089 | 1,303,728 | 1,449,076 | 1,472,149 | — |
| itemB | 30,563 | 142,280 | 974,153 | 404,998 | 1,311,062 | 1,363,529 | 1,378,484 | 1,392,955 |
| aceP | 28,395 | 132,188 | 855,609 | 309,521 | 1,277,597 | 1,449,076 | 1,464,740 | — |
| itemP | 29,756 | 133,804 | 962,408 | 460,092 | 1,303,728 | 1,449,052 | 1,481,244 | 1,492,852 |
| pairedB | 26,850 | 124,658 | 1,299,938 | 870,565 | 1,554,623 | — | — | — |
| pairedP | 28,324 | 133,804 | 855,612 | 338,396 | 1,303,728 | 1,449,052 | 1,464,740 | — |
| shoreB | 30,563 | 142,280 | 974,153 | 404,998 | 1,311,062 | 1,363,529 | — | — |
| shoreP | 29,756 | 133,804 | 962,408 | 460,092 | 1,303,728 | 1,449,052 | 1,466,180 | 1,468,700 |
| shoreHalfB | 30,563 | 142,280 | 974,153 | 404,998 | 1,311,062 | 1,363,529 | — | — |
| shoreHalfP | 29,756 | 133,804 | 962,408 | 460,092 | 1,303,728 | 1,449,052 | 1,462,908 | 1,477,736 |
| jettyB | 30,563 | 142,280 | 974,153 | 404,998 | 1,311,062 | 1,363,529 | 1,382,947 | — |
| jettyP | 29,756 | 133,804 | 962,408 | 460,092 | 1,303,728 | 1,449,052 | 1,468,880 | — |
