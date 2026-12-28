# Haunted Cartridge · H3 Kanto scaling experiments

The best next build is a **138-byte observation with the HUD samples replaced**, a small persistent visual goal, and **one active 32 × 64 ternary expert**. Start with 32 experts on MBC3. Use 64 on MBC5 if the trained router actually uses them. Spend the first training budget on recovering from mistakes one encounter *before* a hard fight. An earlier intervention changed Misty from 1/128 to 85/128 wins with the same improved move preference.

**The furthest uninterrupted C.1 runs earned the Boulder Badge and reached Route 3.** Two of 32 got there in 16,384 decisions. None reached Mt. Moon or cleared Kanto. The clean 91,232-decision Hall of Fame game is the source of the training data. Separate emulator branches with live observations and generated controller interruptions cover all eight gyms, the Elite Four and the Champion, including five Hall of Fame registrations from the last Champion opponent. No physical human, flashed cartridge or patched-ROM end-to-end result is claimed.

## What was measured

The reference is the [verified Kanto run](KANTO.md), SHA-256 `2b465155110fe3f3ff91e1e058780afa082f0b978f59eade172b0dad0e97df84` for the JSON trace. The root is the post-starter lab state in `states/rl_oak_parcel/start.state`. The action alphabet is NOOP, A, B, Start, Up, Down, Left, Right. One decision holds the button for 8 of 24 frames. Indices below are zero-based observations **before** the corresponding action.

* [replay.py](../tools/haunted_scaling/replay.py) and [host.cpp](../tools/haunted_scaling/host.cpp) compiled Blood's single-lane emulator core for CPU, replayed the whole history and checked **91,233/91,233 WRAM hashes**, including reset and the Hall of Fame terminal. The cached machine images include registers, SRAM and serial state. No save editor or game-state injection was used to generate progress.
* [forks.py](../tools/haunted_scaling/forks.py) ran all eight buttons at **every** decision on the GB10, in batches of 8,192 lanes. Of 729,856 real counterfactual transitions, the 91,232 recorded-button branches matched the next CPU RAM image in all 16,896 bytes. Repeated padding lanes at the end are discarded.
* [screen.py](../tools/haunted_scaling/screen.py) narrows the emulator image to BG maps at `$9800–$9FFF`, OAM at `$FE00–$FE9F` and the PPU register slice. Composition uses LCDC, SCY, SCX, WY and WX as in the [ABI](HAUNTED_CARTRIDGE.md). The actor has private history, the last executed button and the release flag. No game WRAM, map ID, position, badge count, reward, trace index or future action enters a deployed decision. WRAM is available for replay verification, anchor sampling, reward and evaluation. A test flips every WRAM byte and checks observation invariance.
* The clean audit preserves the verified trajectory. **All live perturbation experiments** apply an independent 15% probability of repeating the previously executed button, including during takeover. Paired variants share action draws and sticky masks. Tests sample new disturbances, with the training/test overlap in world states specified below. The simulator replaces whole 24-frame decisions. Simultaneous buttons, sub-frame input, deliberate save abuse and an adversary who never relinquishes control remain outside these tests.

## Observability over 91,232 decisions

Grouping identical observations and counting different recorded commands overstates the problem. A text box may advance on several buttons. For each decision we therefore collected the set of buttons that reproduce the recorded **next screen**. The equality key is all 360 composed tiles, the first eight in-range raw OAM quads, LCDC flags and scroll parity. It excludes both control bytes. This tests the ABI's tile-level view, with no pixel rendering, object priority, scanline timing or future RNG comparison.

For each group of size `n`, label errors are `n − max_button(count of recorded labels)`. Screen errors are `n − max_button(count of matching next screens)`. Both are summed over groups, optimizing the fixed button separately for each metric. **25,960** transitions had exactly one matching button. **25,117** admitted all eight. These are empirical minima for matching this demonstration at one step. Different choices may still win the game.

### Results and exact observation change

| Key available to the actor | Unique keys | Label errors | Screen errors |
| --- | ---: | ---: | ---: |
| V1 without last button | 22,391 | 35,904 | 13,770 |
| OBS_V1 as specified | 29,338 | 20,700 | 9,152 |
| V1 with raw OAM and attributes | 29,491 | 20,650 | 9,146 |
| Odd HUD columns with raw OAM | 29,678 | 20,538 | 9,102 |
| HUD rows 12 and 14 with raw OAM | 38,644 | 17,386 | 7,886 |
| **V2c, HUD replacement alone** | **46,428** | **15,197** | **7,240** |
| V2c plus SCY and SCX | 48,571 | 14,279 | 6,762 |
| V2, new HUD and raw OAM | 46,574 | 15,150 | 7,234 |
| All 360 tiles and raw OAM | 57,727 | 12,103 | 6,158 |
| V2 plus 110 tile-change bits | 54,025 | 12,906 | 6,285 |
| V2 plus standard four decay bands | 79,658 | 3,152 | 819 |
| **V2c plus slow bands** or V2 plus slow bands | **87,282** | **1,007** | **248** |
| V2c plus slow bands and tile-change bits | 88,304 | 795 | 216 |
| V2c plus slow bands and last 8 buttons | 90,098 | 177 | 43 |
| Same with 16 buttons | 90,972 | 49 | 7 |
| Same with 32 buttons | 91,205 | 6 | 0 |
| Same with 64 buttons | 91,232 | 0 | 0 |

V1 had 6,992 keys containing mixed labels, covering 65,114 decisions. For 5,083 keys there was no button common to all next-screen sets. **V1 bytes 90–109 exactly duplicate bytes 60–79** because rows 13 and 15 at even columns are already in the 90-cell grid. Replacing the duplicates cuts screen errors by 20.9% at the same size. Adding the eight raw sprite bytes then removes only six more errors.

Version this as **OBS_V2c** (`version="compact"`), leaving V1 checkpoints intact. Keep bytes 0–89 and 110–137 unchanged. Replace bytes 90–109 with the following zero-based composed `(row, column)` samples **in order**.

```text
(0,2)  (0,3)  (0,4)  (0,5)  (11,5)
(13,5) (14,5) (15,5) (16,5) (14,6)  (16,6)
(14,9) (14,15) (16,9) (16,15) (14,10) (16,10)
(14,1) (14,2) (16,1)
```

The new samples distinguish opponent glyphs, selected PP tens (units at grid 53), four move cursors, two missing initials, four battle choices, FIGHT/ITEM and dialogue prefixes. Keep actual SCX/SCY as two private navigation bytes when tracking a local displacement. The experiments do not justify retaining a whole previous screen just for delta flags.

### What still aliases

The following screen errors are recomputed **within** each slice. Subsets overlap and omit cross-slice collisions. Silph includes floors 1–11 and excludes the elevator. Centers include the Indigo Plateau lobby. The empty-PP slice uses the scorer's active battle moves and PP, including times the move menu is closed.

| Slice | Decisions | V1 errors | V2 errors | V2 + slow errors |
| --- | ---: | ---: | ---: | ---: |
| In battle | 36,808 | 2,530 | 1,338 | 221 |
| At least one occupied move at zero PP | 12,675 | 855 | 479 | 142 |
| Outside battle | 54,424 | 6,615 | 5,896 | 27 |
| Centers | 6,024 | 903 | 809 | 8 |
| Mt. Moon | 3,287 | 227 | 164 | 48 |
| S.S. Anne | 1,981 | 216 | 161 | 10 |
| Rock Tunnel | 2,920 | 154 | 105 | 1 |
| Silph Co. | 4,635 | 383 | 281 | 5 |
| 0 badges | 5,679 | 531 | 384 | 14 |
| 1 badge | 7,584 | 514 | 367 | 55 |
| 2 badges | 15,783 | 1,813 | 1,388 | 67 |
| 3 badges | 11,191 | 935 | 682 | 14 |
| 4 badges | 14,529 | 1,346 | 965 | 13 |
| 5 badges | 16,145 | 1,668 | 1,373 | 15 |
| 6 badges | 6,506 | 710 | 653 | 2 |
| 7 badges | 3,296 | 190 | 178 | 2 |
| 8 badges | 10,519 | 952 | 792 | 66 |

Examples of exact V1 collisions with disjoint matching buttons follow. At Silph 1F (10,15), decisions 63,330 and 66,061 require Right and Up respectively. At Indigo (1,2), 85,598 and 86,399 require Left and Down. At (0,3) in two different Centers, 13,362 admits only Down and 78,023 admits NOOP, A, B or Left. Rock Tunnel decisions 32,833 and 32,834 have the same two sets in reverse order. A dark room alone does not establish blindness because the maps are still readable under C.1. These examples establish divergent recorded transitions. They do not identify a specific warp, healing intent or unavoidable softlock.

### Recurrent state recommendation

[audit.py](../tools/haunted_scaling/audit.py) uses a fixed, causal projection so this ablation requires no trained model. Read `grid[0,12,24,36,48,60,72,84] − 128` into eight signed values. Keep four zero-initialized banks of eight signed Q8.8 states. For each bank use the following arithmetic, widening the intermediate difference and the rounding addition.

```text
h += ((x << 8) - h) >> shift
output = (h + 128) >> 8
```

Use arithmetic shifts **1, 3, 5, 7**, giving retention **0.5, 0.875, 0.96875, 0.9921875** or raw Q8 values **128, 224, 248, 254**. Standard shifts were 1, 2, 3, 4. Use 64 bytes for the persistent states and 32 signed outputs. The slowest band retains about 55.5% after 75 updates. Freeze the explicit long-term goal across a human takeover and refresh transient cursor and pose features on release. A decay alone cannot guarantee retention.

Adding 32 executed actions eliminates the one-step screen errors only on this particular recording. At 64 every key is unique, making the score vacuous as a generalization test. Use short history as a diagnostic, and require perturbed rollouts for model selection. Of the 248 slow-band errors, 221 occur in battle and 142 involve an exhausted move. A visible zero-PP latch keyed by opponent and move initials is a better next experiment than more generic sprites.

## Live recovery under controller interference

### A and C · Return to a goal that survives takeover

[navigation.py](../tools/haunted_scaling/navigation.py) samples 48 straight walking anchors in each of nine badge strata. A preceding step and the three following steps must have the same one-cell direction on the same map. The sampler uses privileged labels to find these segments. The actor initializes **only** from two actual pre-interruption scroll readings and the last button. It extrapolates three more cells (48 pixels) in the incoming direction, keeps that goal modulo 256, and estimates signed displacement from current SCX/SCY. No future image, target coordinate from WRAM or badge stratum reaches the actor.

One anchor per selected eight-decision block gives 216 training and 216 evaluation anchors. This holds out blocks, though nearby rooms and routes can recur. Each test anchor has eight trials, two each of random D-pad, four-step directional runs, Start–A–A then random buttons, and Start followed by menu-oriented buttons. A button press is an attempt, so these groups do not guarantee specific menus. Short bursts last 12 decisions (about 4.8 s), long bursts 75 (about 30 s). Success means reaching the archived **forward** map/X/Y outside battle within the next 32 decisions. No resets inside trials. A direct shortcut can succeed without backtracking to the exact starting cell. A menu still open at that cell can count, so this is a location metric.

The solver first repairs sideways error, switches axis after blocking and cancels modal windows. [navnet.py](../tools/haunted_scaling/navnet.py) learns a real sparse Top-1 student with **16 experts**, routed by entry heading × {aligned, off-axis, blocked, modal}. Each expert has 32 binary features, 32 ReLU units and eight signed logits. Only the selected matrices run. There are 20,480 ternary weights and no learned router. Features include signs and bins of the displacement, previous button, heading, blocked and Window/text flags. The integer inference path uses int16 accumulators.

Training collected 55,296 live solver examples and 55,296 corrective labels from a second independently perturbed rollout of the first student. The combined set has 3,175 distinct feature/route/label triples. CPU AdamW used seed 905, 1,200 batches of 512, learning rate 0.016, weight decay 0.03, square-root frequency weights, 40% float warmup and 60% hard straight-through ternary training at threshold 0.25. Both checkpoints reached 100% frequency-weighted training agreement. All fitting used 12-decision hijacks. The short evaluation used **6,912 paired live GB10 lanes**, and its JSON matched the CPU result byte for byte. Long and escape ablations used CPU Blood.

| Held-out returns, each out of 1,728 | 12 decisions | 75 decisions |
| --- | ---: | ---: |
| Repeat incoming heading | 453 (26.22%) | 251 (14.53%) |
| Local solver | 1,477 | 987 |
| First hard student | 1,476 | 985 |
| **Student after aggregation** | **1,477 (85.47%)** | **988 (57.18%)** |
| Student, 96 recovery decisions | 1,477 | 988 |
| Student + visible RUN option, 96 decisions | 1,518 (87.85%) | 1,043 (60.36%) |

* Excluding trajectories already at the goal on release, the aggregated student advanced **1,443/1,691** and **936/1,668**. Among trials displaced from the initial location it succeeded in **955/1,178** and **864/1,575**. Of those displaced, 472 and 433 both revisited the origin and subsequently advanced. The rest of the successes could rejoin ahead.
* Short successes by incoming badge count 0–8 were **158, 158, 176, 153, 179, 168, 161, 161, 163** out of 192 each. Long successes were **101, 95, 125, 104, 132, 118, 115, 103, 95**. The respective four disturbance groups scored **332, 333, 410, 402** and **201, 151, 305, 331** out of 432 each.
* All 16 experts saw traffic before success. Individual shares ranged from **1.14–11.36%** short and **2.72–14.18%** long. Summed over headings, the four modes received 6,162/2,159/1,287/6,048 and 7,974/4,309/4,544/12,878 decisions. This demonstrates useful explicit specialization. A learned router might collapse.
* The RUN option steers the cursor toward RUN when the visible battle labels match. In trials interrupted by battle, its 96-step recovery rose from **0/89 to 23/89** and **2/307 to 54/307**. For trials with a map change during the hijack it reached **28/60** and **73/198**. Those events can overlap. A scroll-relative target wraps after large displacements and loses meaning after many doors. A visual destination identifier is essential there.
* One aggregation round gained just one and three successes over initial imitation. Longer time alone gained zero here. The specialist interrupt handler mattered more. This is a restricted goal-conditioned return experiment. It does not establish autonomous goal discovery, unrestricted return to any archived state or robustness to every menu.

### B · Battle recovery on the GB10

[experiment.py](../tools/haunted_scaling/experiment.py) uses 13 early battle states, 13 late battle states and a post-victory ceremony state. Each early state is near the first actionable menu. Late states face the last opponent of the corresponding team. The completed game supplies the starting resources, battle RNG and earlier badges. All comparisons below use **the same anchor identities** for training and evaluation, with new perturbation seeds. Do not multiply the rates or equate them with sequential play.

[battle.py](../tools/haunted_scaling/battle.py) learns 143 eight-glyph signatures from visible opponent prefixes and move initials on A presses in nonempty move menus. The router uses these votes, visible cursor and PP, a private depleted-slot mask, attempted move counts and a repeated-screen detector. A small hand-designed mentor covers FIGHT, switching and forced replacement, plus a Leech Seed, three Growls and Tackle preference for the opening loadout. A 16-way Top-1 table of ternary one-hot readouts learns cursor actions. This is a constrained tactical model with human rules. The clean baseline fits the same mentor on archive images, with fresh memory per image. The comparison measures the value of **additional live histories and corrective coverage**.

A single online aggregation pass used 27 × 64 live machines, seed 311, horizon 192, first 12 decisions hijacked and 50% mentor interventions after release. It produced **311,040 corrective examples** and expanded covered route/cell pairs from 27 to 34. Evaluation used seed 8311, 32 trials per anchor per variant, **2,592 concurrent lanes**, horizon 1,408, and a 12-decision takeover starting at 0 and every 216 decisions thereafter. Each group of four gets uniform non-NOOP, A/B/Start only, D-pad only, or Down–A–A then uniform non-NOOP. The actor has no teacher intervention at evaluation. The outcome is a new badge bit, event 2273/2281/2289/2297/2305 for the league fights, or a nonzero Hall of Fame team counter for the ceremony. No success was recorded during the initial takeover.

| Opponent | Early / late index | Early A | Early clean | Early aggregated | Late A | Late clean | Late aggregated |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Brock | 4,585 / 5,101 | 0 | 0 | **30** | 4 | 0 | **30** |
| Misty | 13,017 / 13,107 | 0 | 0 | 0 | 0 | 0 | 0 |
| Lt. Surge | 28,708 / 28,915 | 8 | 19 | 19 | 15 | 30 | 30 |
| Erika | 39,930 / 40,087 | 2 | 29 | 29 | 16 | 31 | 31 |
| Koga | 54,301 / 54,584 | 0 | 5 | 5 | 5 | 10 | 10 |
| Sabrina | 70,367 / 70,665 | 2 | 20 | 22 | 27 | 29 | 29 |
| Blaine | 77,122 / 77,278 | 4 | 3 | 6 | 2 | 8 | 8 |
| Giovanni | 80,166 / 80,519 | 7 | 8 | 9 | 15 | 17 | 21 |
| Lorelei | 86,693 / 86,886 | 1 | 13 | 13 | 18 | 27 | 27 |
| Bruno | 87,061 / 87,203 | 9 | 7 | 7 | 25 | 30 | 30 |
| Agatha | 87,494 / 88,133 | 0 | 0 | 0 | 0 | 5 | 5 |
| Lance | 88,648 / 89,190 | 0 | 1 | 1 | 12 | 30 | 30 |
| Champion | 89,605 / 90,871 | 0 | 0 | 0 | 2 | 2 | 5 |
| **Eight gyms / 256** | | **23** | **84** | **120** | **84** | **125** | **159** |
| **All 13 fights / 416** | | **33** | **105** | **141** | **141** | **219** | **256** |

Each opponent cell is wins out of 32. A means always press A outside the hijack. Early gym success rose from **32.81% to 46.88%**, mostly on Brock. Early league success stayed at 21/160. The aggregated policy won 39, 40, 34 and 28 of 104 early fights per disturbance group. It used 11/16 routes. Dialogue/default and cancel accounted for 96.95% of pre-success machine decisions, a warning against balancing all frames equally. Balance *meaningful menu transitions* within their own mode.

From 90,871 the three policies registered **1, 2, 5** teams respectively at `$D5A2`. All five aggregated Champion wins continued to registration. From 91,024, already past the final knockout, every variant registered 32/32. Ceremony completion alone is a poor test of competence. No early Champion start won.

### B and C · Move the training frontier back one fight

The Misty anchor at 13,017 has 17 HP. [cascade.py](../tools/haunted_scaling/cascade.py) also starts at 12,766 with 56 HP against the previous trainer's Goldeen. It learns a terrain and interaction pose from the final pre-dialogue A in that training segment. At play time it checks a translated central patch (at least 48 of 56 cells) and relative OAM pose to approach and talk to Misty. There is no restore between trainers.

Four candidate move preferences for the same visible list were optimized online for the eventual Cascade Badge. With 32 CPU trials each and seed 2121, slots 1–4 yielded **0, 0, 0, 19** wins. The fourth slot (Vine Whip) was frozen for seed 9383. A 640-decision horizon and the recurring 12/216 battle interruptions applied throughout.

| Frozen evaluation | Entered Misty | Cascade Badge | Wins by disturbance group |
| --- | ---: | ---: | --- |
| Earlier anchor, old preferences | 82/128 | 6/128 | 3, 0, 0, 3 |
| **Earlier anchor, improved preference** | **128/128** | **85/128 (66.41%)** | 19, 23, 21, 22 |
| Misty menu, improved preference | 128/128 | 1/128 | 1, 0, 0, 0 |

Holding the earlier anchor fixed isolates a 79-win improvement from changing the displayed move preference. Moving the start changes HP, RNG, encounter history and timing together. It does not isolate HP as the only cause. A recovery learner should keep multiple resource-diverse predecessors when the immediate restart becomes unwinnable under noise.

### C · One reset in Oak's Lab

[field.py](../tools/haunted_scaling/field.py) starts each lane once at the original lab state. There are **no subsequent loads, lane resets, actor progress flags from the game or step-indexed actions**. It observes a new screen every step. Sabotage starts at decision 80 and recurs every 216 decisions for 12 steps, with the four battle disturbance groups and 15% sticky probability. Results below use 32 lanes per row. Seed 777 is the development set. Seed 8846 is an independent repeat.

The baseline fits a 35,452-entry frequency classifier on current and previous distinct visible grids across the full demonstration. It explores after stagnation and uses the tactical model as fallback. The first upgrade adds a shop landmark, an Oak dialogue latch, desk-facing alignment, cancellation and RUN logic, plus inverse labels on translated 5 × 6 crops for one- and two-cell detours. The Pewter variant adds a nurse pose, healing text, gym approach, leader pose and a fallback for unseen move cursors. Landmarks and segment boundaries were selected by hand during training. The controller can update its visual latches during a burst. The navigation experiment separately tests holding a fixed goal through a long burst.

| Policy, 8,192 decisions | Viridian | Parcel in first slot | Delivered | Forest | Pewter | Gym | Boulder |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Whole-route grid classifier, 777 | 9 | 2 | 0 | 0 | 0 | 0 | 0 |
| Shop and dialogue latches, 777 | 32 | 32 | 32 | 31 | 18 | 18 | 0 |
| Pewter and nurse, 777 | 32 | 32 | 32 | 30 | 23 | 19 | 2 |
| Pewter and nurse, 8846 | 32 | 32 | 32 | 30 | 22 | 17 | 1 |

Delivery means bit 0 of `$D74E`. All three rows with latches reached that milestone by 1,024 decisions. The Pewter runs entered Brock's battle **4/64** times and earned the badge **3/64** times. The difference from 30/32 at the battle restart is the central result. Reaching the right fight in playable condition is the bottleneck. A 32/32 sample does not certify a 95% population success threshold.

The `--east` extension trains through the Cerulean interaction and runs for **16,384 decisions** with seed 777. It uses 1,752 primary grid labels and 8,220 translated corrections. A first award detector keyed on 50 cells including background tiles failed to advance after both badge wins. The revised detector matches the bottom dialogue border and 15 selected HUD cells, excludes prefixes seen before the win and accepts a wider span of the award conversation. With that change, 32/32 reached Viridian Forest, 28/32 reached Pewter Gym, 3/32 entered Brock's battle, **2/32 earned Boulder and continued onto Route 3**, and **0/32 reached Mt. Moon**. Neither Cascade nor any later badge was earned in a continuous run. The result is an exploratory follow-up on the same seed.

The field dictionaries are research teachers. They depend on a demonstration, are too large to count as the tiny navigation network and have no measured cartridge implementation. These data support persistent visual goals and corrections. They do not establish that a general recurrent policy learned the entire journey.

## Cartridge feasibility

### Isolated SM83 measurements

[probe.py](../tools/haunted_scaling/probe.py) emits SM83 instructions, including BG wrap, Window overlay, up to 40 OAM tests and the optional recurrent update. The Blood CPU instruction harness loads the two control bytes into SRAM before execution and excludes its terminating sentinel. The compact kernel matched all 138 expected bytes on **91,233** recorded screens and **512** synthetic cases. With the recurrent kernel, all 64 persistent bytes and 32 signed readouts matched as well. The synthetic set includes full Window coverage, 32 Y-valid but X-rejected sprites, then eight visible sprites.

| Measured SM83 component | Code bytes | Min M | Median M | p99 M | Max M | Stress max M |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| OBS_V2c | 5,067 | 2,242 | 3,991 | 4,286 | 4,370 | 4,759 |
| OBS_V2c and slow bands | 6,571 | 3,938 | 5,687 | 5,982 | 6,066 | **6,455** |
| One trained navigation expert | 1,836–2,432 | 2,303 | 2,991 | — | 3,075 | — |

The slow update costs exactly 1,696 M-cycles. Use offsets 0–137 for the observation, 138–201 for biased little-endian states initialized to `$8000`, 202–233 for readouts. Subtract each old biased word from `tile << 8`, rotate the borrow into bit 15 on the first shift, use arithmetic right shifts thereafter, then add the quotient back to the state. This avoids signed overflow of the 17-bit difference.

[sizing.py](../tools/haunted_scaling/sizing.py) separately emitted all 16 trained experts, **33,678 bytes total** before bank glue. All eight logits matched the integer reference on **55,296/55,296** aggregated live samples. A binary input bounds each hidden sum to ±32. Signed output accumulation propagates carry and borrow into the high byte. The expert benchmark reuses the probe's scratch page in isolation. Assign a different page when linking it with live memory. Feature preparation, router, argmax, bank switches and control scheduling are outside the expert measurement.

**These are instruction costs.** The harness has no video bus stalls, DMA or interrupt contention. Even the median extractor exceeds a single roughly 1,140 M-cycle VBlank. Snapshot OAM in a safe interval, split VRAM sampling across accessible periods, detect a changed scroll/Window configuration before publishing a mixed sample, and measure staleness. Split computation across frames with immediate physical-input priority and discard a pending action after takeover. Require a trace of per-frame work, PPU access and dropped frames before claiming continuous 60 FPS. A 100,000 M-cycle allowance averages 4,167 M-cycles over each of 24 frames, which cannot be spent in one joypad call.

### One-block Top-1 capacity model

These are **projections**, separate from the binary-input expert measurements. The calibration is the local gbllm commit `ff1a5d4`, `docs/experiments/kernel-bakeoff/kernel_bakeoff.json`, V3WeightsAsCode at 400 per mille zeros. That 2,048-weight fixture used 1,228 nonzeros, 9,013 program bytes and 11,030 measured M-cycles. Actual sparsity, row allocation, register pressure and scale arithmetic change these numbers. The assumed router is ternary. A dense arbitrary int8 router needs its own timing.

For width `d`, feed-forward width `f`, state slots `s`, experts `E` and a **32-feature** encoder input, the estimate includes the encoder, two state projections, all router scores, action head and one active FFN. The fixed slow feature extraction is budgeted in addition to those projections. Row scale storage uses two bytes per output. Four runtime banks cover control, embeddings, lookup tables and slack. Other banks allow 15,360 code/data bytes each. The formula permits splitting long matrices between banks and does not prove a particular packing.

```text
shared      = d * (32 + 2*s + E + 8)
expert      = 2*d*f
rows        = 2*d + s + E + 8
code_bytes  = ceil((shared + E*expert) * 9013/2048) + 2*(rows + E*(d+f))
extra_banks = 4 + ceil(code_bytes / 15360)
linear_M    = ceil((shared + expert) * 11030/2048)
estimated_M = linear_M + 6500 + 15000 + 32*(rows + d + f)
```

6,500 rounds up the measured extraction and slow update stress case. The additional 15,000 global and 32 per active output are engineering allowances for pooling, normalization, activation, scaling, residual, routing and bank overhead. They are unverified. Each cell gives **extra 16 KiB banks / estimated M-cycles**. MBC3 has 64 free banks (1 MiB of 2 MiB). MBC5 has 448 free (7 MiB of 8 MiB). The last column enforces both ROM and strictly less than 100,000 M-cycles, in MBC3 then MBC5 order.

| d / f / s | E = 16 | E = 32 | E = 64 | E = 128 | Largest passing E, MBC3 / MBC5 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 16 / 32 / 16 | 10 / 38,439 | 15 / 40,329 | 24 / 44,111 | 44 / 51,674 | 128 / 128 |
| 24 / 48 / 24 | 16 / 52,728 | 27 / 55,308 | 48 / 60,468 | 92 / 70,789 | 64 / 128 |
| **32 / 64 / 32** | 25 / 71,154 | **44 / 74,423** | **82 / 80,962** | 158 / 94,040 | **32 / 128** |
| 40 / 80 / 40 | 36 / 93,716 | 65 / 97,675 | 125 / 105,592 | 244 / 121,428 | 16 / 32 |
| 48 / 96 / 48 | 49 / 120,414 | 92 / 125,062 | 177 / 134,359 | 349 / 152,952 | — / — |
| 64 / 128 / 64 | 83 / 186,219 | 159 / 192,246 | 311 / 204,300 | 614 / 228,408 | — / — |
| 96 / 192 / 96 | 181 / 367,464 | 351 / 376,249 | 691 / 393,818 | 1,371 / 428,956 | — / — |
| 128 / 256 / 128 | 317 / 614,889 | 619 / 626,431 | 1,223 / 649,515 | 2,430 / 695,683 | — / — |

At **64/128/64 with 16 experts**, the 28,160 nominal active weights already project to **151,663 M-cycles for linear layers alone**. A cheaper kernel or narrower computation is required for that profile. A 32/64/32 block with 32, 64 or 128 experts touches 8,448, 9,472 or 11,520 weights respectively. Increasing the expert count still costs router work. A 128-expert build leaves only 5,960 M-cycles of estimated slack. Establish routing diversity and measure the hardened code before spending it.

## Integration recipe

Choose **B for the training loop, C for persistent state, A for choosing where to expand**. The experiments support components of this combination. There is no trained end-to-end PPO + MT4 cartridge checkpoint in this work.

1. **Version the boundary.** Add `OBS_V2c` alongside `OBS_V1` in the CPU, CUDA and SM83 specifications. Test all 138 bytes with scroll wrap, clipped Window, high sprite density, empty PP and physical-release cases. Pass the actual previous input after sticky execution. Keep WRAM on the collector/scorer side and test that changing it leaves the forward pass invariant. Both control bytes must be supplied by the driver.
2. **Make the small model explicit.** Try a single 32/64/32 block, 32 ternary router outputs on MBC3 or 64 on MBC5. Keep the V1 signed int8 activations, Q8.8 row scales, clipped normalization and GELU LUT. Budget a 256 × 4 int8 tile embedding. One candidate for 32 pooled inputs is 16 spatial channels (four quadrants × four), eight HUD channels (two pools × four), four OAM channels and four control/goal channels. Use separate cursor tests or a position-aware HUD encoder so pooling cannot erase the selected row. Inject the slow projection into the 32 state slots and test it against the learned projection. Use the measured shifts and update/rounding order. Keep a private four-byte heading, target X, target Y and validity record, a persistent visual phase and depleted-move mask. Reserve separate SRAM pages for the extractor, network scratch and driver. Retain the 16-way navigation model as a low-cost fallback until the shared FFN demonstrably beats it.
3. **Discover goals without actor flags.** In the spirit of [Ecoffet et al.](https://arxiv.org/abs/2004.12919), archive repeated stable terrain views immediately before and after major grid changes, menus and doors. Cluster by local image, OAM pose and observed predecessor, split clusters with incompatible successor sets, and keep several successful parents per cluster. Rehearse return with sticky controls and released hijacks before awarding exploration budget. Train a small visual transition classifier to replace the hand-segmented shop, nurse and award examples. Verify each latch against near-identical negative screens in a different quest phase. Preserve a reversible previous landmark for failed warps and blackouts.
4. **Expand recovery from multiple parents.** For each new region sample several hundred route, doorway, center, battle and menu anchors. Fork short, medium and 75-decision random or targeted controller sequences. Verify which actually caused a menu, map transition, low-PP move or encounter in the scorer. Branch the *student's resulting state*, try short action or skill candidates and score return **and** forward progress over a longer horizon. Retain a Pareto set of good successors for HP, PP, time and later reward. If the best immediate recovery stays poor, move the anchor back to the prior battle, heal or shop. The Misty result motivates this step.
5. **Aggregate, then refine.** Follow [DAgger](https://proceedings.mlr.press/v15/ross11a.html) by labeling states visited by the sticky student, caching recurrent burn-in from the true preceding screens. Separate held-out route blocks, resources and perturbation seeds. Supervise equivalent successful actions with a set loss such as `−log Σ_good π(a|o,h)`. The one-step counterfactual mask is only a candidate generator because matching a screen can change future RNG. Decay mentor interventions to zero. Mix recovery, milestone and uninterrupted play. For [PPO](https://arxiv.org/abs/1707.06347) use fresh on-policy samples, a training-only asymmetric critic, and mask externally controlled actions out of the actor loss. Keep the recurrent state synchronized with their visible consequences. Preserve the 40/60 hard-QAT split, inspect route load by control mode and compare the hardened greedy policy after every change. PPO refinement and a learned router remain proposed work.
6. **Gate claims by the actual test.** Use matched 32-trial branch comparisons for fast iteration, then disjoint long runs from the lab. Log arrival, control restored, resumed progress, next badge and eventual Hall of Fame separately. Run adversarial tests with doors, party swaps, save menus and repeated release while inference is in flight. Verify the linked ROM against integer logits, memory, action and cycle traces under CPU and CUDA. The final demonstration needs a single reset, physical input or external NOOP only, all eight badge bits and a new Hall of Fame registration. Avoid interpreting isolated branch wins as that demonstration.

## Reproduction

From the worktree root, supply the matching local Red ROM and point `TRACE` at the verified `target/kanto_eval.trace.json`. The tracked lab state is validated by hash. Allow roughly 4.5 GiB for the local replay cache. A C++17 compiler with OpenMP is required. The GB10 build uses CUDA sm_121. All CPU work below hides CUDA. The GPU wrapper requires the inherited lock, synchronizes and calls the repository's `share_gpu()` at a 1.4-second check threshold or earlier, and releases the lock for CPU-only phases. Maximum timed GPU segments were 0.3838 s for forks, 1.5888 s for fitting, 1.6421 s for battle evaluation and 1.5201 s for navigation. PyTorch warned that the GB10's 12.1 capability exceeded its stated 12.0 range. The CUDA emulator ran successfully and the paired parity checks above passed.

```bash
export PATH="$HOME/.blood/bin:$HOME/.local/bin:/usr/local/cuda/bin:$PATH"
uv sync --frozen
bash blood/build_rl.sh

haunted_cpu() {
    local module="$1"
    shift
    CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=5 uv run --no-sync python -m "tools.haunted_scaling.$module" "$@"
}
haunted_gpu() {
    uv run --no-sync flock --no-fork /tmp/t3-gb10-gpu.lock \
        python -m tools.haunted_scaling.gpu "$@"
}

haunted_cpu replay "${TRACE:?set TRACE to the verified trace path}"
haunted_gpu forks
haunted_cpu audit
haunted_cpu probe

haunted_gpu --train --trials 64 --horizon 192
haunted_gpu --trials 32 --horizon 1408
haunted_cpu cascade
haunted_cpu field
haunted_cpu field --latch
haunted_cpu field --pewter
haunted_cpu field --pewter --seed 8846
haunted_cpu field --east

haunted_cpu navigation nav solve
haunted_cpu navnet solve --name bc
haunted_cpu navigation nav aggregate
haunted_cpu navnet solve aggregate --name nav
haunted_cpu navigation nav evaluate
cp target/haunted_h3/evaluate_12{,_cpu}.json
haunted_gpu nav evaluate
cmp target/haunted_h3/evaluate_12{,_cpu}.json
haunted_cpu navigation nav evaluate --burst 75
haunted_cpu navigation nav escape
haunted_cpu navigation nav escape --burst 75
haunted_cpu sizing
CUDA_VISIBLE_DEVICES="" uv run --no-sync python -m pytest -q tools/haunted_scaling
```

Results live in `target/haunted_h3/`. The important JSON files are `audit`, `cycles`, `sizing`, `evaluate_{12,75}`, `escape_{12,75}`, `clean`, `dagger`, `always_a`, `cascade`, `field`, `extended`, `pewter_{777,8846}` and `east_777`. The trained local checkpoints are `bc.npz`, `nav.npz`, `battle.npz` and `cascade.npz`. They are prototype NumPy tensors, with no V1 manifest or ROM patch. The ignored cache and checkpoints can be regenerated from the commands above. No ROM, machine snapshots, private save or action tape is included in the commit.
