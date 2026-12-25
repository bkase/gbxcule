# Haunted Cartridge, Wave 1

**North2 earned two badges from power-on and reached Route 25 in PyBoy and Route 24 in Blood CPU.** The seven-expert ternary ROM played through Oak's Parcel, Viridian Forest, Pewter, Route 3, Mt. Moon and Cerulean. Both emulators ran the same ROM with seed 61. Physical inputs were fixed before boot, including repeated held SELECT. There was no state load, live host policy or physical player. The ROM has only been tested in emulation.

Results depend strongly on timing. At 1.98 million frames the selected eight PyBoy schedules yielded six Boulder Badges, four Cascade Badges and three visits to Route 24. All four Cascade runs included repeated SELECT. The clean run reached Cerulean Gym and missed Cascade. At 1.6 million frames, ten Blood CPU takeover schedules yielded seven Boulder Badges, three Cascade Badges and one visit to Route 24. These are selected timing tests. The GPU curriculum below uses independent archive starts. It totaled 20,086,016 steps over 13 recorded runs. All 151 experiment and diagnostic records are available in the [JSONL ledger](../tools/haunted_wave1/experiments.jsonl).

## Cartridges

| Checkpoint | Local ROM | SHA-256 | Reason for retaining it |
| --- | --- | --- | --- |
| [Q3](../tools/haunted_wave1/brock) | `target/haunted_brock_red.gb` | `d90bb118a2a576ad1671109100d45b95711dc78d0e7b0b16b5c5f4c4f8343628` | First native Brock success, three of four Blood CPU profiles |
| [R6](../tools/haunted_wave1/recovery) | `target/haunted_recovery_red.gb` | `f1e70fed636d9098b32cf938c6ae17c38bffb588c0bf410a3c3ddaa59380dfe0` | Shifted delivery 30/32, clean Brock and repeated SELECT success in both emulators |
| [R8](../tools/haunted_wave1/cascade) | `target/haunted_misty_red.gb` | `106fb389bba1f601b37d5ba70c722ad5fef14f02dd26623be2865c57a73f363a` | Two badges in both emulators |
| [North2](../tools/haunted_wave1/north2) | `target/haunted_wave1_red.gb`, `target/haunted_route24_red.gb` and `target/haunted_route25_red.gb` | `9cabf57bc8d77e974aebf8d8583219dab19df65f720ac30dc04affed5b27f7e2` | Seven experts, two badges and Route 25 in PyBoy |

The repository contains weights. Generate ROMs locally from the supplied English Red image (SHA-256 `5ca7ba01642a3b27b0cc0b5349b52792795b62d3ed977e98a09390659af96b7b`). R8 and North2 use seed 61. Q3 and R6 use seed 2. All use capture frame 20, sampling scale 0.17 and a 24-poll cadence. North2 uses 43 added banks, the others use 38. No runtime host, save state, privileged inputs or policy switching outside the ROM is required.

## What changed

* **Actor.** CUDA extracts exactly the 138-byte OBS_V2c vector, including the 20 compact HUD fields. Tests compare the reference on randomized hardware windows and replace every game WRAM byte. The deployed network receives composed VRAM samples, visible OAM, PPU state, its own previous action, release bit and private MT4 state. The critic, replay coordinates, reward features, tactical labels and archive indices are absent from the ROM.
* **Training reward.** In `goal="kanto"` the independent CUDA reward pays 100 per badge bit, 0.2 per distinct event-bit change from reset, 2 per additional party level, 0.5 per new map, 0.03 per new hashed location, 0.04 per damage point, 0.5 per KO, 0.75 per win, 3 per new trainer victory and 0.5 for each of the first eight Center heals from half HP or lower. Location hash collisions can undercount exploration. The scorer discards the old quest reward and keeps its own lifetime visitation table. Replay and evaluation use WRAM to score outcomes.
* **Noise.** Matched GPU cohorts run clean, 15% sticky and 15% sticky plus physical takeover. The latter waits 100–300 steps and takes over for 10–45 steps. The eight patterns include sustained or reversed walking, turns, Start and Options, idle input with SELECT held, and button mashing. Half of the patterns hold SELECT. The ghost freezes its action memory, recurrent writes and RNG during control, including idle SELECT polls. The first decision after release sees the sabotage bit.
* **RL.** A contextual bandit compares four screen-driven tactics using realized emulator returns. Separately, 8,192 sticky random walks of 40 steps expand the verified [RL archive](HAUNTED_SCALING.md) to 5,416 observed locations. The asymmetric critic estimates discounted first-arrival values with gamma 0.995 on observed directed transitions. It collapses transient coordinates during warps and gives no value to an unobserved edge. It has no terrain query, inferred neighbor graph or waypoint list. Subsequent rounds re-estimate costs on stalls and label online student trajectories between training rounds. Move cursor and menu counterfactuals supplement the measured rollouts.
* **Distillation.** The H4 prefix supplies the three original experts. Three new experts learn the journey to the first heal, the first gym and play after Brock. Sparse signed visual classifiers learned from actual screens latch the return dialogue, healing and badge sequence. The full model has width 128, FFN width 160, top-1 of six experts, one block, hard ternary projections, Q8.8 scales and integer inference. QAT uses 512 examples per new expert per update, AdamW, seed 6801, loss scale 0.21 and a sixfold LR reduction after 85% of updates. Cold starts train soft weights for 32% of updates at LR 0.009. Resumed runs use hard weights throughout at LR 0.002. The initial value, tactic and dialogue mixture is 65/27/8. Aggregation mixes 42% new labels. Native cursor and modal examples take 24% of the next mixture.
* **Recovery.** An R prefix in the experiment descriptions denotes the additional cold-boot recovery fit. The fitter uses 15 previously disconnected hidden units in the outbound expert. Three sparse margin classifiers distinguish party, Start menu and stalled A screens. They learn on 1,737 distinct observations with Adam at 0.035, 120 soft iterations and up to 750 total updates. The A-loop classifier suppresses A and lets the sampler explore.

## GPU experiments

Each cell below counts new badges in independent starts at archive indices 4559 and 12766. The three numbers are clean, sticky and sabotage successes. SPS measures all parallel machine steps per active GPU second, excluding waits for the shared lock. These trials use the archive's Bulbasaur. The native cold-boot runs usually picked Charmander.

| Run | Seeds start | Trials per profile per start | Horizon | SPS | Brock | Misty | Active expert shares 0/1/2 (and 6) |
| --- | ---: | ---: | ---: | ---: | --- | --- | --- |
| live1, Q1 | 6801 | 40 | 640 | 12,106 | 0/0/0 | 0/0/1 | 18.4/53.4/28.2% |
| live2, Q2 | 13461 | 48 | 1320 | 13,801 | 17/12/6 | 13/23/26 | 28.8/46.5/24.7% |
| holdout, Q3 | 30161 | 64 | 1536 | 16,230 | 35/28/24 | 7/30/45 | 30.1/45.9/24.0% |
| recovery64, R6 | 41143 | 64 | 1536 | 15,318 | 41/25/29 | 20/33/37 | 30.6/45.3/24.1% |
| cascade64, R8 | 51611 | 64 | 1536 | 16,867 | 36/29/20 | 25/33/41 | 30.9/44.8/24.4% |
| north64, North2 | 56117 | 64 | 1536 | 16,348 | 30/26/22 | 29/37/42 | 26.9/45.7/23.9/3.5% |

North2 ran 3,244,032 machine steps. From Forest index 1762 it won at least one battle in 64/64 in all three profiles. It reached Pewter in 33/34/32 trials. From index 4297, Boulder counts were 37/22/20. The machine logs recorded 122,285 physical actions and 305,859 sticky actions across 11 distinct curriculum starts in each noise cohort.

The first three batches captured at frame 24. R6, R8 and North2 used frame 20. All used scale 0.17. From Forest index 1762 R8 won at least one battle in 64/64 lanes in each cohort and reached Pewter in 27/30/27. From the earlier gym start 4297 the Boulder counts were 37/29/20. Across 3,244,032 steps R8 recorded 122,441 human actions and 306,683 sticky actions. The initial memory latches were reconstructed from archive screens. Subsequent actions, hidden state and RNG came entirely from the integer student.

On the Q3 holdout from Forest index 1762, at least one battle win occurred in 64/64 lanes in all three cohorts. Pewter was reached in 40/64, 34/64 and 25/64. From pre-gym index 4297 the badge counts were 39, 28 and 24. The high Cascade success under perturbation illustrates the effect of escaping repeated choices. The 7/64 clean result shows that move selection still matters.

### Diagnosis and interventions

1. **S4 and S4hud** ran 32 trials × five starts × three cohorts × 320 steps, seed 6801, capture 24 and scale 0.016, at 6,230 and 6,257 SPS. Both had 0/480 battle wins. S4hud kept the original V1 actor and logged compact HUD diagnostics separately. In the clean Brock cohort the actor chose Down 3,352 times on the main menu. It never confirmed a move and dealt no damage. Expert 7 received 64.3% of active decisions.
2. **arms** ran 1,305,600 steps at 13,817 SPS, 20 trials per context, tactic and cohort with horizon 1088. Tackle, Leech Seed then Tackle, Leech Seed plus three Growls then Tackle, and Vine Whip scored 0/0/20/0 clean, 0/3/19/2 sticky and 0/5/17/7 sabotage Brock battle wins. Vine Whip won 20/20 in all three late-gym cohorts. These counts end at the battle outcome. The teacher selected arms 0, 0, 0, 2 and 3 by mean return for starts 1047, 2047, 2905, 4559 and 12766.
3. **walk** ran 327,680 steps at 35,615 SPS with direction persistence 0.55 and movement probability 0.84. The first critic had shortcuts from warp map changes preceding coordinate updates. Collapsing the delayed transition before fitting produced 2,058, 809 and 3,142 unique examples. The initial cue search used 600 batches of 192 candidates. The badge fit added earlier walk negatives and 1,500 batches. A sign error at V2c index 47 caused Q1 to advance early. Q1b repaired the sign without retraining, then Q1c restored the original sampling scale.
4. **Q2 → Q3** isolated the starter mismatch. Q2 reached the gym in seven native runs and lost every one. Teaching the cursor to reach Ember on the cartridge's Scratch/Growl/Ember screens produced five badges in eight. An exhausted Ember caused a repeated “No PP” dialogue. **Q4** tried escaping based on the opponent prefix. It repeatedly tried to run from trainers. **Q5** removed that rule, switched between usable attacks, and reached the cave on all six badge runs.
5. **Q6** trained mixed Fight/Run labels on actual wild and trainer screens and included successful interaction poses. Repeated collisions in the cave identified conflicting transitions before the fossil encounter. **Q7** penalized arrivals at observed traps by 0.85 and stalled actions by 0.7 after 20 failures. Shift 18 reached Cerulean at frame 442,452 and its gym at 448,476. The level-24 starter lost to Misty. The extended 1.7-million-frame runs reached the gym again, including under held SELECT, and failed to earn Cascade. R7 exhausted Rage after replacing Scratch.
6. **Q8** added 7.5% relative weight on the final observed Center visit. R8 entered the Center but turned back before nursing. **Q9** added Rage cursor examples. R9 repeatedly stalled on Route 4 after clearing the cave. **Q10** relabeled real Center detours using the visible orientation on arrival and exit. **Q11** resumed Q7 and restricted collision costs to the earlier trajectories, testing whether later penalties damaged generalization.

## Native runs and experimental record

The table counts milestone reaches across each entire batch. The physical inputs are fixed before boot. A number shifts each H4 takeover group by an independent seeded offset in ±12 frames. A hold profile adds 120 frames of SELECT then 120 frames of SELECT+Right every 10,700 frames starting at 45,000. The original select profile starts at 27,000. Actor seed 2 stays fixed unless a seed is specified. The cascadeShift and north batches use seed 61. Native SPS counts committed decisions per wall second across processes. Different caps and worker counts limit direct comparisons.

| Trial | Frame cap | N | Delivery | Forest | Pewter | Brock | Moon | Cerulean | SPS |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| baseline | 60k | 5 | 5 | 0 | 0 | 0 | 0 | 0 | 3658 |
| baseline32 | 100k | 32 | 26 | 0 | 0 | 0 | 0 | 0 | 3517 |
| q1eval | 120k | 6 | 5 | 4 | 1 | 0 | 0 | 0 | 4676 |
| q1b, scale 0.121 | 190k | 8 | 5 | 1 | 0 | 0 | 0 | 0 | 4350 |
| q1c, scale 0.17 | 210k | 8 | 8 | 7 | 2 | 0 | 0 | 0 | 4555 |
| q2eval | 240k | 8 | 7 | 7 | 7 | 0 | 0 | 0 | 5485 |
| q3eval | 280k | 8 | 7 | 7 | 6 | 5 | 3 | 0 | 4746 |
| q3hold | 210k | 8 | 8 | 8 | 6 | 5 | 3 | 0 | 4086 |
| q3stress | 100k | 32 | 26 | 26 | 14 | 0 | 0 | 0 | 2631 |
| q4eval | 380k | 9 | 8 | 8 | 8 | 8 | 0 | 0 | 5664 |
| q5eval | 470k | 9 | 8 | 8 | 7 | 6 | 6 | 0 | 3644 |
| q6eval | 640k | 9 | 8 | 8 | 7 | 6 | 5 | 0 | 3228 |
| r6stress | 100k | 32 | 30 | 30 | 20 | 1 | 0 | 0 | 4658 |
| r6eval | 430k | 9 | 8 | 8 | 8 | 7 | 7 | 0 | 1797 |
| q7eval | 580k | 9 | 8 | 7 | 7 | 5 | 4 | 1 | 3069 |
| q7long | 1700k | 3 | 3 | 3 | 2 | 2 | 2 | 2 | 1077 |
| r7eval | 850k | 8 | 7 | 7 | 6 | 4 | 4 | 1 | 2913 |
| r8eval | 720k | 8 | 7 | 7 | 7 | 6 | 6 | 1 | 2342 |
| r9eval | 770k | 8 | 6 | 6 | 5 | 4 | 4 | 0 | 3012 |
| r10eval | 830k | 8 | 7 | 7 | 7 | 7 | 5 | 0 | 3202 |
| r11eval | 790k | 8 | 7 | 7 | 6 | 4 | 2 | 0 | 2283 |
| r6seed61 | 220k | 2 | 2 | 2 | 2 | 2 | 2 | 0 | 531 |
| r6seed62 | 220k | 2 | 2 | 2 | 1 | 1 | 1 | 0 | 708 |
| r6seed63 | 220k | 2 | 2 | 2 | 2 | 2 | 2 | 0 | 536 |
| r6seed64 | 220k | 2 | 2 | 2 | 2 | 2 | 2 | 0 | 538 |
| r8seed61 | 860k | 2 | 2 | 2 | 2 | 2 | 2 | 1 | 496 |
| r8seed62 | 860k | 2 | 2 | 2 | 1 | 1 | 1 | 0 | 523 |
| r8seed63 | 860k | 2 | 2 | 2 | 2 | 2 | 2 | 0 | 514 |
| r8seed64 | 860k | 2 | 2 | 2 | 2 | 2 | 2 | 0 | 544 |
| cascadeShift | 860k | 6 | 5 | 5 | 5 | 5 | 5 | 2 | 3420 |
| northEval | 1100k | 8 | 6 | 6 | 6 | 6 | 5 | 2 | 5594 |
| north2Eval | 1600k | 8 | 8 | 8 | 7 | 3 | 3 | 3 | 5426 |
| northExtra | 1980k | 8 | 7 | 7 | 7 | 6 | 6 | 6 | 3390 |
| northLong | 2800k | 5 | 5 | 5 | 5 | 5 | 5 | 5 | 2783 |
| north3Eval | 2350k | 5 | 5 | 5 | 5 | 5 | 5 | 5 | 3534 |

**Seed and schedule sensitivity.** R6 at seed 2 earned Boulder on clean, three of three shifted button sequences and three of four shifted sequences with repeated SELECT. The unshifted early SELECT sequence stalled in the lab after pickup. Across four additional seeds 61–64, all four clean and three of four hold18 trials earned Boulder and reached Mt. Moon within 220,000 frames. The R6 timing sweep reproduced the original 11, 18 and 30 cases and delivered in all three. On the original 16 distinct party screens the greedy action switched from A on every screen to B on every screen. All 27 Start menu screens now choose B. On the three variants of the repeated outdoor A loop, A dropped from three choices to zero. The first diagnostic took the final frame after a rare turn and missed the modal loop. The repeated-screen diagnostic corrected that sampling error. Two other schedules stalled in Pallet, tracked under bd-swna. The very first recovery fit failed to separate one variant of the outdoor loop. Grouping identical backgrounds before fitting fixed the zero margin.

### Power-on milestones

R8 with seeds 61–64 earned Boulder in 4/4 clean and 3/4 hold18 PyBoy runs. Cascade counts were 0/4 clean and 1/4 hold18. Seed 61 was selected after that sweep. Its six additional schedules were select, 11, 18, 30, hold11 and hold30. Together with clean and hold18, the selected ROM reached Boulder in 1/1 clean and 6/7 perturbed trials, Cerulean in 0/1 and 3/7, and Cascade in 0/1 and 1/7. These are descriptive counts on selected schedules. The verified replay of the same input stream adds no independent trial.

| First observed milestone, in frames | North2 PyBoy hold22 | North2 Blood hold6 | R8 PyBoy hold18 | R8 Blood hold6 |
| --- | ---: | ---: | ---: | ---: |
| Parcel pickup | 21,128 | 22,016 | 22,172 | 19,624 |
| Delivered | 28,500 | 31,028 | 31,116 | 29,088 |
| Route 2 | 32,724 | 43,856 | 37,668 | 38,096 |
| Viridian Forest | 36,876 | 49,384 | 41,892 | 40,184 |
| Pewter | 98,240 | 90,368 | 99,048 | 62,800 |
| Pewter Center | 99,280 | 90,880 | 99,520 | 63,276 |
| Pewter Gym | 101,808 | 93,456 | 102,368 | 66,012 |
| Boulder | **126,240** | **125,184** | **139,652** | **118,920** |
| Route 3 | 128,836 | 129,332 | 144,248 | 122,460 |
| Route 4 | 169,944 | 176,284 | 190,512 | 186,564 |
| Mt. Moon 1F | 170,860 | 177,008 | 191,236 | 187,516 |
| Mt. Moon B1F | 217,364 | 215,788 | 212,380 | 218,180 |
| Mt. Moon B2F | 225,796 | 245,912 | 215,744 | 219,212 |
| Cerulean | 1,509,192 | 1,039,640 | 472,248 | 939,108 |
| Cerulean Center | — | — | 473,588 | 1,137,232 |
| Cerulean Gym | 1,511,944 | 1,041,356 | 485,976 | 941,732 |
| Cascade | **1,912,800** | **1,056,204** | **713,496** | **1,470,712** |
| Route 24 | 1,922,856 | 1,066,240 | — | — |
| Route 25 | 2,060,540 | — | — | — |

The scorer sampled every four frames. For R8 the separate decision-only recordings saw Cascade 12 frames later in PyBoy and nine frames later in Blood. The R8 PyBoy run entered the gym 25 times. The starter reached level 30 in PyBoy and 33 in Blood. After the award the PyBoy recording contained 4,489 more decisions at the same location, with 4,458 A and 31 Left. The fitted six-expert policy ended its training curriculum at the award.

Blood CPU had 2/5 Boulder wins at 240k frames (select and hold11). Both reached Mt. Moon and stayed there through 860k. Clean reached the Pewter Center but missed Boulder, and hold18 missed three-route coverage. Over 16 further hold schedules (0–16 excluding 11) capped at 960k, 15 delivered, 10 reached Pewter, eight won Boulder, two entered Cerulean Gym and none won Cascade. The sparse verifier checked 488,723 decisions at 683–1,206 decisions/s. Hold4 stalled with insufficient routing coverage. A 1.6M follow-up extended hold5 and hold6 and added hold17 and hold19–25. Ten delivered, eight reached Pewter, seven won Boulder and entered Cerulean Gym, and one earned Cascade. These ten trials include two selected extensions. They verified 496,867 decisions at 734–1,043 decisions/s.

An interrupted Q7 temperature experiment used scale 0.145 and eight schedules capped at 1.18M frames. Only six action arrays survived. Four of those visited Cerulean Gym. No complete badge or timing summary survived. The JSONL marks this trial partial. Three R8 clean arrays for seeds 61–63 were also lost during interruption, after their score records were written. The two-badge physical input streams can be reconstructed and are pinned by SHA-256 in the tests.

### Post-Cascade experiment

**Can a seventh expert leave the gym while preserving the power-on prefix?** The latewalk cohort sampled 6,144 archive starts between badges two and three with seed 6997, the original walk distribution and 48 steps per lane. It visited 2,945 locations at 31,642 SPS. The critic combined these transitions with the archive to value first arrival at the third newly discovered map after Cascade. Two stale warp positions had no incoming edges. The first confirmed arrival gave positive value to 7,782 earlier steps. A visual latch learned from archive and R8 award screens used 1,000 batches of 192 candidates at seed 831. Its best negative score was −3. The router uses this screen score and private state exclusively.

North trained for 3,000 updates with seed 7011 at 225,179 examples/s. Its batch of 512 used 45% archived movement, 24% exploratory movement, 16% menus, 7% dialogue and 8% fire-starter attacks. Its first eight native trials won six Boulder Badges but zero Cascade Badges. Expert 6 fired early on two schedules, once in Pewter and once in the cave. The second detector used 1,800 batches at seed 832 and all 483,216 earlier screens including northEval and cascadeShift. The best negative score was −6. North2 resumed hard QAT for 1,400 updates at 198,102 examples/s, downweighted observed stalled actions and changed the movement mixture to 34% archive, 15% exploration and 20% online DAgger. No early activations occurred in the next eight PyBoy trials. Boot timing changed, and just three reached Cerulean. None earned Cascade.

| GPU run | First seed | Steps per lane | SPS | Active experts 0/6 | Cascade from 12766 | Exit gym from 13263 | Route 25 from 17722 |
| --- | ---: | ---: | ---: | --- | --- | --- | --- |
| northLive | 62871 | 912 | 9,127 | 6.7/93.3% | 11/14/13 | 24/24/24 | 24/24/24 |
| northHoldValid | 63901 | 1536 | 9,393 | 5.9/94.1% | 9/14/14 | 24/24/24 | 3/3/9 |

The counts are out of 24 per profile, in clean, sticky and sabotage order. Index 13263 begins after the award. Index 17722 begins on Route 24. From the earlier award dialogue at 13224, one North2 sabotage trial earned Cascade and reached Route 24. Subsequent rival battles and repeated collisions still limited progress. These are independent curriculum trials. The first North2 holdout launch requested seed 65731, outside the 16-bit domain. The first sample failed before any steps were recorded. Range validation now runs before GPU allocation.

The same ten 1.6M-frame Blood schedules used for R8 gave North2 ten deliveries, seven Boulder Badges, six visits to Cerulean Gym and three Cascade Badges. Hold6 reached Route 24 at decision sample 1,066,257. The expert added for the post-award period received 37.01% of this run's decisions. The other two wins occurred at 1,593,555 (hold21) and 1,588,057 (hold22). All ten trials passed conformance, totaling 496,874 decisions at 551–961 decisions/s. This comparison uses selected inputs. Three wins are too few to establish a general success rate.

On extension to 1.98M frames the three Blood winners retained Cascade. Hold6 and hold21 reached Route 24. Hold22 stayed in Cerulean. In PyBoy the longer northExtra batch included clean, select and hold18 from north2Eval, plus five new schedules. On select, hold6 and hold22 the agent reached Route 24. Hold18 earned Cascade and stayed in Cerulean. Hold21 activated expert 6 prematurely in Pewter. Hold7 stalled before pickup and hold25 did not win the second badge. The clean run earned Boulder. The perturbed runs earned 5/7 Boulder, 4/7 Cascade and 3/7 Route 24. These schedules overlap earlier batches, so their counts should be interpreted separately.

Extending the clean and four Cascade schedules to 2.8M frames (northLong) brought hold22 to Route 25 at the first decision sample after frame 2,060,540. Its other four runs ended in Mt. Moon, Cerulean or Route 24. All four badge-two winners repeatedly pressed A on a depleted move. From 2.08M to 2.8M, all 24,833 additional hold22 decisions were A during a trainer battle. This is tracked by bd-2lzb. The two earlier party-screen and Forest issues bd-anm7 and bd-3h8u and the gym exit issue bd-1yra are closed.

**North3** resumed North2 for 1,000 hard updates with the same seed and LR at 143,514 examples/s. It allocated 6% probability to 57 compressed menu examples from northLong and counterfactual cursor shifts. Greedy Down on four observed depleted move screens improved from 0/4 to 3/4. The remaining attack on hold6 beat Down by one raw logit. On the same five power-on schedules capped at 2.35M frames, North3 kept four Cascade wins and three Route 24 visits. None reached Route 25. The four winners left the A loop but then repeated Up in Pewter or on Route 24. On the matched hold22 schedule North2 reached Route 25 before the same cap. North2 is the release checkpoint.

Hold7's 16-bit decision counter wrapped to 2,489 after 68,025 commitments. The correction is recorded in the append-only log. Aggregate SPS, cost and expert shares already used the full counts. The batch scorer now counts all observed commitments. Keep individual reference verification runs below 65,536 decisions because the shared reference checks consecutive counts without wrapping.

### Verification

The verifier observes the live cartridge at Joypad return and recomputes the integer logits, route, action, RNG and private state. The PyBoy probe additionally compares the captured observation and checks driver register and memory preservation. The test-only Blood build in a temporary directory adds SELECT and SELECT+Right to the input alphabet. It records physical buttons before the SM83 trampoline and snapshots the committed SRAM on return. It makes no controller decisions.

The initial Blood frame-boundary reader sometimes sampled a partial commit. Two subsequent attempts missed instructions inside optimized register runs. Stopping the fast path at both Joypad boundaries and sampling at fetch fixed the discrepancy. These instrumentation failures have no success-rate denominator. The short Q3 Blood smoke test saw 1,452 decisions. The corresponding PyBoy smoke test (1,460 decisions) and Blood hold18 (7,294 decisions) failed the three-route coverage check. Rechecking with separate coverage accounting distinguishes a policy stall from an integer mismatch.

| Cartridge | Emulator | Profile | Frames | Verified decisions | Boulder frame | Mean active M-cycles |
| --- | --- | --- | ---: | ---: | ---: | ---: |
| Q3 | PyBoy | hold18 | 165000 | 5411 | 119448 | 103668.83 |
| Q3 | Blood | select | 210000 | 6903 | 168636 | 104133.15 |
| Q3 | Blood | hold11 | 210000 | 6947 | 130540 | 107021.95 |
| Q3 | Blood | hold30 | 210000 | 6914 | 155608 | 106731.22 |
| R6 | PyBoy | hold18 | 170000 | 5517 | 117900 | 106808.87 |
| R6 | Blood | hold18 | 210000 | 6714 | 113092 | 110156.68 |
| R6 | Blood | select | 210000 | 6801 | — | 106071.28 |
| R6 | Blood | hold11 | 210000 | 6996 | — | 108975.84 |
| R6 | Blood | hold30, insufficient routes | 210000 | 7107 | — | 92074.95 |
| R8 | PyBoy, all memory checks | hold18 | 148000 | 4826 | 139652 | 103210.55 |
| R8 | PyBoy, every capture and return | hold18 | 860000 | 26599 | 139652 | 117831.80 |
| R8 | Blood, full frame trace | hold6 | 1481000 | 45759 | 118920 | 120205.25 |
| R8 | Blood, decisions and takeovers | hold6 | 1600000 | 49407 | 118929 | 120145.39 |
| North2 | PyBoy, every capture and return | hold18 | 920000 | 28057 | 137388 | 119354.50 |
| North2 | PyBoy, every capture and return | hold22 | 1980000 | 59842 | 126240 | 120475.98 |
| North2 | PyBoy, every capture and return | hold22 | 2080000 | 62767 | 126240 | 119522.45 |
| North2 | Blood, full frame trace | hold6 | 1100000 | 33405 | 125184 | 118990.00 |
| North2 | Blood, decisions and takeovers | hold6 | 1980000 | 63754 | 125194 | 111372.03 |
| North2 | Blood, decisions and takeovers | hold21 | 1980000 | 61559 | 121908 | 116973.44 |
| North2 | Blood, decisions and takeovers | hold22 | 1980000 | 61839 | 142680 | 116657.01 |

The extended North2 hold22 verification reached Route 25 with 62,767 verified decisions, 62,858 captures, 3,798,878 register checks, 45,840 frames of held SELECT and 199 releases. The mean full cost was 135,868.98 M-cycles with a maximum of 146,080. The [decision trace](../tools/haunted_wave1/traces/poweron_northLong_hold22_2080000.npz) ends at 2.08M frames. Its first Route 25 decision sample was at 2,060,560. The remainder of the 2.8M trial was scored by the batch runner.

North2's PyBoy hold22 run through Route 24 included 59,926 captures and 3,618,477 register checks. Mean and maximum full costs were 136,808.82 and 146,080 M-cycles. It recorded 43,440 held SELECT frames and 189 releases. The Blood hold6 full verifier recorded 23,748 held SELECT polls and 107 releases.

For R8 the full PyBoy probe compared WRAM, VRAM and OAM on every slice through Brock. The long probe omitted bulk memory comparisons between captures. It verified 26,634 screen captures, 1,394,855 register restorations, 18,480 frames of held SELECT and 85 releases. The mean and maximum full costs were 132,426.53 and 145,617 M-cycles. Active expert shares in order 0–5 were 82.91%, 4.97%, 8.61%, 1.06%, 1.74% and 0.71%. The full Blood trace saw 32,380 held SELECT polls and 143 releases. The 1.6M trace saw 35,020 and 154. The scratch Blood sparse trace streams physical takeovers and committed decisions. A 178k hold11 cross-check verified 5,876 decisions with the same Boulder outcome as the frame trace.

PyBoy measured Q3 mean/maximum full costs of 117,655.17/139,535 M-cycles, 5,420 captures and 271,567 restoration checks. R6 took 120,956.34/141,847 M-cycles with 5,525 captures and 281,012 restoration checks. Blood uses a DIV estimate in 64-M-cycle units. R6's hold18 trials covered 2,880 PyBoy frames and 3,837 Blood polls under held SELECT, and reached the cave at frames 162,668 and 166,860. Both emulators observed SELECT alone and with Right. Profile names use backend-specific early physical inputs inherited from H4. Absolute frame numbers can differ.

### Native profile breakdown

Each numerator counts successes out of the schedules in that column. Physical includes any scheduled takeover, including profiles with held SELECT. Sticky noise was injected on GPU only. The cost column is the active DIV estimate in M-cycles. Shares are percentages in ascending expert order. North-prefixed trials have seven experts.

| Batch | Clean Boulder | Physical Boulder | Clean Cascade | Physical Cascade | Mean cost | Expert shares (%) |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| baseline | 0/1 | 0/4 | 0/1 | 0/4 | — | 13.8/20.9/65.3 |
| baseline32 | — | 0/32 | — | 0/32 | — | 9.3/25.5/65.2 |
| q1eval | 0/1 | 0/5 | 0/1 | 0/5 | — | 0.9/0.0/62.3/7.4/25.3/4.2 |
| q1b | 0/1 | 0/7 | 0/1 | 0/7 | — | 0.0/0.0/52.5/5.4/40.5/1.6 |
| q1c | 0/1 | 0/7 | 0/1 | 0/7 | — | 0.0/11.9/66.9/4.2/14.5/2.6 |
| q2eval | 0/1 | 0/7 | 0/1 | 0/7 | — | 1.8/50.2/25.1/3.8/17.1/2.0 |
| q3eval | 0/1 | 5/7 | 0/1 | 0/7 | — | 33.1/8.0/37.4/3.7/16.3/1.7 |
| q3hold | — | 5/8 | — | 0/8 | — | 18.4/18.5/49.3/5.0/6.2/2.6 |
| q4eval | 1/1 | 7/8 | 0/1 | 0/8 | — | 51.1/16.9/14.4/2.3/14.1/1.3 |
| q3stress | — | 0/32 | — | 0/32 | — | 0.1/5.9/51.0/10.4/28.2/4.4 |
| q5eval | 0/1 | 6/8 | 0/1 | 0/8 | — | 45.5/7.6/29.4/2.5/13.9/1.1 |
| q6eval | 1/1 | 5/8 | 0/1 | 0/8 | — | 57.5/6.2/19.1/1.5/14.7/1.1 |
| r6stress | — | 1/32 | — | 0/32 | — | 0.2/15.3/51.7/12.8/14.7/5.4 |
| q7eval | 0/1 | 5/8 | 0/1 | 0/8 | 109,968 | 48.7/15.3/18.9/1.5/14.4/1.1 |
| r6eval | 1/1 | 6/8 | 0/1 | 0/8 | 109,996 | 59.9/9.3/14.0/2.2/3.1/11.5 |
| r7eval | 1/1 | 3/7 | 0/1 | 0/7 | 110,230 | 51.4/16.3/18.0/1.1/1.5/11.7 |
| r8eval | 0/1 | 6/7 | 0/1 | 0/7 | 113,734 | 71.0/5.8/7.9/1.3/1.8/12.2 |
| q7long | — | 2/3 | — | 0/3 | 116,711 | 60.3/1.9/35.9/0.8/0.8/0.4 |
| r9eval | 1/1 | 3/7 | 0/1 | 0/7 | 109,961 | 48.9/4.3/16.3/1.5/15.9/13.2 |
| r10eval | 1/1 | 6/7 | 0/1 | 0/7 | 116,240 | 74.2/4.8/6.6/1.1/1.5/11.8 |
| r6seed62 | 1/1 | 0/1 | 0/1 | 0/1 | 107,357 | 12.2/15.4/60.4/4.0/6.3/1.8 |
| r6seed63 | 1/1 | 1/1 | 0/1 | 0/1 | 108,035 | 31.8/20.0/35.3/4.0/5.9/3.0 |
| r6seed61 | 1/1 | 1/1 | 0/1 | 0/1 | 108,972 | 38.4/16.7/31.7/4.1/6.6/2.4 |
| r6seed64 | 1/1 | 1/1 | 0/1 | 0/1 | 105,612 | 27.8/35.7/23.6/3.9/7.0/2.0 |
| r11eval | 1/1 | 3/7 | 0/1 | 0/7 | 109,069 | 47.5/17.7/19.5/1.2/1.7/12.4 |
| r8seed64 | 1/1 | 1/1 | 0/1 | 0/1 | 117,649 | 80.2/9.8/6.5/1.1/1.9/0.5 |
| r8seed62 | 1/1 | 0/1 | 0/1 | 0/1 | 114,395 | 39.0/4.0/53.8/1.0/1.6/0.5 |
| r8seed63 | 1/1 | 1/1 | 0/1 | 0/1 | 118,850 | 82.1/5.3/9.3/1.1/1.6/0.8 |
| r8seed61 | 1/1 | 1/1 | 0/1 | 1/1 | 118,533 | 83.7/4.4/8.4/1.1/1.8/0.6 |
| cascadeShift | — | 5/6 | — | 0/6 | 113,736 | 66.3/4.3/7.6/1.0/20.2/0.6 |
| northEval | 1/1 | 5/7 | 0/1 | 0/7 | 108,808 | 46.6/4.9/4.4/0.8/27.0/0.4/15.8 |
| north2Eval | 1/1 | 2/7 | 0/1 | 0/7 | 108,045 | 31.5/51.5/15.3/0.5/0.8/0.4/0.0 |
| northExtra | 1/1 | 5/7 | 0/1 | 4/7 | 113,554 | 63.6/1.6/3.6/0.5/14.3/0.3/16.2 |
| northLong | 1/1 | 4/4 | 0/1 | 4/4 | 115,552 | 64.1/1.6/2.8/0.3/0.5/0.2/30.6 |
| north3Eval | 1/1 | 4/4 | 0/1 | 4/4 | 117,586 | 75.4/1.9/3.4/0.4/0.7/0.3/17.9 |

### Fit ledger

| Model | Warm start | Updates | Examples/s | Added data or change |
| --- | --- | ---: | ---: | --- |
| Q1 | H4 | 4000 | 394132 | First-arrival Q and winning tactic |
| Q2 | H4 | 4600 | 366968 | live1 aggregation, corrected visual gate |
| Q3 | Q2 | 1500 | 387562 | q2eval, freeze first new expert |
| Q4 | Q3 | 1700 | 262296 | live1+live2, q2eval/q3eval/q3hold, flee |
| Q5 | Q3 | 2200 | 305375 | add q4eval, remove flee |
| Q6 | Q5 | 1900 | 291965 | q2eval/q3eval/q3hold/q5eval, mixed escape |
| Q7 | Q6 | 1800 | 335830 | add q6eval, collision penalties |
| Q8 | Q7 | 1650 | 287322 | add q7eval, healing value |
| Q9 | Q8 | 1700 | 230650 | add r7eval, include Rage |
| Q10 | Q9 | 1600 | 275186 | add r8eval, include Center detours |
| Q11 | Q7 | 1100 | 253316 | Q9 data, Q7 collisions, include detours |

Q4 through Q11 froze the first two new experts on export. R6 through R11 use the same cold-boot fit on q3stress and q3eval. Costs, per-profile marks, route frequencies, exact flags, optimizer settings, seed ranges and full anchor outcomes are in [the JSONL snapshot](../tools/haunted_wave1/experiments.jsonl). The live append-only log is `target/haunted_experiments/wave1_log.jsonl`. Nulls indicate unmeasured or inapplicable quantities. Early batch evaluations had no M-cycle meter. The standalone verification runs above measured the promoted ROMs separately. The JSONL includes retrospective records for the abandoned probes, failed fits and interrupted recordings. Q4 used the flee heuristic before it had an explicit flag.

## Reproduction

Run from the repository root. The native checks need the local Red image. Training additionally needs the [H3 machine archive](HAUNTED_SCALING.md) reconstructed from the verified Kanto trace, the tracked lab state and the local S4 checkpoint for its historical comparison. The GPU entry point inherits the exclusive lock, releases it for imports and CPU work, and synchronizes and yields with `share_gpu()` at a 1.5-second threshold. The largest recorded GPU interval during training and evaluation was 2.916 seconds. PyTorch warned that the GB10's 12.1 capability exceeded its listed 12.0 range. The parity tests and runs completed.

```sh
export PATH="$HOME/.blood/bin:$HOME/.local/bin:/usr/local/cuda/bin:$PATH"
export GBXCULE_SKIP_WARP_WARMUP=1 OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1
uv sync --frozen
bash blood/build_rl.sh
bash tools/haunted_wave1/build_cpu.sh
run_wave1_gpu() {
    uv run --no-sync flock --no-fork /tmp/t3-gb10-gpu.lock python -um tools.haunted_wave1.gpu "$@"
}
uv run --no-sync python -m pytest -q tests/test_haunted_rl.py -k 'not cuda'
run_wave1_gpu test
uv run --no-sync python -m tools.haunted_wave1.verify tools/haunted_wave1/brock \
    --backend pyboy --profile hold18 --frames 165000 --out target/haunted_brock_red.gb
uv run --no-sync python -m tools.haunted_wave1.verify tools/haunted_wave1/brock \
    --backend blood --profile select --frames 210000 --out target/haunted_brock_red.gb
uv run --no-sync python -m tools.haunted_wave1.verify tools/haunted_wave1/recovery \
    --backend pyboy --profile hold18 --frames 170000 --out target/haunted_recovery_red.gb
uv run --no-sync python -m tools.haunted_wave1.verify tools/haunted_wave1/recovery \
    --backend blood --profile hold18 --frames 210000 --out target/haunted_recovery_red.gb
uv run --no-sync python -m tools.haunted_wave1.verify tools/haunted_wave1/cascade \
    --seed 61 --backend pyboy --profile hold18 --frames 148000 --out target/haunted_misty_red.gb
uv run --no-sync python -m tools.haunted_wave1.verify tools/haunted_wave1/cascade \
    --seed 61 --backend pyboy --profile hold18 --frames 860000 --polls-only --out target/haunted_misty_red.gb
uv run --no-sync python -m tools.haunted_wave1.verify tools/haunted_wave1/cascade \
    --seed 61 --backend blood --profile hold6 --frames 1481000 --out target/haunted_misty_red.gb
uv run --no-sync python -m tools.haunted_wave1.verify tools/haunted_wave1/cascade \
    --seed 61 --backend blood --profile hold6 --frames 1600000 --sparse-trace --out target/haunted_misty_red.gb
uv run --no-sync python -m tools.haunted_wave1.verify tools/haunted_wave1/north2 \
    --seed 61 --backend blood --profile hold6 --frames 1100000 --out target/haunted_route24_red.gb
uv run --no-sync python -m tools.haunted_wave1.verify tools/haunted_wave1/north2 \
    --seed 61 --backend pyboy --profile hold18 --frames 920000 --polls-only --out target/haunted_route24_red.gb
uv run --no-sync python -m tools.haunted_wave1.verify tools/haunted_wave1/north2 \
    --seed 61 --backend pyboy --profile hold22 --frames 1980000 --polls-only --out target/haunted_wave1_red.gb
uv run --no-sync python -m tools.haunted_wave1.verify tools/haunted_wave1/north2 \
    --seed 61 --backend pyboy --profile hold22 --frames 2080000 --polls-only --out target/haunted_route25_red.gb
```

To retrain, first build the archive and collect real transitions. Run CPU compilation outside the lock. Native recordings are needed for the next DAgger fit.

```sh
uv run --no-sync python -m tools.haunted_scaling.replay "$TRACE"
run_wave1_gpu s4 --name s4hud --horizon 320 --trials 32
run_wave1_gpu collect --name walk --trials 8192 --horizon 40 --period 1
run_wave1_gpu bandit --name arms --trials 20 --horizon 1088
uv run --no-sync python -m tools.haunted_wave1.critic
uv run --no-sync python -m tools.haunted_wave1.native --name baseline --record --frames 60000
uv run --no-sync python -m tools.haunted_wave1.cues
run_wave1_gpu train --name q1 --updates 4000
root=target/haunted_experiments
run_wave1_gpu eval --name live1 --checkpoint "$root/q1" --scale .17 --horizon 640 --trials 40 --period 3
run_wave1_gpu train --name q2 --updates 4600 --aggregate live1
uv run --no-sync python -m tools.haunted_wave1.native "$root/q2" --name q2eval \
    --record --frames 240000 --profiles clean select 11 18 30 6 9 26 --jobs 8
run_wave1_gpu train --name q3 --resume q2 --updates 1500 --freeze-first --aggregate live1 --native q2eval
run_wave1_gpu eval --name live2 --checkpoint "$root/q2" --scale .17 --seed 13461 --horizon 1320 --trials 48
run_wave1_gpu eval --name holdout --checkpoint tools/haunted_wave1/brock --scale .17 --seed 30161 --horizon 1536 --trials 64
run_wave1_gpu eval --name recovery64 --checkpoint tools/haunted_wave1/recovery --scale .17 --seed 41143 --capture 20 --horizon 1536 --trials 64
run_wave1_gpu eval --name cascade64 --checkpoint tools/haunted_wave1/cascade --scale .17 --seed 51611 --capture 20 --horizon 1536 --trials 64
run_wave1_gpu eval --name north64 --checkpoint tools/haunted_wave1/north2 --scale .17 --seed 56117 --capture 20 --horizon 1536 --trials 64
```

The retraining commands use the corrected gate from the outset. Historical live1 used the original Q1, so reruns can produce different trajectories. The checked-in tensors reproduce the reported ROMs exactly. Use the fit ledger and per-run flags for later variants, followed by `python -m tools.haunted_wave1.recover` through uv on the selected Q checkpoint.

For the later fits, keep the captures from each evaluation. Q3 can also be loaded directly from `tools/haunted_wave1/brock` for the native recordings. Resuming QAT needs the optimizer input weights saved by training, including `q3.pt`.

```sh
wave1_record() {
    uv run --no-sync python -m tools.haunted_wave1.native "$root/$1" --name "$2" \
        --record --frames "$3" --jobs 8 --profiles clean select 11 18 30 hold0 hold11 hold18 hold30
}
wave1_fit() {
    run_wave1_gpu train --freeze-first --east --aggregate live1 live2 "$@"
}
uv run --no-sync python -m tools.haunted_wave1.native "$root/q3" --name q3eval \
    --record --frames 280000 --profiles clean select 11 18 30 6 9 26 --jobs 8
uv run --no-sync python -m tools.haunted_wave1.native "$root/q3" --name q3hold \
    --record --frames 210000 --profiles hold11 hold18 hold30 hold6 hold9 hold26 hold4 hold0 --jobs 8
uv run --no-sync python -m tools.haunted_wave1.native "$root/q3" --name q3stress \
    --record --frames 100000 --profiles $(seq 0 31) --jobs 5
wave1_fit --name q4 --resume q3 --updates 1700 --flee --native q2eval q3eval q3hold
wave1_record q4 q4eval 380000
wave1_fit --name q5 --resume q3 --updates 2200 --native q2eval q3eval q3hold q4eval
wave1_record q5 q5eval 470000
wave1_fit --name q6 --resume q5 --updates 1900 --conserve --native q2eval q3eval q3hold q5eval
wave1_record q6 q6eval 640000
wave1_fit --name q7 --resume q6 --updates 1800 --conserve --refit --native q2eval q3eval q3hold q5eval q6eval
wave1_record q7 q7eval 580000
wave1_fit --name q8 --resume q7 --updates 1650 --conserve --refit --rest --native q2eval q3eval q3hold q5eval q6eval q7eval
uv run --no-sync python -m tools.haunted_wave1.recover "$root/q8" --name r8
uv run --no-sync python -m tools.haunted_wave1.native tools/haunted_wave1/cascade --name r8seed61 \
    --seed 61 --record --frames 860000 --profiles clean hold18 --jobs 2
run_wave1_gpu collect --late --name latewalk --seed 6997 --trials 6144 --horizon 48 --period 1
run_wave1_gpu beyond --checkpoint tools/haunted_wave1/cascade --name north --seed 7011 --updates 3000
run_wave1_gpu eval --late --name northLive --checkpoint "$root/north" --scale .17 --seed 62871 --capture 20 --horizon 912 --trials 24 --period 3
run_wave1_gpu beyond --checkpoint tools/haunted_wave1/cascade --name north2 --seed 7011 --updates 1400 --aggregate northLive --resume north --refit
run_wave1_gpu eval --late --name northHoldValid --checkpoint "$root/north2" --scale .17 --seed 63901 --capture 20 --horizon 1536 --trials 24
uv run --no-sync python -m tools.haunted_wave1.native tools/haunted_wave1/north2 \
    --name northLong --seed 61 --record --frames 2800000 --profiles clean select hold18 hold6 hold22 --jobs 5
run_wave1_gpu beyond --checkpoint tools/haunted_wave1/cascade --name north3 --seed 7011 --updates 1000 \
    --aggregate northLive --resume north2 --refit --native northLong
uv run --no-sync python -m tools.haunted_wave1.native "$root/north3" \
    --name north3Eval --seed 61 --record --frames 2350000 --profiles clean select hold18 hold6 hold22 --jobs 5
```

### Ghost swarm files

Each `target/haunted_experiments/swarm_trace_*.npz` is written atomically. `lane` indexes 64 evenly sampled machines. All other arrays are int32 with shape (samples, 64), recorded after the transition. The fields are `step, map, x, y, badges, events, expert_id, sabotage_active, action, select, sticky, levels, wins, kos, damage`. The badge value is a bit mask. Events count lifetime distinct bit changes. During takeover the expert is −1 and the action is the effective human input, including idle zero. In the arms file the IDs are the mentor arms. The walk and latewalk files use −1 for the random policy. The [checked-in traces](../tools/haunted_wave1/traces) include live1, live2, holdout, recovery64 and cascade64 in learning order. The final early-game comparison is north64, and northLive and northHoldValid cover later starts. Each cohort consists of independent branches and includes starting progress.

The separate `poweron_*.npz` traces are single uninterrupted PyBoy sessions. The `physical` array holds one input per frame, indexed from zero. Codes 0–9 mean idle, A, B, Start, Up, Down, Left, Right, SELECT and SELECT+Right. All other numeric columns are per decision. `frame` links a decision to the physical input timeline. Coordinates, badges and battle status belong to the scorer. `released` is the ghost's first decision after an interruption. To regenerate a trace after the matching verification run, record the batch and run the exporter.

```sh
uv run --no-sync python -m tools.haunted_wave1.native tools/haunted_wave1/north2 \
    --name northExtra --seed 61 --record --frames 1980000 --jobs 8 \
    --profiles clean select hold18 hold6 hold21 hold22 hold7 hold25
uv run --no-sync python -m tools.haunted_wave1.poweron northExtra hold22
uv run --no-sync python -m tools.haunted_wave1.poweron northLong hold22 --frames 2080000
uv run --no-sync python -m tools.haunted_wave1.poweron r8seed61 hold18
```
