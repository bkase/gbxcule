# W2 · C.1 cartridge architecture and campaign lab

The selected **91-expert cartridge earned Brock, Misty, Lt. Surge and Erika in all eight ordinary campaigns**. Four were clean and four included a fixed physical intervention. Repeating the intervention throughout the game reduced four-badge success to **one of four**. That success was a Blood SM83 cold boot. PyBoy stopped on Route 3 from cold boot, and both Lab repeats ended in the Vermilion Center. The policy has no route from Celadon to the Hall of Fame.

The cartridge uses 16 of 448 available expansion banks. Across the four ordinary trials per backend the mean active cost was 10,112.91 M-cycles on Blood and 10,027.38 on PyBoy. The linked controller runs even after winning the fourth badge. These means include the time spent there.

## What runs on the cartridge

There are two separate experiments. The scaling sweep uses the standard integer MT4, RMS and GELU network with one top-1 sparse MoE block. The campaign uses a faster sparse **ternary threshold MoE** with explicit visual memory and a hard router. Both use the same MBC5 boot, JOYP handler, interrupt-safe OBS_V2c capture, deadline checks and atomic publication. The sweep's random weights have no gameplay claim.

The only inputs to either policy are the 138 bytes of OBS_V2c and previously committed private state. The 90 background/window tiles, 20 HUD tiles, eight visible OAM triples and four control bytes come from the stock hardware extractor. Model code never gets a map, coordinate, badge, battle bit, HP, opponent ID or bag. The normal driver still saves and restores Red's registers, bank and stack. The score reader lives outside the cartridge.

The physical mask has priority on each JOYP poll. SELECT alone yields a neutral button to Red and pauses the ghost. SELECT plus Right passes only Right. Uncommitted computation is discarded, and the next capture sees the release bit. These are real emulator button inputs on a fixed schedule. No human playtester, electronics bench or flash cartridge was used.

### What was learned

* The H3 CPU replay matched the WRAM hash at all 91,233 boundaries. Training uses its *offline* coordinates for path labels, removes loops, and constructs a local mosaic of overlapping terrain crops. A translated crop one cell from the path gets a return direction. Two additional corrections address the Route 3 trainer choke point. The policy never receives the coordinates. This is privileged supervision with screen-only execution.
* H4's first 32 perturbed rollouts supply intro, naming, starter and post-blackout field examples. A visible portrait separates the intro from the post-starter classifier. A move HUD with counterfactual arrow locations trains the battle cursor experts. The action tape, WRAM, checkpoints and emulator are absent from the linked controller.
* For each field goal a learned tile split divides the examples into two groups. Each group fits three randomized CART trees by Gini gain. The intro and starter use five each. Internal features are binary comparisons of a single byte with a learned threshold. A path unit has weight +1 for every required true comparison, −1 for every required false comparison and zero elsewhere. Its threshold is the number of required true comparisons. Exactly one unit fires per tree. The action columns add a positive vote, optionally subtract a minority vote and use zero for the remaining actions. The SM83 traverses only the active paths and performs the signed additions directly. Equal maxima choose the lowest action ID.
* The router is a hybrid. Human-selected goals and glyph predicates, greedy landmark tests from positive and negative screens, trained split thresholds and some constant action heads all contribute. This supervised classifier has its own linker and cannot be loaded as a Torch MT4 checkpoint. The 12 private bytes are goal, terrain fingerprint, repeat count, tie-breaking generator, attempted seed, PP recovery state, opponent glyph, landmark, prior fingerprint, rejected RUN and two bytes used for extra delayed fingerprints on the eastern route. The generator advances only on commits and only selects an escape direction on repeated screens. Two delayed fingerprints catch wall collisions and two-cell cycles. Fingerprint collisions and identical HUD prefixes remain possible.
* Phase 10 revisits grass until Vine Whip is visible in the move list, with a Center visit when Tackle is low. The first visible enemy glyph resets attempted-seed and PP state. A blank counter and a zero digit distinguish disabled or depleted moves. Rejected RUN is remembered until the battle dialogue border disappears. Direction, nurse, fossil and menu handling use visible cues.

## Scaling measurements

Use the US Red hash required by the compiler. A 1 MiB base leaves 448 expansion banks of 16 KiB each, including the driver and lookup tables. The sweep fixes width 32, FFN 64, one block, V2c, seed 1989, ternary density 0.6 and the slow bands. All files are 512 banks. The table counts **expansion banks used**. Each cell covers 84 commits in 2,400 frames from the Lab, including 16 physical interventions, 212 SELECT-only polls and 56 SELECT-plus-Right polls.

| Experts | Linker | Banks | Blood active mean | Blood full mean | PyBoy active mean | PyBoy full mean |
|---:|---|---:|---:|---:|---:|---:|
| 32 | Legacy | 88 | 69811.40 | 80661.38 | 69809.25 | 80750.96 |
| 32 | Aggressive | 48 | 73047.26 | 83939.96 | 73168.52 | 84009.24 |
| 32 | Balanced | 62 | 69591.69 | 80519.44 | 69869.07 | 80506.38 |
| 64 | Legacy | 167 | 74742.50 | 85891.40 | 74748.50 | 85897.40 |
| 64 | Aggressive | 88 | 77329.93 | 88511.90 | 77333.93 | 88521.11 |
| 64 | Balanced | 113 | 74431.83 | 85570.64 | 74437.83 | 85576.64 |
| 128 | Legacy | 325 | 84543.82 | 96055.02 | 84539.06 | 96050.26 |
| 128 | Aggressive | 167 | 87116.75 | 98520.40 | 87115.23 | 98524.87 |
| 128 | Balanced | 217 | 83954.31 | 95272.02 | 83943.17 | 95260.15 |

Both emulators measure M-cycles during execution. Active counts entry at capture or work to the leave trampoline. Full counts all ghost joy and idle calls through publication, including the 20 or 25 M-cycle entry/restore adjustment. Both counters reset on takeover. The JSONL retains exact sums, minima, maxima and every route count. Divide the following integer sums by 84 for the exact means of the shipping linker.

| Experts | Backend | Active sum | Active range | Full sum | Full range | Experts hit |
|---:|---|---:|---|---:|---|---:|
| 32 | Blood SM83 | 5845702 | 68611–73698 | 6763633 | 73873–86461 | 14 |
| 32 | PyBoy | 5869002 | 68603–73810 | 6762536 | 73873–86573 | 13 |
| 64 | Blood SM83 | 6252274 | 73603–75275 | 7187934 | 79050–87497 | 5 |
| 64 | PyBoy | 6252778 | 73603–75323 | 7188438 | 79042–87497 | 5 |
| 128 | Blood SM83 | 7052162 | 83358–84746 | 8002850 | 88038–97163 | 8 |
| 128 | PyBoy | 7051226 | 83350–84746 | 8001853 | 88038–97151 | 8 |

The first packing pass cached a scale only after four uses and kept 720-byte groups. It saved the most banks and slowed every case. The selected implementation keeps shared scales and repeated expert scales, groups up to 1,000 bytes, fuses the initial dot load, simplifies zero rows and power-of-two multipliers, and reclaims the four MT4 pages after state projection. At 32 experts the PyBoy active mean rises slightly, even as the full mean falls. Route and game trajectories can differ across emulators and link layouts. Bit-exact means matching the independent reference on **each backend's actual observations**. A separate forced route through expert 127 checks the high ROM bank bit.

Existing manifests omit default rates (128, 192, 224, 240). The new field `mt4_decay_raws` accepts four unsigned Q0.8 bytes. The slow preset (128, 224, 248, 254) corresponds to retention 1 − 2⁻ᵏ for k equal to 1, 3, 5, 7. NumPy and SM83 both round ties away from zero. H3 measured a different fixed-projection memory with wider accumulators. Its alias reduction cannot be transferred to this int8 experiment. The stock Torch training code still assumes legacy decay. Use the integer reference for nondefault rates. Small models keep legacy emission by default. At 32 or more experts use `--no-optimize` for the original linker.


## Continuous campaigns

Each ordinary row covers four clean controls and four interventions. The four cases per condition are PyBoy and Blood SM83, each from cold boot and the unmodified Oak's Lab save. The same ROM plays through all milestones in a trial. No state loads, phase resets or host decisions occur after the initial launch. The trajectories are deterministic. Counts describe these exact combinations, without any estimate of success on an arbitrary player or seed.

The intervention is a stream of raw physical JOYP masks. A cold boot also receives the eight H4 intro events, shifted 64 frames earlier, including Options and Start. One challenge begins at frame 22,200 on cold boot or frame zero in the Lab. At relative frame 99 hold SELECT for 48 frames, add Right for 14, then hold SELECT alone for five more. At frames 255, 327 and 456 press Start for seven frames, B for six and Left for 20. In the repeated test, replay that challenge from frame 95,000 and every 100,000 frames thereafter. All frame indices are zero based. Clean controls have zero physical input throughout.

The score reader checks the parcel flag and bag in the Mart and Lab, ticket and HM01 in the relevant rooms, move 15 after acquiring HM01, gym entrance after learning Cut, and the actual badge bits. Scores are sampled on decisions. Badge frames bound when each bit first became visible to this external reader. All of the following campaigns picked up and delivered the Parcel. No campaign earned Koga, Sabrina, Blaine, Giovanni or the Hall of Fame. There is no trained route beyond Celadon in this iteration.

| Build | Experts | Banks | Frame budget | Brock clean / hit | Misty | Surge | Erika | Last tested change |
|---|---:|---:|---:|---|---|---|---|---|
| direct | 34 | 7 | 156,000 | 1 / 1 | 0 / 0 | 0 / 0 | 0 / 0 | Head straight for Brock |
| pilot-34 | 34 | 7 | 585,000 | 4 / 4 | 3 / 4 | 0 / 0 | 0 / 0 | Grass training and heal loop |
| bridge-1 | 36 | 7 | 560,000 | 4 / 4 | 4 / 3 | 0 / 0 | 0 / 0 | Add the bridge and cape |
| bill-1 | 44 | 8 | 865,000 | 4 / 4 | 4 / 4 | 0 / 0 | 0 / 0 | Bill, PC, ticket and return |
| ship-1 | 50 | 9 | 935,000 | 4 / 4 | 4 / 4 | 0 / 0 | 0 / 0 | S.S. Anne, rival and captain |
| surge-1 | 71 | 12 | 1,080,000 | 4 / 4 | 4 / 4 | 4 / 4 | 0 / 0 | Item, party, tree and switch experts |
| erika-1 | 91 | 16 | 1,480,000 | 4 / 4 | 4 / 4 | 2 / 3 | 1 / 1 | Rock Tunnel and Celadon |
| rescue-1 | 91 | 16 | 1,480,000 | 4 / 4 | 4 / 4 | 2 / 2 | 2 / 2 | Recognize Center exits and four-screen loops |
| relay-1 | 91 | 16 | 1,480,000 | 4 / 4 | 4 / 4 | 3 / 2 | 3 / 2 | Preserve the earlier router through both locks |
| stable-1 | 91 | 16 | 1,480,000 | 4 / 4 | 4 / 4 | 4 / 4 | 2 / 2 | Preserve the earlier battle timing |
| tunnel-1 | 91 | 16 | 1,480,000 | 4 / 4 | 4 / 4 | 4 / 4 | 1 / 3 | Growl cursor recovery and detour labels |
| terrain-1 | 91 | 16 | 1,480,000 | 4 / 4 | 4 / 4 | 4 / 4 | 1 / 3 | Full flash filter, same ROM as tunnel-1 |
| cave-1 | 91 | 16 | 1,480,000 | 4 / 4 | 4 / 4 | 4 / 4 | 3 / 4 | Exclude partial and full flashes |
| cursor-1 | 91 | 16 | 1,480,000 | 4 / 4 | 4 / 4 | 4 / 4 | 4 / 4 | Remember failed cursor traversal |

### Repeated interference

Each row has four attempts. The cold boot and Lab starts each run in both emulators. All four attempts delivered the Parcel. The counts below are badges earned during those attempts.

| Build | Brock | Misty | Surge | Erika | Last map in each failed fourth-badge attempt |
| --- | ---: | ---: | ---: | ---: | --- |
| ship-1 | 4 | 3 | 0 | 0 | 5, 14, 89, 89 |
| surge-1 | 4 | 3 | 1 | 0 | 14, 89, 89, 92 |
| erika-1 | 4 | 3 | 1 | 1 | 14, 89, 89 |
| rescue-1 | 4 | 3 | 1 | 1 | 5, 14, 92 |
| relay-1 | 4 | 3 | 1 | 0 | 5, 5, 14, 232 |
| stable-1 | 4 | 3 | 1 | 1 | 14, 89, 89 |
| tunnel-1 | 4 | 3 | 1 | 1 | 14, 89, 89 |
| terrain-1 | 4 | 3 | 1 | 1 | 14, 89, 89 |
| cave-1 | 4 | 3 | 1 | 1 | 14, 89, 89 |
| cursor-1 | 4 | 3 | 1 | 1 | 14, 89, 89 |

### Campaign timing

Exact sums over the eight ordinary trials, including time spent after a milestone and time stuck. Divide each sum by the number of decisions in its row for the weighted mean. The active expert range is the minimum and maximum number of distinct experts used in a single run.

| Build | Decisions | Active M sum | Full M sum | Experts used |
| --- | ---: | ---: | ---: | ---: |
| direct | 51784 | 544696775 | 1094912721 | 16–25 |
| pilot-34 | 194259 | 1977088974 | 3972935132 | 28–32 |
| bridge-1 | 185823 | 1967769942 | 3991890216 | 25–35 |
| bill-1 | 280379 | 2846969743 | 5974914206 | 41–43 |
| ship-1 | 310233 | 3213121993 | 6629044565 | 47–50 |
| surge-1 | 358825 | 3589321469 | 7351387160 | 60–69 |
| erika-1 | 491622 | 4868776454 | 10303179166 | 66–88 |
| rescue-1 | 491904 | 4795511048 | 10184289613 | 66–88 |
| relay-1 | 491809 | 5061192458 | 10369785183 | 69–88 |
| stable-1 | 491552 | 5175254556 | 10274362792 | 77–89 |
| tunnel-1 | 490963 | 5124791618 | 10270403708 | 72–89 |
| terrain-1 | 490963 | 5124791618 | 10270403708 | 72–89 |
| cave-1 | 491677 | 4995900488 | 10083405611 | 81–90 |
| cursor-1 | 491652 | 4951002798 | 10060559996 | 81–90 |

### Selected build `cursor-1`

ROM SHA-256 `6c9d4735cf8acd98d26ce015d6a6b146e03dcb5a08ee6fbf6e8dc0ce7616837c`. Its 16 expansion banks include the driver and three routers. A dash means no badge in the allotted frames.

| Backend | Start | Input | Brock | Misty | Surge | Erika | Decisions | Active M sum | Full M sum | Takeovers |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| blood_sm83 | cold | clean | 145720 | 461846 | 925641 | 1209501 | 61419 | 633681613 | 1281148677 | 0 |
| blood_sm83 | cold | hit | 163557 | 442574 | 721828 | 1110304 | 61412 | 625358974 | 1264204989 | 8 |
| blood_sm83 | lab | clean | 132546 | 358582 | 785915 | 998388 | 61486 | 611542479 | 1247338949 | 0 |
| blood_sm83 | lab | hit | 158219 | 362889 | 804245 | 1033515 | 61479 | 615129278 | 1252982471 | 4 |
| pyboy | cold | clean | 146909 | 476354 | 793635 | 1090599 | 61433 | 622447649 | 1262727702 | 0 |
| pyboy | cold | hit | 186927 | 400217 | 793159 | 1043582 | 61454 | 618124254 | 1256436483 | 8 |
| pyboy | lab | clean | 129935 | 349363 | 766061 | 1007737 | 61478 | 611985554 | 1246699088 | 0 |
| pyboy | lab | hit | 142208 | 337946 | 771917 | 1026243 | 61491 | 612732997 | 1249021637 | 4 |
| blood_sm83 | cold | repeat | 163230 | 393946 | 855357 | 1104837 | 61410 | 621570917 | 1262654628 | 64 |
| blood_sm83 | lab | repeat | 150301 | 415476 | – | – | 61484 | 558299661 | 1260670263 | 60 |
| pyboy | cold | repeat | 183349 | – | – | – | 61571 | 714649682 | 1255223157 | 64 |
| pyboy | lab | repeat | 144260 | 383791 | – | – | 61500 | 551314902 | 1255655174 | 60 |

Most selected experts across ordinary trials were `escape` (329,198), `advance` (15,863), `field-5-0` (13,288), `field-5-1` (12,191), `field-17-0` (11,026), `unstick` (10,399), `field-33-1` (9,553), `field-17-1` (8,516). Dialogue after a win still contributes escape votes. For every run, the complete routing vector is in the JSONL.

### What changed between builds

The direct run had the shortest budget and too little reliable offense. Later runs train in the grass before Brock and recognize the fossil and return-to-Center cues in Mt. Moon. The conditions differ in both policy and budget, so the rows show development milestones. The first three rows use historical pilot code. Their input streams still reproduce. The final tree trainer includes later cursor and PP fixes, so the new direct and bridge controls have a v2 label. The aggressive scale linker is also historical. The measured hashes identify each exact binary.

* Bill's ticket requires talking to him, operating the PC, then talking again. All eight ordinary Bill runs got the ticket. All eight ordinary ship runs got HM01. The next problem was using the item and selecting a move to forget. The compact observation misses the bag cursor. The router uses the visible quantity glyphs near HM01 in this particular inventory. Rearranging items can break that assumption.
* In Vermilion, the visual goal switches to a separate 16 KiB router after the captain. An offline reverse breadth-first search labels synthetic crops around each of 15 panels and the leader. The ROM checks panels in a serpentine order, cycling to an adjacent panel after each interaction where possible. Only the visible second-lock confirmation allows the leader approach. The real randomized switch indices never enter the policy. The 71-expert run reached Surge in all eight ordinary campaigns.
* Continuing east required a third router. Two distinct gates with identical tiles need a memory of the tunnel floor. Repeated ladders are disambiguated by the surrounding terrain. In development, truncated trees and a blank post-battle frame in the training walk caused loops on the last floor. For the new segments only, drop all-blank screens and Start menus, allow deeper trees, and correct the return direction at the blocked trainer. Diagnostic PyBoy checkpoints isolated these issues. They contribute no badges to the tables.
* The first 91-expert build sometimes returned to the wrong Center after a blackout. Rescue checks the exterior tiles and uses two spare bytes in private SRAM for a four-screen cycle detector. It improved the number of fourth badges but also changed the timing of the earlier gym. In the relay build the third router starts immediately after the second lock. A redundant state copy pays for dispatch, preserving timing to that point. Three of its four cold boots still failed to get past Surge.
* The stable build delays the third router until the TM award. It checks the rare M glyph first and confirms the complete sampled text and phase. An ordinary mismatch costs ten M-cycles, paid for by dropping a second redundant state copy. The old expert order and deadline group boundaries remain intact. All timing changes use actual SM83 instructions. No random seed, game clock, encounter table or game state is read or manipulated by the policy.

* In two Blood runs the stable build stalled mid-battle in Rock Tunnel. A transient blank counter under Growl set the same flag that commanded the controller to move back to Growl. The tunnel build clears that flag. It also restores four discarded views west of a trainer with recovery directions. This resolved the observed slot oscillation. Four runs still stalled on the final floor. A trainer's last pose had an all-255 flash which survived the first blank-screen filter. Rejecting only full flashes in the historical terrain-1 pass exposed an earlier frame with 88 of 90 cells still blank. It compiled to the identical tunnel-1 binary. All 44 records agree apart from the variant name. These are duplicate trials. Deduplicate them by ROM and inputs when pooling evidence. The cave build rejects even partial flashes before loop erasure. It restored the correct left turn on both archived trainer screens.
* The cave build earned the fourth badge in seven of eight ordinary attempts. In the remaining Blood cold boot, a Meowth was mistaken for Geodude by the EO glyph rule. The cursor bounced between Cut and a blank Growl counter on its way to Vine Whip. The cursor variant marks that last slot unavailable on a blank instead of clearing the marker completely. The next attempt can select Cut. No enemy ID or game PP byte is available to any controller.
* These experiments include hand selection of visual cues and inspection of failure cases from the evaluation schedules. Generalization to other interference, arbitrary pauses in menus and other save files is unmeasured. The structured log contains every formal ablation and scale run. Short checkpoint debugging runs were PyBoy-only and are excluded from the rates.

### Independent gym restarts

For each gym, the test projects H3's first battle-menu machine image into the v15 DMG state format using the Lab template's epoch and the recorded raster phase. Each 24,000-frame test starts a fresh controller with the archive's party, moves and inherited badges. We score only newly earned badges. These are probes of battle transfer, separate from the continuous campaigns. In particular, winning Giovanni here says nothing about reaching Viridian Gym from cold boot.

Each cell counts wins out of two backends, clean / hit.

| Build | Brock | Misty | Surge | Erika | Koga | Sabrina | Blaine | Giovanni |
|---|---|---|---|---|---|---|---|---|
| bridge-1 | 0 / 0 | 0 / 0 | 1 / 2 | 2 / 2 | 0 / 0 | 1 / 2 | 0 / 0 | 2 / 2 |
| bill-1 | 1 / 1 | 0 / 0 | 0 / 2 | 2 / 2 | 0 / 0 | 1 / 0 | 0 / 0 | 2 / 2 |
| ship-1 onward | 0 / 1 | 0 / 0 | 1 / 2 | 2 / 2 | 0 / 0 | 0 / 2 | 1 / 0 | 2 / 2 |

The battle transfer test is weakest at Misty and Koga. The cold controller has neither its usual grass-training history nor the campaign's leveled party and learned move layout. The test does not isolate which difference matters most. Follow-up work should cover depleted PP, rearranged inventories, gym retries and the Rocket Hideout, Tower and Poké Flute sequence before Koga.

## Reproduce on CPU

Use the project uv environment, Blood compiler and a local US Red cartridge image matching the compiler's checksum. The ordinary Lab start is `states/rl_oak_parcel/start.state`. Supply H3's verified full trace. Its SHA-256 is pinned in the replay module. These commands operate on CPU. Keep the replay arrays on local disk.

```sh
export PATH="$HOME/.blood/bin:$HOME/.local/bin:/usr/local/cuda/bin:$PATH"
export CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1
uv run python -m tools.haunted_scaling.replay /path/to/kanto_eval.trace.json
uv run python -m tools.haunted_coldboot.collect --episodes 32 --jobs 4
uv run python -m tools.haunted_arch.bench --baseline
uv run python -m tools.haunted_arch.campaign --jobs 4
uv run python -m tools.haunted_arch.campaign --campaign-only --repeat --jobs 4
uv run python -m tools.haunted_arch.campaign --variant surge --frames 1080000 --jobs 4
```

The default campaign produces `target/haunted_arch/kanto_cart.gb` and verified IPS and BPS patches. Per-variant filenames retain the radius, normally one. The optional `--gyms-only` flag skips cold and Lab trials. Use `--variant` and the frame budgets above to reproduce the later ablations. Each invocation appends to `target/haunted_experiments/wave1_arch.jsonl`. The tracked `tools/haunted_arch/measurements.jsonl` is a frozen copy of the measured rows, without a ROM or save data.

The snapshot has 554 rows covering 18 scale trials, 152 continuous campaigns and 384 independent gym restarts. For charts, group by `kind`, `rom_sha256`, `backend`, `start`, `sabotage` and `repeat` (absent means false). Deduplicate the 44 replicated tunnel rows using the ROM hash, backend, start and input hash. `badge_frames` contains newly earned badges. Missing keys indicate a milestone was never observed in budget. For restarts, test only whether `start` occurs in `badge_frames`. Zip `expert_names` with `routes` for campaign routing counts. Scale rows have numeric expert IDs. All costs are M-cycles. For a weighted mean, divide summed `active_m.total` or `full_m.total` by summed `decisions`. Each run also records the input hash, ROM hash, final location and milestones where applicable.

The Blood runner builds in an isolated temporary workspace. The timing taps and raw mask codec modify only the host emulator. The ROM is unchanged between backends. PyBoy checks atomic screen capture and register restoration. The short architecture sweep also compares complete WRAM, VRAM and OAM at every hook. Long campaigns skip those memory copies. Both backends compare committed action, signed logits, expert, previous action, release flag, private state and button mask with the independent integer policy. Physical input rows must preserve committed memory.
