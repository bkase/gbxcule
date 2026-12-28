# Neural cartridge lab

The cartridge earned **all eight badges and entered the Hall of Fame on five uninterrupted cold boots**. PyBoy hold22 first recorded Map 118 and `$D5A2 = 1` at frame **3,409,135**. Guarded Blood SM83 hold18 recorded both at **3,258,681**. The FF and 00 fills agreed exactly within each emulator. An additional Blood takeover during Oak’s speech moved induction to frame **3,258,704**. Charizard finished the two primary runs with 7 and 29 HP respectively.

Both primary input schedules include physical sabotage and repeated SELECT takeovers. Training and selection used both schedules. The extra takeover tests a specific late disruption. These results give no success rate for arbitrary play, a clean input schedule, other emulator timing or physical hardware. The [League training notes](#victory-road-and-the-league) describe the supervised examples, offline reward signals and limitations.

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
| `target/haunted_neural_red.gb` | 8,388,608 | `d7e399372f0946396348cecf0ec4c789ce37c5240368f1b6ca5e9e7fb1bd954d` |
| `target/haunted_neural_red.bps` | 6,833,726 | `4fa3e39e28c56c6703337c864c3788f5b55ead9311e0f7efa8b2ee55752737dc` |
| `target/haunted_neural_red.ips` | 6,834,878 | `9ba3a5d1a679c203bfb31bf250cf49d9fdb293f74670ae7d7a38d1936aa4379f` |

The [five checkpoint files](../tools/haunted_neural_rl/checkpoint/) total 1,263,833 bytes alongside the [Wave 2 checkpoint](../tools/haunted_wave2/checkpoint/). The 143,274-byte League delta adds 366 experts and one handoff to the previous build. A clean export of the tracked source and weights with only the base game added regenerated all three artifacts byte for byte. Both patch decoders regenerated the ROM. ROMs, patches, raw video and PNGs stay local.

The local [video renderer](../tools/haunted_neural_rl/video.py) uses the LCD samples saved by the checked FF PyBoy run. The silent 1024×576 video at `target/haunted_neural_hof.mp4` pairs the integer-scaled display with the physical input mode, most recent committed expert and action, active and full M-cycles, lead level, frame number and badge mask. It shows the run in order, usually sampling once per 240 game frames, slowing at key changes, badges and the final League fights. It ends with the game’s trainer card. FFprobe verified 26,075 frames of H.264 at 30 fps in yuv420p, lasting 14 minutes 29.17 seconds. A full decode completed without errors. The 19 annotated stills in `target/haunted_neural_milestones/` include Oak’s speech and Charizard’s induction. Still selection waits a few rendered frames after each event to skip fades. The trace gives the exact first recorded frame.

## Native evidence

The [PyBoy trace](../tools/haunted_neural_rl/traces/hofP_hold22.npz) and [Blood trace](../tools/haunted_neural_rl/traces/hofB_hold18.npz) retain each committed decision, its 138-byte capture, full expert ID, action, published latch bytes, divider ticks, occupied bag slots, party evidence and field-move status. Each includes the ROM hash, SRAM fill, physical input stream, digest and poll counts. PyBoy also records active and full M-cycles at each commit. Every run below started from power-on without a saved game, state injection, host commands or a restart on defeat.

| Verified trace | Fill | Frames | Commits | SELECT windows | SELECT polls | SELECT + Right polls | Releases | Hall frame |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| [PyBoy hold22](../tools/haunted_neural_rl/traces/hofP_hold22.npz) | FF | 3,410,400 | 125,561 | 315 | 37,760 | 37,776 | 323 | 3,409,135 |
| [PyBoy hold22](../tools/haunted_neural_rl/traces/zeroP_hold22.npz) | 00 | 3,410,400 | 125,561 | 315 | 37,760 | 37,776 | 323 | 3,409,135 |
| [Blood hold18](../tools/haunted_neural_rl/traces/hofB_hold18.npz) | FF | 3,260,000 | 119,193 | 301 | 36,089 | 36,104 | 309 | 3,258,681 |
| [Blood hold18](../tools/haunted_neural_rl/traces/zeroB_hold18.npz) | 00 | 3,260,000 | 119,193 | 301 | 36,089 | 36,104 | 309 | 3,258,681 |
| [Blood with late takeover](../tools/haunted_neural_rl/traces/hofB_hold18+3256100.npz) | FF | 3,260,000 | 119,184 | 302 | 36,209 | 36,224 | 310 | 3,258,704 |

Each schedule adds eight earlier sabotage windows, covering 631 physical input frames on PyBoy and 623 on Blood. Beginning at frame 45,000, every 10,700 frames a 120-frame SELECT hold is followed by 120 frames of SELECT + Right. The late schedule adds the same pair at 3,256,100. Those are host frame intervals. Polls count sampled keys in the actual joypad routine. The verifier checked that SELECT was stripped, the other buttons reached the game, the published policy state stayed frozen during control and the next committed capture indicated release. The late run entered Map 118 at 3,257,681.

The table below gives the first committed observation of each milestone. For the trainers it shows the final winning attempt. Victory is the first return from trainer battle to the overworld in the same room. The Hall test requires Map 118, all eight badge bits and counter 1 together.

The host records the party size, lead and second species, the second member’s four move slots and the Hall counter at D5A2. The two field columns are movement mode at D700 and status flags at D728. Movement mode 2 on Route 21 verifies Surf. Bit 0 set on Victory Road 1F verifies Strength, and reaching 2F requires passing the boulder gate. These measurements never feed the actor.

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
| Route 10 | 1,644,652 | 1,684,919 |
| Route 10 Center HP and PP restored | 1,646,010 | 1,686,139 |
| Rock Tunnel 1F | 1,657,004 | 1,690,971 |
| Rock Tunnel B1F | 1,665,181 | 1,700,219 |
| Lavender Town | 1,783,691 | 1,858,958 |
| Route 8 | 1,785,315 | 1,860,526 |
| Underground Path to Route 7 | 1,795,850 | 1,866,530 |
| Route 7 | 1,797,463 | 1,868,149 |
| Celadon City | 1,798,162 | 1,868,846 |
| Celadon Gym | 1,802,347 | 1,872,635 |
| Rainbow Badge | 1,820,792 | 1,889,166 |
| Game Corner | 1,827,839 | 1,895,609 |
| Rocket Hideout | 1,832,601 | 1,902,792 |
| Lift Key | 1,843,945 | 1,914,195 |
| Silph Scope | 1,869,514 | 1,955,925 |
| Pokémon Tower | 1,913,526 | 1,972,838 |
| Dig in lead moves | 1,942,753 | 1,997,871 |
| Tower 6F | 1,943,267 | 1,999,154 |
| Tower 7F | 1,961,408 | 2,012,959 |
| Mr. Fuji’s house | 1,979,822 | 2,027,615 |
| Poké Flute | 1,982,305 | 2,035,704 |
| Route 12 | 1,985,127 | 2,038,262 |
| Snorlax encounter | 2,002,429 | 2,054,219 |
| Route 13 | 2,014,898 | 2,065,263 |
| Route 14 | 2,026,788 | 2,076,244 |
| Route 15 | 2,034,259 | 2,083,008 |
| Fuchsia City | 2,039,741 | 2,085,052 |
| Fuchsia Gym | 2,043,680 | 2,089,162 |
| Soul Badge | 2,096,685 | 2,118,677 |
| Safari gate | 2,105,269 | 2,126,949 |
| Safari Zone | 2,106,417 | 2,127,844 |
| Gold Teeth | 2,121,702 | 2,142,691 |
| Secret House | 2,122,400 | 2,143,362 |
| HM03 in bag | 2,123,063 | 2,143,973 |
| Warden’s house | 2,148,841 | 2,163,498 |
| HM04 in bag | 2,149,820 | 2,164,645 |
| Left the warden | 2,150,195 | 2,164,966 |
| Fresh Water | 2,180,692 | 2,202,012 |
| Saffron City | 2,185,850 | 2,206,917 |
| Silph Co. | 2,189,878 | 2,210,855 |
| Card Key | 2,196,092 | 2,217,492 |
| Silph 7F rival battle | 2,212,010 | 2,232,087 |
| Lapras joins | 2,223,742 | 2,243,984 |
| Surf in Lapras’s moves | 2,225,274 | 2,245,167 |
| Strength in Lapras’s moves | 2,225,735 | 2,245,528 |
| Silph 11F Giovanni battle | 2,243,805 | 2,261,181 |
| Silph Giovanni defeated | 2,254,282 | 2,271,173 |
| Saffron Gym | 2,262,528 | 2,278,635 |
| Marsh Badge | 2,277,161 | 2,291,993 |
| Diglett’s Cave | 2,295,682 | 2,318,238 |
| Return to Pallet | 2,311,438 | 2,335,598 |
| Surfing on Route 21 | 2,312,273 | 2,336,435 |
| Cinnabar Island | 2,323,275 | 2,345,054 |
| Pokémon Mansion | 2,327,507 | 2,347,989 |
| Secret Key | 2,351,574 | 2,367,717 |
| Cinnabar Gym | 2,353,986 | 2,370,009 |
| Volcano Badge | 2,374,692 | 2,386,568 |
| Viridian Gym | 2,399,353 | 2,407,785 |
| Earth Badge | 2,422,726 | 2,426,691 |
| Route 22 | 2,428,355 | 2,432,156 |
| Route 22 rival battle | 2,431,345 | 2,433,670 |
| Rival defeated | 2,450,446 | 2,454,160 |
| Route 23 | 2,454,816 | 2,456,388 |
| Victory Road 1F | 2,462,608 | 2,464,264 |
| Strength active | 2,462,773 | 2,464,506 |
| Victory Road 2F | 2,476,807 | 2,480,894 |
| Strength reactivated on 2F | 2,477,056 | 2,481,144 |
| Victory Road 3F | 2,485,878 | 2,488,245 |
| Strength reactivated on 3F | 2,486,094 | 2,488,462 |
| Back on 2F | 2,509,383 | 2,508,138 |
| Strength reactivated again | 2,509,677 | 2,508,431 |
| Return to 3F | 2,515,024 | 2,511,864 |
| Exit staircase on 2F | 2,516,308 | 2,513,124 |
| Route 23 north | 2,516,461 | 2,513,276 |
| Indigo Plateau | 2,518,030 | 2,514,586 |
| Lobby | 2,518,342 | 2,514,899 |
| HP and PP restored | 2,518,842 | 2,515,299 |
| Fire Blast learned | 2,522,154 | 2,518,226 |
| First League entry | 2,522,925 | 2,518,948 |
| Lorelei battle | 3,351,160 | 3,209,447 |
| Lorelei defeated | 3,359,646 | 3,216,723 |
| Bruno battle | 3,361,267 | 3,218,006 |
| Bruno defeated | 3,368,362 | 3,224,534 |
| Agatha battle | 3,370,028 | 3,225,893 |
| Agatha defeated | 3,377,273 | 3,231,969 |
| Lance battle | 3,379,974 | 3,234,501 |
| Lance defeated | 3,390,399 | 3,245,054 |
| Champion battle | 3,393,134 | 3,247,011 |
| Champion defeated | 3,404,731 | 3,255,505 |
| Oak enters the Hall with the player, Map 118 | 3,407,906 | 3,257,660 |
| **Hall of Fame, D5A2 = 1** | **3,409,135** | **3,258,681** |

The scorer checks the lead move, actual traversal of (15,18) in Vermilion, gym entry and the earned badge independently. It reads evaluator-side telemetry after the joypad poll. The private actor sees the C.1 OBS_V2c capture and its own recurrent state. All map IDs, coordinates, badge flags, HP, PP and inventory used as labels or milestones stay on the training or evaluation side.

### Matched schedules

These are deterministic regression runs with the same generators and limits as [Wave 2](HAUNTED_WAVE2.md). They include schedules used for training and model selection. They are unsuitable for estimating independent success probabilities.

| Suite | Delivered | Brock | Misty | Wave 2 Misty | Ticket | Cut | Thunder | Rainbow | Soul |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Blood, 1.60M frames | 8/10 | 5/10 | 4/10 | 1/10 | 3/10 | 0/10 | 0/10 | 0/10 | 0/10 |
| PyBoy, 1.98M frames | 8/8 | 6/8 | 6/8 | 4/8 | 5/8 | 1/8 | 1/8 | 1/8 | 0/8 |

All 18 schedules were replayed on this release. They matched the ascent and five-badge builds on milestone frames, counts, input digests, held keys, releases, divider peaks, final telemetry and expert histograms. PyBoy hold22 earns Rainbow in this panel. The panel ends before its Soul victory. The ten Blood profiles omit hold18 and end before its Thunder victory. The suite provides no evidence of a broader improvement in early consistency. The full Blood panel checked 568,567 decisions. Fast PyBoy samples every four frames, so marker times can differ by up to three frames. Use the full traces for timing.

The ascent policy and five-badge baseline agree through **78,172 PyBoy decisions and 78,210 Blood decisions** across all 161 raw fields. The first difference is the learned transfer after HM04, at frames 2,149,973 and 2,164,746. The original five- and three-badge builds agreed through 58,891 and 60,227 decisions up to the Route 9 transfer. The [experiment ledger](../tools/haunted_neural_rl/experiments.jsonl) distinguishes each build by its ROM hash.

### Timing, inputs and bus isolation

The sampler uses seed 61 and scale 0.17. The agent holds its decision for 24 frames. SRAM bank 4 carries state and scratch. The persistent bits occupy the first two disconnected state bytes. Pending writes commit with the action, so interruption can discard the entire update. The inherited ROM0 wrapper reads physical keys, forwards the other held buttons during SELECT, and sets the release feature. The verifier recomputes every hidden byte, expert, logit, action, RNG change and release indication at committed decisions. It checked 608,692 decisions across the five complete runs, including 357,570 on guarded Blood. It checks the human input and the published state during takeovers.

PyBoy measured a mean of 78,163.41 and a peak of **107,661 full M-cycles** from capture to commit, below the 108,000 ceiling. Its active peak was 91,516. It checked 125,630 captures and 5,590,199 register samples on each fill. Blood’s divider estimate peaked at 98,944 active M-cycles. Only PyBoy measures the full interval. These are measured peaks on the tested trajectories. The release uses **417 of 448 expansion banks**, with 31 free. Its MBC5 header is `1B 08 04`.

The [scratch Blood guard](../tools/haunted_neural_rl/guard.py) forces scalar bus access in expansion banks and the fixed trampoline. It traps reads and writes to C000–DFFF, echo RAM through FDFF and DMA sourced from those pages. The verified release executed with **zero trapped game-WRAM reads or writes**. Six deliberately invalid programs trigger the guard on direct read and write, indirect echo read, indirect write, and DMA from both WRAM and echo RAM. Normal game execution, including the game's own routines and host telemetry, is outside this policy guard. Early exploratory runs only instrumented the scalar bus. The ledger identifies those records separately. The final runs all used the strengthened build.

## Packing the SM83 network

Before further training, the [packed linker](../tools/haunted_neural_rl/packed.py) reduced the frozen 438-expert build from **405 to 175 expansion banks**. That reclaimed 230 banks, leaving 273 free. It cleared the 180-bank requirement and missed the 150-bank stretch goal. Its SHA-256 is `b0f3db64688e6a0209c1ffa4e46be2e17972e5b163b5b1610e8f7030f4aa6582`. The 85-expert build now occupies 85 banks.

The `frozen` and `compact` pairs each started from FF SRAM and ran for 2,260,000 frames. All 161 integer fields and all 20 occupied-slot bag bytes were identical at **82,358 PyBoy and 81,825 Blood decisions**. PyBoy peaked at 107,661 full M-cycles and Blood at 98,944 divider-estimated active M-cycles. Both retained all five badges and both HMs. The strengthened Blood guard recorded zero violations.

- The shared SM83 kernels use POP to stream four ternary weights per byte. A ROM table for a dot of four trits has 81 columns. Sign symmetry folds the input rows into 41 pages. Each selected embedding supplies six page numbers and ADD or SUB, and the sign bits of each group of four hidden activations select one of 16 more pages. Zero activates the hidden unit. The two kernels run from private SRAM bank 4, installed at initialization. Return addresses come from fixed linker data. Each ROM stack is restored to the private stack before the next deadline check.
- A dynamic program places the 32 hidden and eight output dots between the original deadline checks. It prices partial hidden groups, page selection, register restoration and padding in M-cycles. Identical projections share one ROM stack. The release uses seven lookup and projection banks. Three exceptional readouts retain the previous compiled path for timing or conditional writes. All-zero projections produce exact zero logits.
- Hopfield recall stores distinct key rows and embeddings once per expert. Repeated subvectors share ROM storage where there is enough time to fetch them. All 64 comparisons execute in the original order, retaining the first winner on ties. The linker fills available gaps in the prefix and packs the remaining tables into 16 KiB banks. Directory growth preserves both sampler pages, including zero high bytes. An early overflow into the zero tail changed Route 22 decisions and exposed the need for an explicit boundary.

## Victory Road and the League

The release has **2,220 experts and 274 latch codes**. The four ascent checkpoint files are byte-identical. Loading the League delta changes one original write, zero-based `gate[1738,19]`, and appends the trained tensors. This write first changes published state on 2F at frame 2,476,870 on PyBoy and 2,480,958 on Blood. The preceding 90,151 and 89,714 decisions match the ascent traces respectively. Actions, screen captures and experts also match at the transfer itself. The checkpoint test rebuilds the ascent ROM without the new delta and checks its original SHA-256.

The [curriculum](../tools/haunted_neural_rl/curriculum.py) uses archived last-exit labels, discounted first-arrival values from live GPU exploration and supervised corrections. On Victory Road the same position recurs with different boulder progress. Separate trained contexts distinguish these visits. A learned transfer recalls Lapras’s field move again when the previous floor’s effect expires. The trace shows Strength reactivated on 2F, on 3F and back on 2F. Only observed transitions contribute to offline navigation labels. There is no collision-table search, screen-token rule interpreter, action tape or access to game WRAM in the policy.

At Indigo Plateau the policy heals and learns Fire Blast from the bag using a [137-screen menu demonstration](../tools/haunted_neural_rl/demos/fire_blast.npz) collected under human control. The resulting move slots are Cut, Dig, Fire Blast and Strength with 30, 10, 5 and 15 PP. The route uses no shopping. When the party blacks out, the policy re-enters through the lobby with the levels it earned. These are in-game returns during a single power-on run.

| Trainer | PyBoy encounters | Blood encounters | PyBoy winning level / HP | Blood winning level / HP |
| --- | ---: | ---: | ---: | ---: |
| Lorelei | 41 | 49 | 89 / 206 | 84 / 277 |
| Bruno | 14 | 12 | 89 / 206 | 84 / 277 |
| Agatha | 14 | 6 | 89 / 206 | 84 / 255 |
| Lance | 13 | 5 | 90 / 49 | 85 / 35 |
| Champion | 1 | 1 | 90 / 7 | 86 / 29 |

The player returned to the lobby 40 times on PyBoy and 48 times on Blood before winning. The ledger’s `blackouts` field counts sampled transitions into battle status FF. One brief Blood blackout fell between commits, so the sampled count there is 47. The lobby crossings and trainer starts capture all retries.

[League consolidation](../tools/haunted_neural_rl/league.py) crosses labeled battle replays with the changing features of a four-position cursor sweep. It chooses fine-key columns by weighted separation of examples with different action labels. Contrastive fitting suppresses features shared with earlier successes until a new key can win only with a positive margin on the supplied examples. Protected replays cover repeated and depleted moves, forced switches and the optional party prompt. A switch prompt on Blood recalled a different learned battle context. The policy receives no emulator identifier. A CPU refit reproduces eight battle experts from the [small demonstration](../tools/haunted_neural_rl/demos/league.npz). The regression suite independently fits the party transfer on the Blood trace.

The 366 added experts share one trained ternary projection pair and eight action embeddings selected from the balanced QAT dictionary. Persistent write vectors come from the learned command dictionary. The cartridge uses the same hard Hopfield retrieval, ternary MLP and stochastic integer sampler as the ascent build. All supervision, including the choice of windows, desired move labels, replay corrections and trial selection, took place offline. Reproducing the ROM needs only the committed weights and base image. Repeating the full training search requires the local archives, exploratory rollouts and intermediate models.

## From the warden to Victory Road

The earlier ascent release contained **1,854 experts and 231 latch codes** in 365 banks. The three earlier checkpoint files are unchanged. The delta supplies a single post-HM04 transfer at zero-based `gate[416,55]` and appends new tensors. The [loader](../tools/haunted_neural_rl/extension.py) applies each delta in order. Tests compare every original tensor and restrict the difference to that command.

The 1,416 experts added in ascent share three distinct input projection matrices and 152 distinct ternary value embeddings. The [QAT fit](../tools/haunted_neural_rl/academy.py) used 440 updates at seed 123 to learn embeddings for all eight actions and a reusable 24 by 32 by 8 ternary projection. Straight-through learning fit the four possible binary latch transitions with zero transfer errors. [Directory fitting](../tools/haunted_neural_rl/curriculum.py) combines last-exit demonstrations, discounted returns from observed CUDA transitions, clustering, learned feature selection and corrections from native failures. We chose windows, recovery targets, context boundaries and menu actions by hand. Some contexts reuse earlier combat projections. These are supervised and reinforcement-learning experiments with substantial guidance. A fresh battery starts inference with trained weights. It does not cause training on the cartridge.

| Experiment | Observed behavior and correction |
| --- | --- |
| Warden to Silph Co. | The learned transfer breaks the house interaction loop. The policy backtracks to Celadon, pays for Fresh Water, passes the Saffron guard and obtains the Card Key on 5F. Recovery includes a clinic visit and replay of poisoned-lead failures. |
| `marsh` to `rising` | The first cold pair transferred too early on 7F. A new post-battle example separates the rival victory dialogue. The policy receives Lapras, teaches both HMs, reaches 11F, beats Giovanni and earns the Marsh Badge. The six-badge pair used 243 banks. |
| `ember` | The policy returns via Diglett’s Cave, cuts the Route 2 trees, surfs from Pallet and finds the Secret Key in the mansion basement. We trained on switch, encounter and quiz failures. Both cold runs earned the Volcano Badge in 290 banks. |
| `terra` | The policy surfs north, heals, fights two gym trainers and re-enters to reset their positions. Both cold runs earned the Earth Badge in 314 banks. The bag is full, and the lead learned Fire Spin at different times on the two schedules. |
| `summit` | Both cold runs beat the Route 22 rival. Selecting Dig against Pidgeot or repeating Cut against Rhyhorn had failed. Corrections included move-selection, depleted-PP and level-up prompts. PyBoy reached Victory Road. Blood stalled at (10,60) in a Route 23 encounter absent from the saved continuation. |
| `ascent` | Replay of the actual Blood encounter trained a recovery using earlier escape examples. SELECT displaced the player near the cave. Menu supervision covered both entry positions. Last-exit labels omitted earlier pushes at repeated locations, so the final fit separates those phases by learned latch writes. Both runs activate Strength and reach 2F. |

At this handoff PyBoy had 106/176 HP and zero Dig PP. Blood had 117/177 HP and zero Fire Spin PP. Both bags were full. The League extension resolves bd-nj5m.

### Historical five-badge packing

The original 85 experts occupied 351 of 448 expansion banks. With just the two original checkpoint files the previous compiler used **118 banks**, leaving 330 free. The compact base ROM hashes to `60a4f4f3279af5cc4628104f266bc1f442e7150e69f9a0a53ccd6298e8be3d2f`. The first packing experiment changed the divider sample on the upper deck and eventually changed Blood's trajectory. The corrected build matched **all 161 integer fields** at all 63,224 PyBoy and 65,928 Blood decisions in the original cold boots. This includes the captured observation, published state bytes, timing sample and action.

- Two experts fit in each attention bank. Each stores 64 rows of 70 categorical tokens once. Sorting the learned columns lets a shared dot product stream successive observations with `LD A,[HL+]`. During each uninterrupted comparison, `POP DE` reads a pair of ROM tokens. The code restores the private stack at BFF6 before returning. Equal-cost branches, padding and the original deadline checks preserve the polling phase, including 29 M-cycles at rows 25 and 50 for each former bank transition.
- Readouts use 64-byte offsets into shared 256-byte pages, with up to three gated or four ungated experts per bank. The linker also reuses four empty interior banks from relocated prefix experts. The initial Safari build exceeded capacity. The final compiler shares the unrolled arithmetic of identical projection pairs within an ungated bank. A jump replaces four padding cycles. Each expert keeps its own identity and value embeddings.
- The five-badge release had 438 experts. The 14 MT4 experts and the 71 later experts in the first two directories retain their learned tensors, with **one** changed command at zero-based row `gate[51,32]` to transfer on Route 9. The 353 additional experts are grouped by the rest of the 50 learned latch codes. Bit eight selects legacy routing. The new directories compare the entire 16-bit code. Their contents and transitions come from the tensors. The only game input to the network is the 138-byte OBS_V2c vector. Its memory lives in private SRAM bank 4.
- A telemetry byte suffices because a slot needs to be unique only inside the active directory. The evaluator reconstructs the full ID from the prior latch and the slot, and verifies it against the integer policy. Traces retain the full IDs. The linker checks directory shape, gate destinations, ternary bounds and observation addresses.

## From Route 9 to the warden

The extra training combines privileged offline labels, demonstrations, noisy CUDA experience and native failure replay. We chose teaching windows, context targets and corrections by hand. This is supervised and reinforcement learning with substantial human guidance. All in-game decisions still come from neural retrieval, ternary projections and the sampler. There is no runtime tile-index quest script, coordinate input, action tape, ROM collision search or route planner.

| Experiment | Failure and correction |
| --- | --- |
| `cave1–4`, `guide1–7` | Blood's Route 9 recovery stalled. Both first forks got stuck at (10,10). We refit local returns from observed transitions and upweighted the last successful exit from each demonstration location. These fits reached both floors of Rock Tunnel. |
| `evade1`, `flight1`, `retry1–4`, `reserve1–3` | PyBoy previously exhausted Cut, consumed Bide PP and stalled in the wild battle at (15,5). An opponent classifier alone kept retrying failed escapes. A learned temporary attack context after a failed escape, replay of additional failures and a backup for exhausted attacks got both runs to Lavender. |
| `west1–2`, `garden1–5` | Before and after healing or cutting a tree, similar screens needed different moves. Contrasting these visits and mining early false matches recovered the path to the Celadon Gym. Both full `garden5Cold` runs earned Rainbow. |
| `key1–13`, `lift1–2`, `car1–6` | A margin fit separated the post-Erika transfer from 723 prior examples. Spinner movement, the Lift Key and repeated elevator views required further demonstrations and learned memory for the hidden menu position. Both `car6Cold` runs obtained the Silph Scope. |
| `tower1–8`, `dig1–5`, `fuji1–2` | Cut could not damage ghosts. A SELECT demonstration supplied targets for teaching Dig over Bide on 5F. Waiting until after the rival fight conserved PP. We added examples for 10 versus zero PP, Marowak, the level-up move prompt and facing Mr. Fuji. |
| `south1–4`, `prewake`, `wake1–3` | One extra retrieval key disturbed the 5F trajectory in a full PyBoy run despite success from a later snapshot. Restoring the original keys and refitting the value protected the prefix. A second demonstration taught the Poké Flute menu. The route goes south through Snorlax and Routes 12–15. |
| `soul1–6`, `zone1–10` | A detour on Route 13 killed Blood's poisoned lead. Preserving a distinct turn and sharpening the next approach got both runs to Koga. A clinic visit before the Safari Zone and negative examples around the counter avoided returning with only seven HP and repeating the admission dialogue. |
| `park1–5`, `teeth1` | The first Safari combat policy used all 30 balls. A short escape demonstration and replay around a SELECT displacement near the Gold Teeth let both agents reach the Secret House. A final transfer after expiry led to the exchange with the warden. Both five-badge trajectories looped there after receiving HM04. |

## Earlier three-badge model

The earlier cartridge combined a frozen 14-expert MT4 prefix with 71 new experts in two directories of 34 and 37. The extension uses supervised event fits, demonstration windows, noisy live reinforcement learning, replay relabeling and ternary quantization-aware training. This was a hybrid training experiment with strong supervision. A blank battery at evaluation does not imply learning the game from scratch.

1. **Visual key fitting.** The earlier nurse projection is replaced in its entirety. Greedy exponential-loss minimization over one-hot capture tokens selected a seven-coordinate prototype and threshold five from HP and PP restoration windows and hard negatives. The first fit with only 15 positives accepted two hits and fired too often. The retained fit included 10,220 neighboring positive screens. A second multiple-instance fit compared nine offsets across three Cut acquisitions to expert 11's pre-Cut observations. It selected offset two and a 20-of-20 key. These coordinates and tokens come from data. No hand-written tile tests, quest script or ROM collision tables are in the new inference path.
2. **Persistent state.** A positive teaching key initializes 16 binary latches. Before that, the existing MT4 channels still use their original decay. After handoff, the new bits never decay. A ternary command vector learned with a straight-through estimator sets, resets or holds each bit. The loss combines action cross-entropy and next-state error. Labels for the eight assignment codes come from supervised trajectory segments. Once the model is compiled, it learns no new weights on the Game Boy.
3. **Associative recall.** This is hard top-one attention, the zero-temperature limit of a modern Hopfield update. The low latch bit partitions the directory. Each expert competes on 40 categorical matches plus six points per equal latch bit. Distinct codes within a directory differ in eight places. A correct code therefore gets a 48-point advantage even before screen matching. Within the winning expert, 64 stored keys compete over 70 features selected for variation inside that neighborhood. Farthest-first vector quantization and hard negative replay fit the prototypes. Ties choose the earliest row. The two learned cross-directory writes have an additional fitted confirmation feature drawn from all 138 inputs.
4. **Neural readout.** Each retrieved value is a 24-dimensional ternary embedding. Its expert computes a ternary 24 by 32 projection, thresholds at zero, then applies a ternary 32 by 8 action projection at gain three. SM83 executes the sums and signed logits. Every decision uses the cartridge’s own network and sampler. The [linker](../tools/haunted_neural_rl/link.py) checks captured-input bounds, dimensions, signed trits and valid gate destinations. Unused MT4 projection slots pay for the entry and recovery checks while retaining the earlier poll phase.
5. **Consolidation.** Freeze whole groups of weights and keys while learning later groups. Protect previously visited successful rows when fitting isolated new values by integer coordinate descent. Cross-directory writes can still fire at the wrong time. The failed victory transfer below is an example. The recovery key compares the most repeated screens after a hold5 whiteout with earlier successful visits and protected runs. The difference between the two recurrent state modes selected a single stale MT4 cell to clear on recall.

### Three-badge GB10 experience and failure analysis

The Blood C.1 environment supplies fresh transitions and stochastic human controls on CUDA. The privileged critic fits discounted first-arrival values with discount 0.995 over modal **observed** state-action outcomes. Demonstration transitions establish warps. Live movement samples fill in local alternatives. It does not read collision data from the ROM. Gym interaction supervision includes stationary A presses followed by visual changes. Training also uses manually chosen demonstration windows, action distributions for menus, explicit context targets and corrections on failed trajectories. The released model is a neural policy trained with those labels, a fitted critic and return-selected combat policies.

The first dock objective left disconnected states. Splitting the goal and aggregating failed bag visits got the agent to Vermilion. Equal-distance latch codes repaired the tree transition. Retraining the switch search caused an earlier regression, so consolidation kept the first 22 extension experts from `binary` and only later groups from `bag2`. The live actor then supplied combat and inventory failures. The elite404 candidate distilled the top three paired returns into experts 42, 43, 44 and 46. A second correction learned to dismiss the Blood battle menu while excluding every used row of the successful PyBoy trajectory.

The next directory learned the return crossing, the Underground Path and Route 9. A hold18 victory loop needed one more write. It worked on both cold boots, but on the archive it changed context as early as step 27,390. We fit a confirmation key for each of the two writes using two native successes and ten early false matches. Both cold-boot decision arrays were identical before and after confirmation. The extra test recovered the GPU performance below.

| Gym experiment | Clean | Sticky | Sabotage | Total out of 648 |
| --- | ---: | ---: | ---: | ---: |
| Live parameter exploration, `fight` | 32 | 29 | 27 | 88 |
| Distilled combat before exit training, `combat` | 50 | 56 | 45 | 151 |
| Exit write without confirmation, `victory_control` | 0 | 1 | 4 | 5 |
| Three-badge release with confirmation, `confirm_combat` | 50 | 56 | 45 | 151 |

These paired C.1 runs start at archive indices 28621, 28684 and 28720. Each uses 72 trials per start per profile, seed 5471 and horizon 570. They evaluate the gym segment. The final result varies by start, with 63, 79 and 9 wins out of 216 each. Gains on these replay anchors do not establish generalization to other teams or positions. A separate nine-start sweep at seed 5270 and horizon 600 improved from 0 to 17 wins at 28621 out of 72. It observed a return to town from the clinic on 72/72, gym entry from the pre-tree position on 10/72, and gym entry from just after cutting on 72/72.

## Ablations and remaining failures

The [counterfactual harness](../tools/haunted_neural_rl/ablate.py) injects captured observations and private state at the encoder boundary only in an isolated microbenchmark. The normal gameplay verifier never injects either. The independent NumPy implementation, PyTorch CPU, CUDA and the linked SM83 agreed exactly on eight signed logits, expert ID and 128 state bytes for all 153 cases with each of two builds. The 47 original cases are followed by 42 later captures, 32 sampled post-warden transfers and 32 sampled transfers from Victory Road through the League. The injection harness processes 16 probes per boot to keep test inputs clear of game interrupts. Their expected writes and full expert identities come from native execution. The actions below are greedy choices. Gameplay uses the stochastic integer sampler.

| Intervention | Control | Learned policy |
| --- | --- | --- |
| Same cabin observation after the move reward | Erased bits route to expert 11 and Up | Expert 20 chooses Down. The preceding acquisition observation chose B and latched the new context. |
| Same two Center views | Pre-heal state chooses A and Up | Post-heal state chooses Down on both |
| Late depleted-move views | Neutralizing the last coarse key routes to expert 76 and chooses A on all four | Expert 84 chooses Down on 4/4 empty and A on all 12 edited nonempty controls |
| Held-out Route 3 return | Retaining the stale state routes to expert 8 | Learned reset recovers expert 0 on the next screen |
| Wrong and right victory prompts | The first-hop winners coincide | The learned confirmation holds the two early states and transfers the two positive states |

The cabin experiment also ran live on the GPU. Both arms replay the same native move-acquisition observation to produce the same initial state. The control then erases just its two latch bytes. Future writes remain enabled. The C.1 worlds start on archived post-Cut snapshots 26440 and 26459. With 24 trials at each start under each of three noise profiles, seed 5270 and 300 decisions, **1/144** erased versus **144/144** intact trajectories reached the next deck. Only 40 intact lanes reached the main deck in that short interval. The longer nine-start evaluation reached town from these two starts on 29/144 lanes within 600 decisions.

A second paired CUDA test used the earlier `late` checkpoint, with the same clinic contexts as the release. It started at 26780 with 176 trials per profile, seed 859 and 160 decisions. Both arms healed 528/528. Freezing state writes led to **0/528** full heals followed by a town visit. With writes enabled the result was **528/528**. The two release cold boots also gained both HP and PP and departed.

The PP specialist learned the two informative capture coordinates from 921 nonempty observations. It inferred zero units from nonempty multiples of ten and zero tens from single digits. The four historical empty observations were held out of feature calibration. Product-code supervision supplies the switch label. The previous early-game specialist already classifies these probes correctly. The measured gain is in the new late context. On the earlier ROM at PyBoy frame 1,701,108 the agent chose Down at zero Cut PP with 10 Bide PP. Bide fell to 9 and 8 at frames 1,701,186 and 1,702,231. The agent still stalled in a wild battle at Rock Tunnel (15,5), level 38, HP 86/119. Blood ended on Route 9 at (14,15), level 37, HP 48/118. The new runs resolve both failures tracked in bd-beyl.

## Reproduction and audit

The [experiment ledger](../tools/haunted_neural_rl/experiments.jsonl) contains the fits, policy failures, population trials, continuations, cold boots and paired tests. The labels `final` and `victory` refer to earlier checkpoints. The release cold boots use `hof` and `zero`. The `ascent` pair records the Victory Road 2F baseline. The earlier `audit` pair records the five-badge baseline. The matched suites use `leagueP_` and `leagueB_` for this release, `guardP_` and `guardB_` for ascent and `panelP_` and `panelB_` for the five-badge build. The `confirm` runs are the historical three-badge baseline. Short PyBoy continuations and Blood forks start from previously reached states for fast selection. Only the separate power-on rows substantiate the cold-boot results. `binaryB_hold18` exposed an evaluation slice error which hid delivery from the scorer. The fixed evaluator restricts the early scorer to its original memory span.

### League GPU runs

Five jobs used **283 synchronized leases** on `/tmp/t3-gb10-gpu.lock`. The longest took **0.689955 s** in the CUDA test, including initialization in the measurement. The three live exploration runs collected 1,110,336 transitions from archived states. Collection rates use active rollout time. The small parity smoke test has a different batch size and includes policy execution. All linking, native emulation, rendering and analysis ran outside the leases with CUDA hidden.

| Job | Archive interval, upper bound excluded | Steps | Steps/s | Leases | Peak seconds |
| --- | --- | ---: | ---: | ---: | ---: |
| `focus` | Balanced QAT, 440 updates | — | 26,152 labels/s | 9 | 0.476114 |
| `summit_walk` | 83636–85600 | 466,944 | 19,972 | 107 | 0.326211 |
| `plateau_walk` | 85572–86655 | 302,400 | 16,503 | 84 | 0.333288 |
| `elite_walk` | 86419–91220 | 340,992 | 18,796 | 78 | 0.303237 |
| `cuda_test` | Two parity probes and live smoke | 64 | 342 | 5 | 0.689955 |

### Post-warden GPU runs

Ten jobs used **749 synchronized leases**, peaking at **0.59510349 seconds** in the locked CUDA test. The eight exploration jobs contributed 3,027,900 transitions. The live smoke test added 64. The `focus` fit processed 22,528 labeled examples per leased training second, with a 0.580 s peak. CPU builds, linking, analysis and emulator runs used `CUDA_VISIBLE_DEVICES=""` outside the lock.

| Job | Archive interval | Transitions | Steps/s | Peak hold in seconds |
| --- | --- | ---: | ---: | ---: |
| `home` | 57095–57424 | 86,400 | 11,890 | 0.350 |
| `north` | 59375–60435 | 172,800 | 15,362 | 0.303 |
| `drink` | 60348–63055 | 243,000 | 17,863 | 0.328 |
| `corporate` | 63056–69116 | 270,000 | 19,922 | 0.309 |
| `marsh` | 69115–70960 | 720,000 | 25,328 | 0.369 |
| `islands` | 70950–75140 | 555,000 | 23,192 | 0.374 |
| `volcano` | 75140–80831 | 495,600 | 22,252 | 0.380 |
| `league` | 80780–85600 | 485,100 | 19,534 | 0.504 |
| `cuda_test` | C.1 smoke | 64 | 386 | 0.596 |

The ledger records the actual `low` and `high` parameters, seeds, wall time, leased time and peak holds. The exploration jobs reuse the general collector. Its original short hypothesis mentions Cut and the port regardless of the selected interval. The interval parameters identify the data used.

### Historical GPU results

The five-badge extension experiments used **50 cooperative GPU jobs**, including two failed margin fits (`south1` and `zone1`) and the CUDA test. The 737 synchronized leases peaked at **0.563036 seconds** in `flight1`. The locked parity and 64-transition live test peaked at 0.508761 seconds. There were 1,383,367 new environment transitions including that test. The following rows cover all new exploration jobs. SPS counts transitions per leased rollout second, excluding setup and waiting.

| GPU collection | Transitions | Steps/s | Peak hold in seconds |
| --- | ---: | ---: | ---: |
| `rock_walk` | 196,608 | 12,943 | 0.331 |
| `walk9` | 84,600 | 12,755 | 0.320 |
| `field` | 204,660 | 20,410 | 0.321 |
| `west` | 187,920 | 21,840 | 0.441 |
| `gym4` | 78,120 | 11,528 | 0.312 |
| `corner` | 73,170 | 16,573 | 0.382 |
| `base1` | 50,490 | 11,845 | 0.345 |
| `base2` | 82,620 | 17,751 | 0.287 |
| `spirit` | 68,310 | 13,211 | 0.270 |
| `cycling` | 87,345 | 16,070 | 0.272 |
| `gym5` | 42,660 | 10,661 | 0.279 |
| `zone` | 226,800 | 31,047 | 0.329 |

The earlier 52 CUDA jobs used advisory exclusive locks on `/tmp/t3-gb10-gpu.lock` inside Python. Each slice synchronizes before unlock and yields. GPU initialization is timed too. Maximum measured hold was **0.894 seconds** across the run. The three-second ceiling is checked after synchronization, so an unusually slow operation would fail the run and be logged. Compilation, native evaluation, linking and offline work ran outside the lock with GPU visibility disabled. The earlier study recorded 3,624,384 CUDA environment transitions including smoke tests. CUDA rollout SPS uses elapsed leased rollout time, excluding queuing and initial setup. Training SPS counts row updates, or gate updates for isolated transfers. CPU evaluation SPS counts decisions per wall second. A null GPU hold denotes a CPU-only record.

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
uv run --frozen python -m tools.haunted_neural_rl.native hofP --backend pyboy --profiles hold22 --frames 3410400 --capture
uv run --frozen python -m tools.haunted_neural_rl.native zeroP --backend pyboy --profiles hold22 --frames 3410400 --fill 00
uv run --frozen python -m tools.haunted_neural_rl.native hofB --backend blood --profiles hold18 hold18+3256100 --frames 3260000
uv run --frozen python -m tools.haunted_neural_rl.native zeroB --backend blood --profiles hold18 --frames 3260000 --fill 00
uv run --frozen python -m tools.haunted_neural_rl.native leagueB --backend blood --profiles hold19 hold24 hold20 hold17 hold25 hold22 hold5 hold21 hold23 hold6 --frames 1600000 --jobs 4
uv run --frozen python -m tools.haunted_neural_rl.native leagueP --backend pyboy --profiles clean select hold18 hold6 hold21 hold22 hold7 hold25 --frames 1980000 --jobs 4 --fast
uv run --frozen python -m tools.haunted_neural_rl.evidence hofP_hold22 zeroP_hold22 hofB_hold18 zeroB_hold18 hofB_hold18+3256100
uv run --frozen python -m tools.haunted_neural_rl.video
uv run --frozen python -m tools.haunted_neural_rl.league
uv run --frozen python -m tools.haunted_neural_rl.ablate
uv run --frozen pytest -q tests/test_haunted_neural_rl.py tests/test_haunted_wave2.py tests/test_haunted_rl.py -k 'not cuda'
uv run --frozen ruff check tools/haunted_neural_rl tests/test_haunted_neural_rl.py tools/haunted_wave{1,2}/native.py
uv run --frozen pyright tools/haunted_neural_rl tests/test_haunted_neural_rl.py tools/haunted_wave{1,2}/native.py
env -u CUDA_VISIBLE_DEVICES .venv/bin/python -m pytest -q -s tests/test_haunted_neural_rl.py -k cuda
```

The video step needs FFmpeg, FFprobe, Pillow and DejaVu Sans. Capture samples the LCD every sixth game frame and needs about 13.1 GB of local space. Omit `--capture` and the video step to verify gameplay alone.

The tests include the release digest, both patch round trips, boot initialization, hold and release, deliberate bus faults, ternary and latch invariants, native and tensor interventions, evidence checks and a live C.1 smoke run. There were 56 passing CPU cases and one passing locked GPU case. The other suites' CUDA cases were excluded. Ruff and Pyright passed for the neural package, its tests and both shared playback modules.

### Replay the training experiments

Training and archive-based evaluation need local data beyond the deployed weights. Set `WAVE1_DATA` to the directory containing the read-only `haunted_h3` snapshot arrays, and `W2` to the Wave 2 working data directory containing `hist.npz` and the calibration recordings. The large arrays and exploratory rollouts stay outside Git. The release has no runtime dependency on them. To regenerate the action and transfer dictionary locally, run `env -u CUDA_VISIBLE_DEVICES .venv/bin/python -m tools.haunted_neural_rl.academy focus --updates 440 --seed 123` with the same cooperative lock setup. The following commands use the internal cooperative lease, so run them directly.

```bash
env -u CUDA_VISIBLE_DEVICES .venv/bin/python -m tools.haunted_neural_rl.academy focus --seed 123 --updates 440
env -u CUDA_VISIBLE_DEVICES .venv/bin/python -m tools.haunted_neural_rl.gpu summit_walk --low 83636 --high 85600 --seed 902 --trials 1024 --horizon 152
env -u CUDA_VISIBLE_DEVICES .venv/bin/python -m tools.haunted_neural_rl.gpu plateau_walk --low 85572 --high 86655 --seed 812 --trials 720 --horizon 140
env -u CUDA_VISIBLE_DEVICES .venv/bin/python -m tools.haunted_neural_rl.gpu elite_walk --low 86419 --high 91220 --seed 903 --trials 888 --horizon 128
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


For the extended training runs, [history.py](../tools/haunted_neural_rl/history.py) builds the longer offline archive from the same `WAVE1_DATA` source. Run it with CUDA hidden, then set `W2="$PWD/target/neural"`. The shipped [SELECT demonstrations](../tools/haunted_neural_rl/demos/) contain compact observations and action labels for Dig, the flute and the Safari battle menu. They are offline training data. Linking and playing never open them.

[Growth](../tools/haunted_neural_rl/growth.py) and [anchor fitting](../tools/haunted_neural_rl/anchor.py) use observed transitions with [quantization-aware training](../tools/haunted_neural_rl/train.py). [Promotion](../tools/haunted_neural_rl/promotion.py) fits context transfers from native positives and negatives. The remaining fit modules record intermediate checkpoint names and supervised windows. The historical `teeth1` fit supplies the first extension. Given the final local fit, `python -m tools.haunted_neural_rl.extension --frontier rock12` verifies the original weights, writes only the new delta and checks that it reloads exactly. Rebuilds from Git should use the release command at the top of this page.
