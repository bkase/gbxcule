# Learning beyond Oak's Parcel on Blood CUDA

## Hall of Fame

**One frozen recurrent policy earned all eight badges, beat the Elite Four and the Champion, and registered one Hall of Fame team.** A fresh Blood CUDA machine ran continuously from `states/rl_oak_parcel/start.state` in Oak's Lab to the first observation of D5A2 = 1. The 91,232 greedy decisions covered 2,189,568 emulated frames, 134 map IDs and 426 map changes. The final badge mask was 0xFF, with 229 distinct changed event bits, stage 32 and a return of +6,024.252.

The run recorded 160 victories, including 150 trainer and ten wild battles, 387 knockouts and zero party blackouts. There were 149 distinct trainer class and team ID pairs. The pair (9, 11) appeared on Route 9 and in Rock Tunnel. Another 20 pairs collided in the 512-bit reward set, leaving 129 distinct credits. Individual Pokémon could still faint. At the Silph rival victory, Ivysaur had zero HP and Kangaskhan finished the battle. Venusaur won the Route 22 rival battle with five HP.

After the last decision, the live evaluation matched every selected action and all 91,233 observations, including reset, exactly. The CPU checker reconstructed the parent chain and independently computed the same 91,232 greedy decisions with minimum logit margin 1.0116869. It also verified the reset image and all 91,233 WRAM snapshots. The final WRAM matched archived node 566657 byte for byte, with SHA-256 `ec611176fee7991b665fe8bc06849c3d15020a197e7f0a0b54a395700703f9c4`. The trace SHA-256 is `2b465155110fe3f3ff91e1e058780afa082f0b978f59eade172b0dad0e97df84`. The live game used one machine, one initial load and no intermediate states. The CPU check evaluates the network on the archived observations and checks the recorded RAM. It does not emulate a second game.

The search found seven Hall of Fame endpoints. Node `566657` first increments the game's team counter at D5A2 on its final decision. Its lineage contains 5,669 nodes from bootstrap lane 84. The actions first differ from the earlier Celadon policy at decision 40,209. Distilling the complete history took 4,475 epochs, ending with a minimum training logit margin of 1.0117. The checkpoint SHA-256 is `2f4deb94fa8e0feb7b7736a3df5fe907b25e03767e09c26c38165485d097008a`.

Here are the battles and the later decisions when the game awarded their badges or set their story flags on the selected history.

| Opponent | Victory | Award or flag | Result |
| --- | ---: | ---: | --- |
| Brock | 5,624 | 5,679 | Boulder · 0x01 |
| Misty | 13,223 | 13,263 | Cascade · 0x03 |
| Lt. Surge | 29,007 | 29,046 | Thunder · 0x07 |
| Erika | 40,185 | 40,237 | Rainbow · 0x0F |
| Koga | 54,717 | 54,766 | Soul · 0x1F |
| Giovanni at Silph Co. | 68,829 | 68,862 | Event 1935 |
| Sabrina | 70,853 | 70,911 | Marsh · 0x3F |
| Blaine | 77,383 | 77,417 | Volcano · 0x7F |
| Giovanni in Viridian Gym | 80,688 | 80,713 | Earth · 0xFF |
| Lorelei | 86,940 | 86,942 | Event 2273 |
| Bruno | 87,262 | 87,264 | Event 2281 |
| Agatha | 88,361 | 88,363 | Event 2289 |
| Lance | 89,308 | 89,309 | Event 2297 |
| Champion | 91,024 | 91,026 | Event 2305 |
| Hall of Fame | | 91,232 | Map 118 · D5A2 = 1 |

The trace records these additional milestones on the same uninterrupted game.

| Decision | Observation |
| ---: | --- |
| 57,680 / 58,011 / 58,038 | Kangaskhan joined, then learned Strength and Surf |
| 62,506 / 63,007 | Fresh Water in the bag, then guard permission in the Route 7 gate |
| 64,802 / 67,678 | Card Key on Silph 5F, then the Silph rival victory |
| 68,829 | Starter evolved into level-53 Venusaur |
| 72,788 / 74,043 | Started Surf in Pallet, then found the Secret Key in the Mansion basement |
| 81,726 / 83,116 | Route 22 rival victory, then final badge check on Route 23 |
| 83,372 / 83,820 / 84,532 | Victory Road switches on 1F, 2F and 3F, events 2327, 1336 and 1632 |
| 85,120 / 85,366 | Boulder drop on 3F and final switch on 2F, events 1638 and 1343 |
| 85,575 / 86,255 | Entered the Indigo lobby, then acquired 12 Full Restores |
| 87,992 / 88,463 | Used a Full Restore during Agatha's battle, then learned Mega Drain |
| 89,339 / 89,400 / 89,468 | Second Lance flag 2302, another Full Restore, then learned Toxic |
| 90,216 / 90,826 / 90,996 | Kangaskhan was active for the Exeggutor and Gyarados knockouts, Venusaur for Charizard |
| 91,185 / 91,225 / 91,232 | Entered the Hall of Fame room, Oak's congratulations, then the team counter increment |

Venusaur finished at level 63 with 256,432 XP, 133/202 HP and just two Toxic PP. Mega Drain, Cut and Vine Whip were empty. Kangaskhan finished at level 27 with 21,689 XP, 96/96 HP, Bite, Rage, Strength and Surf. The remaining PP were 25/19/15/15.

**Recording.** The 640 × 800 H.264 movie is 1 h 41 min 25.1 s long. It contains 182,465 native PPU captures and 88 extra bookend frames at 30 fps, with 114 chapters and no audio. The checker matched all 458 PNGs to native captures. For the 454 distinct frames decoded from the movie, the minimum and mean PSNR relative to the PNGs were 33.40 dB and 37.45 dB. The MP4 SHA-256 is `e7d7396dfc1670095e1d338f0a4ed787da756d43035ab0b403ec0b0b8e862bb3`.

The Hall of Fame chapter opens on Oak's congratulations in `target/kanto_milestones/456_oak_congratulations_91225.png`. At `458_hall_of_fame_91232.png` the game is fading out and the HUD shows the first recorded team. The video ends there.

**Scope.** This experiment fits a single self-discovered history from a deterministic post-starter save. It gives no success rate on other starts, after an interrupted input, or under stochastic play. The [training search](#from-fuchsia-to-the-pokémon-league) uses population branching, hand-chosen region and event priorities, and scores derived from live map and battle data. The policy receives observations and its own recurrent state. No human demonstration, button sequence, coordinate waypoint, RAM edit or action override is involved. The [audit and playback commands](#audit-and-playback) separate the training archive, frozen policy, and post-play evidence.

## Earlier continuous result at Celadon

The complete four-badge policy, evaluation, proof, recording and screenshots are preserved in `target/kanto/celadon/`.

**One frozen neural policy earned four badges in a single live game.** It started in Oak's Lab, delivered the parcel, defeated Brock, Misty, Lt. Surge and Erika and finished in Celadon Gym. The 40,240 decisions covered 965,760 emulated frames, 50 distinct map IDs and 177 changes of map. Ivysaur reached level 39 with 55,330 XP and 105/108 HP. Its moves were Razor Leaf, Growl, Cut and Vine Whip, with 0/40/4/9 PP left. The trace shows 80 victories (72 trainer and eight wild), 172 opponent knockouts and no party blackout. Two trainer wins collided in the reward hash. The final badge mask was 0x0F, the number of distinct changed event bits was 95, the stage was 11 and the return was +1,610.5807. The Hall of Fame counter was zero.

| Decision | Milestone in the continuous run |
| ---: | --- |
| 0 / 138 / 454 | Started at Oak's Lab, collected the parcel, delivered it and obtained the Pokédex |
| 1,762 / 2,357 / 5,679 | Entered Viridian Forest and Pewter City, then received the Boulder Badge |
| 8,641 / 8,996 / 11,834 | Entered Mt. Moon, evolved to Ivysaur and picked up the Helix Fossil |
| 12,069 / 13,263 | Reached Cerulean City and received the Cascade Badge |
| 21,323 / 24,606 / 25,897 | Obtained the S.S. Ticket, boarded the ship and received HM01 |
| 26,426 / 27,127 / 27,575 | Taught Cut, used it in Vermilion and completed the second Gym switch |
| 29,007 / 29,046 | Defeated Lt. Surge and received the Thunder Badge |
| 29,609 / 31,466 / 31,552 | Reached Routes 9 and 10 and recovered to 89 HP |
| 31,800 / 31,963 / 34,720 | Entered Rock Tunnel, descended to B1F and emerged on southern Route 10 |
| 35,752 / 35,930 | Reached Lavender and recovered to 100 HP with 3 Cut PP remaining before the heal |
| 36,019 / 36,532 / 36,598 / 36,662 | Traversed Route 8, the Underground Path and Route 7 into Celadon |
| 36,791 / 37,214 / 38,633 | Used Cut in the city, entered the Gym and used Cut indoors |
| 39,405 | Defeated the seventh Gym trainer |
| 40,185 / 40,208 / 40,238 | Won the battle against Erika, set the leader flag and received the Rainbow Badge |
| 40,240 | End of the trained horizon in Celadon Gym |

The selected history has 2,482 ancestry nodes from bootstrap lane ID 84 to node 273665. It first differs from the Vermilion network's actions at decision 28,977. The student reached a minimum training logit margin of 1.101 after 1,350 epochs. The checkpoint SHA-256 is `52561b857a3800c0f5b0bbc8a74e811bd82aa84a92d1f4b6694ea9cf13e046ea`. A fresh live game matched all actions and all 40,241 observations including reset. An independent CPU pass reproduced the greedy choices from the saved observations. The trace verifier reconstructed all 40,241 WRAM images and checked the four leader rosters and victories. The SHA-256 of the trace is `cc97d92f13e1998630bfefbcafae3d4b5805f002ee4f8d2bfdc5332e074e3c50`.

The H.264 video runs for 44 minutes and 45.63 seconds. It contains 80,569 frames at 30 fps, including the bookends, and 61 chapters. All 213 PNGs matched the native PPU captures at 4× nearest-neighbor scale. The parcel delivery and Pokédex screenshots share a frame. The 212 distinct frames decoded from the movie had a minimum peak signal-to-noise ratio of 33.31 dB and an average of 37.28 dB relative to the stills. The MP4 SHA-256 is `6050915c632ce79c52cd103f7ede81ae4b9ebcbf5d0676807b312653bc9a2d78`.

The deterministic fit is specific to one self-discovered history. It establishes no success rate for other starts, stochastic play, interrupted inputs or recovery after a deviation. The [later exploration](#exploration-after-the-rainbow-badge) uses branching and a changing actor. These records measure different capabilities.

## Earlier continuous result at Vermilion

One frozen recurrent network earned **the Boulder, Cascade and Thunder Badges** in a single game from Oak's Lab. The 29,056 decisions covered 697,344 emulated frames, 36 map IDs and 148 changes of map. The run ended in Vermilion Gym at stage 10 with mask 0x07, 63 distinct changed event bits and a return of +1,043.6217. Ivysaur was level 30 with 22,723 XP, 49/83 HP, Razor Leaf, Growl, Cut and Vine Whip. It had 49 victories (41 trainer and 8 wild), 96 KOs and no party blackout. The Hall of Fame counter was zero. This version stopped after three badges. Its recording and policy are preserved in `target/kanto/thunder/`.

| Decision | Milestone in the continuous run |
| ---: | --- |
| 0 / 138 / 454 | Started with Bulbasaur, picked up Oak's Parcel, delivered it and received the Pokédex |
| 1,762 / 2,357 | Viridian Forest and Pewter City |
| 5,624 / 5,679 | Defeated Brock and obtained the Boulder Badge |
| 8,641 / 8,996 / 11,834 | Entered Mt. Moon, evolved to Ivysaur and took the Helix Fossil |
| 12,069 / 13,223 / 13,263 | Reached Cerulean, defeated Misty and obtained the Cascade Badge |
| 14,592 / 14,665 / 17,802 | Defeated the rival and reached Routes 24 and 25 |
| 21,323 / 22,409 | Received the S.S. Ticket and defeated the Cerulean Rocket |
| 24,117 / 24,606 / 25,735 | Entered Vermilion, boarded the S.S. Anne and defeated the rival with 10 HP left |
| 25,897 / 26,426 | Received HM01 and taught Cut to Ivysaur |
| 27,127 / 27,403 | Used Cut in Vermilion and entered the Gym |
| 27,550 / 27,575 | Activated the two switches |
| 28,838 | Learned Razor Leaf during the leader battle |
| 29,007 / 29,052 | Defeated Lt. Surge and obtained the Thunder Badge |
| 29,056 | Recording ended at the trained horizon |

The bag gained the ticket at 21,323, eight decisions before event 1372. The bag gained HM01 at 25,897, six decisions before event 1504. The badges and leader victories also occurred on separate decisions.

The selected trajectory runs from bootstrap lane ID 84 through 1,783 nodes to 206785. After 1,700 epochs its minimum training logit margin was 1.071. The checkpoint SHA-256 was `4b99b8261a75067030401c2dbf7962377c1b72aeb9d28ce5ad5d6a39a37403ce`. The live evaluation reproduced all 29,056 actions and 29,057 observations, including reset. A second CPU pass over the ancestral observations reproduced every greedy choice. The movie runs for 32 minutes and 20 seconds. It has 58,201 H.264 frames, including bookends, and 44 chapters. All 150 stills matched the native captures exactly. The two labels for simultaneous parcel delivery and Pokédex acquisition refer to the same frame. Across the 149 distinct decoded frames, the minimum peak signal-to-noise ratio relative to the PNGs was 33.25 dB. The MP4 SHA-256 is `a81db635d6747e5ecfe1f850c03026a6d81d7b80b2329b11b97528d63fadefe0`.

**Scope of the evidence.** This is a fit to one successful self-discovered history. The live policy takes observations and recurrent state. The training curriculum includes manually chosen map-level priorities. Evaluation never loads them. The [continuation to Celadon](#from-vermilion-to-celadon) explores beyond Vermilion. It has no bearing on the success rate of this frozen network.

## First continuous result at Cerulean

A single greedy network ran from Oak's Lab for **13,264 decisions** (318,336 emulated frames). It acquired **two badges**, the Pokédex and a Helix Fossil. Ivysaur ended the run at **level 22**, 10/62 HP, with 7,709 XP. The player remained in Cerulean Gym. No party blackout was observed. WRAM showed 26 distinct flipped event bits, 26 wins (8 wild and 18 trainers), 42 opponent KOs, stage 6, mask 0x03 and zero Hall of Fame teams. The sum of the environment rewards was +563.9484.

| Decision | Live event |
| ---: | --- |
| 0 | Oak's Lab, Bulbasaur level 5, D74E = 0 |
| 138 | Parcel in bag at the Viridian Mart |
| 337 | Parcel left the bag at Oak's Lab |
| 454 | Delivery and Pokédex, D74E = 3 |
| 894 / 1,129 | Route 2 and first wild victory |
| 1,762 / 2,198 | Viridian Forest and first trainer victory |
| 2,357 / 2,670 | Pewter City and Pewter Gym |
| 4,046 | Pewter Center restored 4/32 HP to 32/32 |
| 5,624 / 5,679 | Brock defeated and Boulder Badge acquired |
| 6,071 / 8,585 | Route 3 and western Route 4 |
| 8,641 / 8,996 | Mt. Moon 1F and evolution to Ivysaur |
| 9,160 / 9,191 | Mt. Moon B1F and B2F |
| 11,820 / 11,834 | Super Nerd defeated and Helix Fossil picked up |
| 12,069 / 12,089 | Cerulean City and Cerulean Center |
| 12,223 / 12,434 | Bide learned and Cerulean Gym entered |
| 13,220 / 13,262 | Misty defeated and Cascade Badge acquired |

The continuous run visited 20 distinct maps. The training trajectory spanned 796 ancestry nodes beginning with bootstrap lane ID 84 and ending at node 89537. Its minimum training logit margin exceeded one after 900 epochs. All 13,264 actions and all 13,265 observations matched the ancestral path exactly in live play. The exported checkpoint's SHA-256 is `9abb347578f7236062ec5d6c931e2c88371257b6e6511788fa5a89992bff5a8d`. The recording contains 26,617 H.264 frames at 30 fps in 640 × 800 yuv420p, including the HUD and brief bookends.

This first snapshot ends at Misty. The [continuation](#continuing-from-the-cascade-archive) reused the population of machines at the same point in training. The longer student followed a different branch through Cerulean. The files from this earlier recording are preserved in `target/kanto/cascade/`.

## Starting point

The only root is `states/rl_oak_parcel/start.state`, SHA-256 `c152482e04c9032df7830f62d0e5635b586c03777a06a14c4a78ed472d003dfe`. The English `red.gb` is `5ca7ba01642a3b27b0cc0b5349b52792795b62d3ed977e98a09390659af96b7b`. Both hashes are checked before starting a machine. At reset the player is in Oak's Lab at (5, 4) with no badges, D74E = 0, an empty bag, and ₽3,000. The party consists of Bulbasaur (species 0x99), level 5, 135 XP, 20/20 HP, attack 10, defense 10, speed 10 and special 11. It knows Tackle (35 PP) and Growl (40 PP).

## Learning system

1. **Bootstrap.** The [previous parcel policy](PPO.md) sampled 544 decisions in each of 512 live machines. At the end 365 had the Pokédex. The first 64 successful machines seeded the bank. The small scout learned from the policy's observations and actions with extra weight on successful movement. The only outside model in this process is the parcel policy trained from this same start.
2. **Branching.** Of 512 lanes, 128 keep running continuously from reset. The other 384 draw self-discovered parents from 2,048 GPU slots. The scout embeds the stage and move IDs, sees menu, facing, PP and health features, and has separate battle and overworld logits. Per-lane output bias noise stays fixed for 16 decisions. Each action is sampled from the resulting neural logits. The optimizer reinforces combat actions on segments that inflict damage or win. This is reward-weighted self-imitation and population search after the initial PPO policy.
3. **Selection.** Every 16 decisions, 64 offspring enter the ring. Selection combines novelty, age, fitness, random perturbations and tile diversity. Some slots keep alternatives at the same battle tile. The curriculum gives training credit for reaching named regions, leveling, surviving, or recovering. For return visits it can weight parents near a transition or healing interaction previously observed by the population. No coordinate list or button sequence is supplied. These priorities rank training parents and offspring.
4. **Optional Dyna.** The 262,144-entry GPU table keys on stage, map and tile. Each key has four facing states, text and menu, with six empirical outcomes per action. A compact list of occupied keys drives 32 warm Bellman sweeps per segment. Eight updates on batches of 2,048 sampled keys train a neural action head. Battles and restores are excluded from the transition model. The table starts fresh on each training invocation. The log reports rejected keys, excess outcomes and occupied keys in that order. The original parcel layout remains at 8,192 entries with 192 sweeps.
5. **Distillation.** The selected path is recovered by following immutable parent IDs back to one bootstrap lane. A recurrent student sees the current live observation and its own hidden state. A fixed 512-wide fading recurrent layer mixes the observation history. A trained 1024 → 512 → 256 → 8 readout imitates the agent's decisions. The model receives no step number, return, emulator counters, random seed, outside action history, or Dyna table. The previous input is part of the live observation. The student deliberately fits a particular successful history and may fail on small deviations.
6. **Evaluation.** A single fresh Blood machine loads the verified start once. Greedy decisions run for the checkpoint's fixed horizon, 24 Game Boy frames per decision. Inference loads only model weights and metadata. With `--audit` the evaluator opens the self-generated lineage *after* the last decision and compares the complete action and observation histories. No archive, intermediate save or action override is used in play.

## Sensing and rewards

`gbxcule_kanto.cu` reads WRAM at decision boundaries. The 160 features are named in `src/gbxcule/rl/blood_kanto_env.py`. The first 48 retain the parcel interface. Additional channels include party totals, lead and active statistics, moves, PP, enemy and trainer information, cursor and scroll state, item and skill masks, and persistent milestones. The local Red symbols put `wJoyIgnore` at CD6B and `wTextBoxID` at D125. CFBE and CF94 are also exposed as raw channels. Item 0x30 is Card Key. 0x2A is Helix Fossil.

Each machine has 128 words of episode history and an 8 KiB byte table. The history, curiosity table, observations, packed pixels, CPU registers, cartridge RAM, machine memory and serial state all travel with a branch. A step runs on the PyTorch CUDA stream. Sync debugging is set to `error` for branch restores, sampling, emulation, observations and training updates. At segment boundaries the host reads results for selection, logging and persistence. Checkpoints and cooperative lock handoffs also synchronize.

| Signal | Credit and limit |
| --- | --- |
| Stage | Count of 28 latched item, skill and story milestones plus the eight badge bits. Multiple simultaneous milestones advance the count together. A new epoch renews map and tile novelty. |
| Exploration | 0.03 per hashed tile and 0.5 per map in the epoch. Collisions can suppress tile credit. The 256-map set is exact. |
| Events | 0.2 for each previously unseen bit differing from the reset image at D747–D886. Eighty 32-bit words remember both initial polarities. Repeated flips give no further credit. |
| Story | 10 per milestone, another 50 for delivery and 1,000 for the first Hall of Fame team at D5A2. Consuming an item or forgetting a move cannot undo credit. |
| Badges | 100 times the new badge count per newly obtained badge. |
| Level | 2 per level above the previous high-water mark of summed party levels. |
| Battle | 0.01 per new low in enemy HP, up to 256 damage per episode. The first eight wins give 0.5 each. A win requires a live enemy, knockout, win result and surviving party. Distinct trainer wins give 3 through a 512-bit hashed set. Collisions can suppress credit. |
| Healing | 0.5 once per episode for recovering from at most one-third HP to full in a Center at unchanged max HP. |

The kernel tracks both Snorlax encounters, the fossils, ticket, scope, flute, teeth, keys, HMs, party HM knowledge, Silph Giovanni, the Elite Four, champion and Hall of Fame. The detector tests include isolated WRAM fixtures. The trace separately records the events reached in a live game. The diagnostic damage and win counters continue after the dense reward caps. Some training objectives use those counters to rank branches, so the population can still over-prioritize fighting.

## Training experiments on GB10

Generations are zero-based. Each generation adds 8,192 policy decisions. Bootstrap added 278,528. The curriculum evolved during the experiment. It uses hand-selected broad map and battle objectives, plus self-discovered interactions. The table records what happened in these runs. Generation counts are not estimates of reproducibility.

| Generations | Objective and findings |
| --- | --- |
| 0–83 | Exploration after parcel delivery reached Route 2 without winning a fight. |
| 84–131 | Combat pressure produced wild wins, level 8 and entry into Viridian Forest. |
| 132–167 | Forest exploration preserved PP but gave up trainer progress. |
| 168–239 | Prioritizing trainers reached level 10 and two Bug Catcher wins. Tackle ran out. |
| 240–263 | Revisited the population's pre-trainer bank with Dyna and a preference for tougher opponents. One win was sufficient to reach the north gate with PP left. The always-running lanes continued forward. |
| 264–311 | Recovery and higher-entropy dialogue exploration reached Pewter City and restored Tackle to 35 PP in its Center. |
| 312–395 | The initial gym objective penalized low PP even when the battle structure was stale during introductions. Removing the penalty led to a gym trainer win, level 11 and 4/32 HP. |
| 396–503 | Repeated exploration struggled to recover. Training on previously observed visits to the Center found the building, then prioritizing earlier healing contexts found the interaction. HP rose to 32/32. |
| 504–563 | The scout returned to the Gym and defeated Geodude. The second opponent's defense and Tackle consumption stalled further progress. |
| 564–599 | Crediting use of multiple moves relative to observed PP per move ID encouraged Leech Seed. Onix fell, Bulbasaur learned Vine Whip and the first badge arrived at node 38849. |
| 600–683 | After Brock, repeated attempts to recover PP stalled outside the Center. Position and map updates straddle decision boundaries. Filtering noisy transition coordinates alone did not solve the problem. |
| 684–731 | The scout reached Route 3 and level 15 but used up both damaging moves. |
| 732–779 | A level-14 branch after two Route 3 trainer wins returned to Pewter and recovered to 38/38 HP with 35/40/10/10 PP. Favoring conserved resources took it back to Route 3. |
| 780–851 | With fresh PP, expedition training beat four more Route 3 trainers on this path. The level-16 starter remained Bulbasaur. |
| 852–887 | Dispersal favored branches far from the observed entrance of each map. The scout finished the Route 3 trainers, reached level 17 and archived a rare Route 4 arrival. |
| 888–923 | Mt. Moon 1F trainer win. The first battle objective still valued a lingering victory screen above returning to exploration. Some offspring completed the evolution to Ivysaur at level 18. |
| 924–959 | Favoring the higher max HP and completed battles kept the evolved branch. It reached B1F and then B2F, repeatedly entering the same small section. |
| 960–995 | Revisited the evolved 1F population with a distance field computed from earlier visits. It reached another B2F section via a different staircase. |
| 996–1019 | Recomputed the field with the second section included, then revisited 1F again. The third approach connected to the deeper Team Rocket fights. |
| 1020–1079 | Ivysaur beat two Rockets. All Tackle and Vine Whip PP were gone by the time it confronted the fossil trainer. |
| 1080–1139 | A preference for recovering HP and preserving scarce moves let Ivysaur take down Grimer using Leech Seed and Growl. It then stalled against Voltorb. |
| 1140–1199 | A higher weight on damage let the population trade a hit for getting Leech Seed started. Voltorb fell, but the same objective favored delaying the next attack with only 11 PP left. |
| 1200–1235 | Removing PP conservation and crediting completed turns got Leech Seed started on Koffing. After 50 PP-consuming turns against the fossil trainer, the game used Struggle. The scout won the fight, picked up a fossil, and advanced to stage 5. |
| 1236–1259 | Favoring B1F selected a staircase leading back toward 1F. A different discovery exposed a weakness in first-slot PP as a proxy for a Center visit. The agent taught itself Bide (TM34), replacing depleted Tackle. |
| 1260–1271 | Dispersal on B2F drew branches away from the exit. |
| 1272–1307 | Revisited the post-fossil bank with the outdoor region reward alone. This reached eastern Route 4, Cerulean City and its Pokémon Center. |
| 1308–1319 | Transferred the population's observed Pewter healing contexts to the Cerulean Center. The branch restored all four moves. It had independently learned Bide while inside the Center. |
| 1320–1331 | Reached Cerulean Gym. The initial restoration filter also read the stale battle buffer during trainer introductions. |
| 1332–1367 | Restricted the restoration check to the overworld. The scout beat the Swimmer and dealt 40 damage to Goldeen with Bide. |
| 1368–1403 | Restored the move-diversity objective. The second trainer and Misty fell, with 10 HP left after two level gains against Misty. Four of the 64 retained endpoints at generation 1391 had the second badge. |

## First frontier results at Cerulean

The audited bank contains 2,048 active slots. Across 1,404 generations and 11,780,096 policy decisions including bootstrap, the audit checked 90,368 nodes (512 roots plus 89,856 descendants). All recorded joins matched. The SHA-256 of the recorded actions and parent links is `2a32ec1aefde9e8cede5d872782f6379321c88fb52e6c2268e52adec022dc146`. The archive saw 32 distinct map IDs across all retained segments, including intermediate frames. Before selection, the branch endpoint histograms covered 35 map IDs. Museum 1F, Pewter Mart and the Bike Shop were observed but did not survive selection. The archived maxima were stage 6, 2 badges, 26 changed event bits, level 22, 7,709 XP, 26 victories, 18 trainer wins, 42 enemy KOs, and zero Hall of Fame teams. Node 89537 in Cerulean Gym was the first retained two-badge endpoint. Additional branches had the same peak and moved around Cerulean. At this point no branch had obtained the S.S. Ticket.

The 128 continuous *training* lanes ran for 23,008 decisions each under the changing stochastic scout. Their best endpoint had zero badges. Across these lanes the maximum lead level was 9, the maximum win count was 13 and none won a trainer battle. This gap is one reason for distilling an elite lineage. A smaller preliminary distillation ran for 1,232 decisions from reset, reached Route 2 and won two wild battles. Its actions and observations matched its own lineage.

Dyna was enabled in 552 generations. The largest per-invocation support had 1,437 occupied keys. Both overflow counters stayed at zero. The CUDA support test inserts 32,768 synthetic keys and checks the backed-up values. The 262,144-key capacity has not been stress-tested to saturation in gameplay.

## Continuing from the Cascade archive

A second bank, `target/kanto/league/`, shares the first 1,404 generations of history with `target/kanto/scout/`. Its generation and decision totals **include** that common prefix. These are two snapshots of one experiment. The initial checkpoint and its video were preserved before continuing. The same 128 unbranched training machines continued alongside the 384 branching lanes.

### Returning for treatment

The depleted Ivysaur had 10/62 HP and 2 Vine Whip PP after Misty. The scout could stand near the nurse for hundreds of decisions while navigating unrelated menus. Matching the facing, text border, menu flag and list size from successful heals made a difference even when the coordinates were identical. In 36 generations of position-based prioritization the best branch stayed at 10 HP. The first generation with the additional fields restored all 62 HP. This was a sequential experiment on a changing population. It does not establish a success rate.

The trainer now has a directed graph of one-tile walks mined from saved observations. The training score for returning to a previously reached map uses reverse breadth-first search from observed crossings. With `--stable`, it also connects the tiles surrounding observed warps. An edge records a location pair and no action. There is no graph lookup in the student. This helped when a building separated the scout from a familiar exit. For 36 generations using coordinate distance it stayed in Cerulean. Ranking by distance on 396 connected tiles led to Route 24 within three generations.

The optional `--resupply` objective tracks the highest observed PP for each move ID. It compares out-of-battle branches at the leading stage and trainer count. If none has more than the requested fraction of each move's PP and 35% HP, priority switches to previously observed connections to a Center and successful healing contexts. A fully recovered parent seeds the next segment and exploration resumes. Training logs mark these periods with `recovering`. The trainer does not write HP, PP or positions. The return objectives and graph are only used to rank parent and offspring machines between segments.

### Continuation log

| Generations | What happened |
| --- | --- |
| 1404–1457 | Two attempts to repeat earlier healing visits stalled. Including interaction features in the priority worked at generation 1440. |
| 1458–1559 | Vine Whip ran out after the rival's first three Pokémon. Leech Seed, Bide and Growl let Ivysaur survive Charmander. Trainer win 19 at generation 1542, then Route 24 at 1547. |
| 1560–1655 | The population returned to Cerulean for PP, won twice on Nugget Bridge and ran dry in the third battle. |
| 1656–1715 | A post-victory parent made it back to the Center in four generations. The population then stalled near a building in Cerulean. |
| 1716–1835 | Empirical walking distance brought back the recovered branch. Wins three and four on the bridge led to a successful automatic return for PP at generations 1767–1774. The population then beat the fifth trainer, the Rocket and the optional trainer. Route 25 appeared at generation 1813. |
| 1836–1895 | The recovery score learned connections across maps. The PP threshold rose from 20% to 40%. A Hiker fell on Route 25, then the prior return bonus kept drawing offspring toward Route 24. |
| 1896–2039 | Linked observed transitions between maps, focused the graph on Route 25 and rewarded distance from its observed entrance. Reached level 26, 32 trainer wins and the Lass near the far end of Route 25. |
| 2040–2087 | Bide helped against Pidgey. The second Oddish was recovering faster than the agent could damage it. |
| 2088–2135 | The turn reward that helped with the fossil battle did not help here. The selected Oddish returned to 36/36 HP while Ivysaur dropped to 32 HP. |
| 2136–2171 | Returned to pre-fight parents and tried exploration without the battle bonus. No branch found another crossing in 36 generations. |
| 2172–2243 | Increased the PP threshold to 75% and combined return priorities with move diversity. This time Ivysaur started the fight with all ten Vine Whip PP, had four left against the last Oddish and finished it at generation 2229. Trainer victory 33 arrived at 2231. |
| 2244–2303 | Bill's house appeared among candidate endpoints at 2233. A selected branch reached it at 2244, triggered the Cell Separator, and received the S.S. Ticket. It appeared in the bag at 2279. At 2280, node 146433 had both the item and event 1372. This is the reason to check the bag and the quest event independently. |
| 2304–2387 | The archive kept returning to Bill's doorway. The map had updated to Route 25, while the coordinates still described a tile inside the house. The return score overvalued those branches. |
| 2388–2411 | Downweighting transitions in the last two decisions and allowing reversed observed walks as a training prior got past the doorway. The agent returned to Cerulean, healed and reached the trashed house. |
| 2412–2447 | Resumed after the emulator update described below. A bonus for reaching the house encouraged staying inside it. |
| 2448–2531 | Dispersal outside the house led to the Rocket and level 27. Reached Route 5, went through the Underground Path and emerged on Route 6. A level-20 Butterfree went down to 2 HP while Vine Whip ran out. |
| 2532–2597 | Returned to an earlier Route 6 parent to favor exploration. The next experiment favored Manhattan distance from the entrance. The best offspring kept congregating near the same dead end. |
| 2598–2651 | Inferred the long axis from the central 96% of unique tiles for each dimension on each visited map. Favored progress along that axis away from the observed entrance. This encountered a different trainer immediately, leading to victory at 2606. In the next battle, the second Pidgey survived at 6 HP because the population preferred conserving PP to spending it. |
| 2652–2699 | Removed the conservation objective and reintroduced a turn bonus. It cleared the second Pidgey in five generations. Against the third, repeated Growl spent dozens of turns with 5 enemy HP left. Leech Seed eventually worked, leaving Ivysaur on 21/75 HP and 7/11/4/0 PP. The agent won at 2698 and reached Vermilion at 2699. |
| 2700–2723 | Training first favored exploration across the city, then the previously successful healing contexts from Cerulean. The new Center restored HP and PP at generation 2716. |
| 2724–2747 | Limiting parent age to eight generations kept the refreshed branch in play. The scout crossed the dock, boarded the S.S. Anne at 2734 and reached the second deck at 2737. |
| 2748–2783 | On the second deck, the scout encountered the rival at 2749, reached level 28 and knocked out three of four opponents. With no Vine Whip left, it seeded Charmeleon. |
| 2784–2819 | Rewarding turns and survival brought Charmeleon to 19/56 HP. Ivysaur dropped as low as 4 HP and then regained 3 from Leech Seed. |
| 2820–2855 | Increased the weight for survival. The rival was defeated at 2837 with Ivysaur at 10 HP. The agent entered the captain's room at 2840. At 2855, node 183233 had item 0xC4 in the bag and events 1504 and 1505. |
| 2856–2867 | A survey objective grew the population of branches carrying HM01. The party still knew Bide, Growl, Leech Seed and Vine Whip. |
| 2868–2927 | Added a training bonus for unusual combinations of cursor, menu layout, text, scroll and stage. The bank explored TM11 and TM28 first. On the last generation, 54 retained endpoints had Cut in the third slot in place of Leech Seed. Node 187841 was the first of these. |
| 2928–2939 | Tested a separate optional bonus for selecting and opening the teaching dialogue of a bag HM. Cut was already learned before this bonus ran, so its contribution to teaching remains unproven. It reads candidate WRAM once at each selection boundary. |
| 2940–2975 | The observed walking graph and regional bonuses brought the scout off the ship, through the dock and back to Vermilion Center. Recovery restored Ivysaur to 78/78 HP and 10/40/30/10 PP. |
| 2976–2999 | Unassisted survey of the city, with extra weight for fresh and healthy branches, did not reach the Gym. |
| 3000–3047 | Combining menus with a bonus for facing either of two tree tiles kept selecting an adjacent outdoor tile numbered 0x50. No cut was observed. The supplied ROM's UsedCut routine at bank 03, address 6F54 accepts tree 0x3D in tileset 0 and 0x50 in tileset 7. The trainer now distinguishes the tilesets. |
| 3048–3083 | After the tileset correction, 0x3D appeared in wCutTile at generation 3049. This field persists after the interaction. Branches still tended to dwell in unrelated menus and none entered the Gym. |
| 3084–3095 | Switched to distance from previously explored tiles. Four candidates arrived in Vermilion Gym in generation 3086, including node 198017. |
| 3096–3107 | Scoring the current lock flags, independently of one-time event credit, produced the first open switch at 3097 and both at 3099. At the next checkpoint 515 slots had both locks open. |
| 3108–3119 | An excessive survival weight discouraged starting a new battle while the active HP buffer still held the previous fight's 10 HP. |
| 3120–3179 | Removing the extra survival weight led to three trainer wins. Two distinct opponents, class 4 ID 8 and class 41 ID 3, hashed to the same bit 396. The final win advanced the total wins count and gym flag but missed the three-point trainer credit. The resulting bonus for remaining in battle held back exploration. |
| 3180–3227 | Crediting completed battles during parent ranking overcame the collision. Lt. Surge appeared at 3200. Ivysaur beat Voltorb, reached level 30, learned Razor Leaf, then defeated Pikachu and Raichu. The earliest three-badge endpoint was node 206785 at generation 3223. All 64 retained endpoints had three badges in the next generation. |

### Verified three-badge archive

The 3,228-generation snapshot accounts for 26,722,304 sampled decisions. The audit checked all 207,104 nodes and 2,048 active slots. There were 58 distinct map IDs in retained segments, 54 among their endpoints, and 66 in the preselection endpoint histograms. The digest of actions and links was `337c790f43271a844024e5d41238ef521c360535eaea43a7ff1a160d5ec5a1dc`. Node 206785 had 3 badges, a level-30 Ivysaur with 22,723 XP, 63 changed event bits, 49 wins, 96 KOs and no Hall of Fame team. The victory counter and preceding battle types give 41 trainer wins, one more than the 40 unique trainer rewards. The audit and trace report the former as `trainer_victories` and preserve the latter in `trainers`.

The 128 unbranched stochastic training lanes ran for 52,192 decisions apiece. Their endpoint maxima were level 10, 20 wins, no trainer wins and no badges. The single distilled trajectory comes from the branching population. It does not measure success rates across these independent lanes.

### CUDA migration at generation 2412

Training paused after generation 2411. The complete saved bank had SHA-256 `e7c9ec9ed2825553f281c7647f505e83ad0425a5bd446b14724f161729307542`. We applied the two [live emulator optimizations](CUDA_LIVE.md), rebuilt the CUDA library and PyTorch bridge, and resumed that same bank. The new `work` buffer holds the prior decision's scheduling information. It travels with its parent on a branch. Missing values in older snapshots initialize to zero. The state layout for the game remains ABI v7.

As a separate check, we started twice from the older 2388 checkpoint. With scheduling enabled and disabled, the actor independently sampled 24 generations under the saved RNG state. Both runs matched every original archived action, observation, node ID and parent ID. All game and episode buffers for the final 2,048 slots and the 128 continuous training machines matched, as did the actor weights. This adds no new exploration to the reported decision count.

For this short 512-lane workload, median estimated end-to-end training rates were 7,195 decisions/s before migration, 6,999 grouped and 6,954 ungrouped afterward. Those estimates use the 20 adjacent lineage file timestamp differences within uninterrupted segments in each run. They include training, scoring and logging. Clock speed, thermal state, file writes and other host activity are uncontrolled, so these runs do not show a speedup for the small scout. The separate 32K-lane measurements in the emulator report use a different workload. The grouping switch remains available as `--group`.

## From Vermilion to Celadon

For this continuation, `tunnel` starts as a copy of `league` at generation 3228. Its training history includes both earlier snapshots. The verified three-badge checkpoint, audit and video are unchanged by these experiments. The four-badge student draws its history from this longer bank.

| Generations | Frontier findings |
| --- | --- |
| 3228–3251 | Learned walking connections could get back to the gym entrance. The tree had returned after the map change and blocked access to the rest of Vermilion. |
| 3252–3299 | Restored the local Cut priority. Reached Route 6 at 3254, the Underground Path at 3259, Cerulean at 3266 and Route 9 at 3282. |
| 3300–3347 | A four-opponent fight brought the lineage to 100 KOs. The long-axis score then drew it into a dead end on Route 9. |
| 3348–3383 | The distance-based maze bonus reached a second corridor where encounters were penalized. |
| 3384–3443 | Reintroduced battle credit and limited parent age. Defeated four additional trainers, reached level 32, entered Route 10 at 3440 and found the Rock Tunnel Center at 3443. Its first two retained arrivals still had Ivysaur, with 54/89 HP. |
| 3444–3455 | Transferring the Vermilion healing context led to full recovery at 89/89 HP with 25/40/30/10 PP. |
| 3456–3527 | Reached Rock Tunnel 1F at 3466, B1F at 3476 and level 33. The population won several fights en route, depleting Razor Leaf from 25 PP to 7. |
| 3528–3563 | A return to a different component of 1F and further trainer fights brought Ivysaur to level 34. The best combat branch ran out of Razor Leaf. |
| 3564–3575 | Favoring a floor by map ID alone favored the old staircase back to explored ground on B1F. |
| 3576–3611 | Revisited the population from before the detour. Equal floor scores and distance from explored cells found a new part of B1F. The maze objective avoided a trainer at the edge of that area. |
| 3612–3659 | Restoring combat pressure yielded three more trainer wins, level 35 and 138 KOs. Both Grass moves were out of PP. Cut still had 30. The actor sampled floor changes but none survived selection toward the end of the segment. |
| 3660–3719 | Added distance from the earlier population's frequently visited cells to combat and PP scoring with `--unexplored 5`. Reached a third part of 1F, beat two more trainers using Cut and reached the southern part of Route 10 at generation 3690. The level-36 starter was still Ivysaur. Another Hiker then wore down its health and PP. |
| 3720–3743 | Won the fight, but the survey objective kept selecting the same outdoor tile immediately before another trainer encounter. The best branch had 70 wins and 11 PP left on Cut. |
| 3744–3779 | Reintroducing battle credit beat the Hiker. Another trainer's second Pokémon then survived on 12/69 HP. The branch had 29 HP and only Growl had PP. |
| 3780–3803 | The bank still contained 158 overworld endpoints after the Hiker victory. Restoring the survey objective and adding exploration credit found Lavender Town immediately, reached its Center at 3783 and avoided the optional trainer. |
| 3804–3815 | Transferred the previously successful Vermilion healing context. At 3805 the starter was back to 100/100 HP and 25/40/30/10 PP. |
| 3816–3839 | Reached Route 8 in the first generation. The initial spreading objective did little because the population had no prior stable entry for the new map. |
| 3840–3875 | A new estimate of the map's long axis and a bonus for unexplored areas found another trainer and level 37. The leading cells then clustered in a dead end. The central 96% of tile positions initially spanned 10.84 columns and 11 rows. With the new samples these spans changed to 18.36 and 13, flipping the estimated long axis. |
| 3876–3899 | Recomputing the axis with the wider sample and allowing older parents reached the east–west Underground Path at 3879, Route 7 at 3883, Celadon City at 3887 and its Center at 3888. The first city endpoint was node 249281. |
| 3900–3947 | The Cut bonus found tree interactions. While 1,793 of 2,048 slots at generation 3936 held the tree marker, no candidate had reached the Gym. The marker persists even when the machine has moved to a different part of town. |
| 3948–3983 | Scoring distance from visited tiles more heavily favored a quiet corner of Celadon. Two of the earlier endpoints with the old Cut marker still faced a tree. |
| 3984–4019 | Revisited the previous bank. The new `--trees` objective records the tile immediately ahead when a branch observes a tree and rewards standing on previously blocked tiles. One of 384 candidates entered Celadon Gym at generation 4003, node 256705. The next generation produced 277 Gym arrivals. |
| 4020–4103 | The scout beat four Celadon Gym trainers and reached level 38. Some branches replaced Razor Leaf with Growth. The leading branch retained Razor Leaf with 1 PP, along with Cut at 23 PP and Vine Whip at 10. None of the 2,048 slots had recorded a successful indoor Cut. |
| 4104–4139 | The same tree objective works with the Gym tileset. The archived machines occupied a previously blocked tile. At generation 4140, 2,047 slots carried the indoor marker, and 1,762 were standing on the same tile. |
| 4140–4211 | The agent defeated three more trainers inside the Gym. Ivysaur reached level 39 with 105 HP, 79 wins and 169 KOs. Continuing to reward positions distant from prior play concentrated the population around the same few cells. |
| 4212–4271 | Removed the distance bonus and shortened parent age. While the population was still stuck, the text screen showed repeated attempts to teach an incompatible BubbleBeam TM. At 4247 two retained endpoints entered the leader battle. Ivysaur used the remaining physical damage PP to beat Erika's Victreebel, Tangela and Vileplume. The first retained Rainbow Badge came at generation 4268, node 273665. |

### Four-badge archive

The 4,272-generation snapshot includes 35,274,752 policy decisions. The audit checked all 273,920 nodes, 2,048 occupied slots and the initial root hashes. The digest of actions and links was `3786651026db2302ac37b728bf72766b2e27ae434740b62dfa2c9446a9f746bf`. Across the archive there were 77 distinct maps on retained paths, 70 at retained endpoints and 94 among all candidate endpoint histograms. The archive representative, node 273920, received the fourth badge at 40,234. The continuous policy used a different branch, node 273665, and received it at 40,238. The best four-badge endpoint contained a level-39 Ivysaur with 55,330 XP, 105/108 HP, 80 wins, 72 trainer victories, 70 trainer rewards and 172 KOs. The 128 unbranched, evolving scout lanes ran for 68,896 decisions apiece. Their endpoint maxima were 22 wins, level 10, zero trainer rewards and zero badges.

## Exploration after the Rainbow Badge

The `rocket` bank continues from generation 4272. Its decision and node counts include the previous snapshots. The later branches have structural audits only. The extra map and interaction priorities affect parent selection. There is no change to inference.

| Generations | Frontier findings |
| --- | --- |
| 4272–4295 | The tree bonus that got the population into the middle of the Gym interfered with leaving it. The elite stayed on the old tree tile. |
| 4296–4319 | Keeping the learned return graph and disabling the tree bonus reached the city at 4297 and the Center at 4305. |
| 4320–4331 | Transferring the Vermilion recovery context restored 108/108 HP and 25/40/30/10 PP. |
| 4332–4403 | Reached the Game Corner at 4350, beat the Rocket at 4362 and found the entrance to the hideout at 4367. The population reached B2F at 4368 and B3F at 4370. Two more trainer victories brought it to level 40. The second of these wins produced no additional hashed trainer credit. |
| 4404–4451 | Reached B4F at 4404. The new hideout objective checks flags and counts only occupied bag slots with positive quantity. At generation 4416 there were 131 snapshots with the drop flag and zero with item 0x4A. The first inventory sample I checked with a Lift Key was at generation 4440, with 65 keys in 2,048 bags. At generation 4452 there were 833 bags with a key. |
| 4452–4487 | The graph of observed return paths led to B2F at 4456. The scout found the lift at 4470. All 2,048 slots at 4476 contained the key. |
| 4488–4511 | The population entered the lift and opened its menu. At 4,512, only four retained lift states had a populated floor list. One pair of exit records indicated B1F. The other settled pairs indicated B2F. No candidate arrived on B4F. |
| 4512–4571 | The new lift objective recognizes the game's three-floor menu and gives credit when both actual door records agree on a higher-priority destination. It supplies no action or cursor index. At 4513, 28 candidates reached B4F from the lift. The first two guard wins arrived at 4523 and 4539. At 4551 the scout beat Giovanni. Node 291969 at 4554 carried the Silph Scope. Of the 2,048 machines at 4560, 532 had the Giovanni flag and 326 had the Scope. At 4572 there were 1,094 Scopes. |
| 4572–4607 | Changing the training priority to the return trip brought 54 candidates to B1F at 4575. The population won two more trainer battles at 4583 and 4592. It reached the Game Corner at 4593, Celadon at 4596 and its Center at 4599. All 2,048 stored machines had both the Lift Key and the Silph Scope at 4608. Razor Leaf had just 2 PP. |
| 4608–4619 | Transferred the Vermilion interaction again. Generation 4608 had full reserves at 25/40/30/10 PP, with unchanged 113/113 HP. No low-HP healing reward was due. |
| 4620–4643 | The observed transition graph and floor priorities reached Route 7 at 4620, the Underground Path at 4623, Route 8 at 4627, Lavender at 4634 and Pokémon Tower at 4635. The scout reached 2F at 4637. Survey mode kept favoring branches just before the rival battle. |
| 4644–4715 | Combat and PP credit led to a five-opponent rival win on 2F at 4663. At 4668 there were 257 retained machines with event 239. Entered 3F at 4670 and beat two trainers. Entered 4F at 4688, beat two more trainers and reached 5F at 4712. The level-42 starter had 91/116 HP, 9 Razor Leaf PP and 9 Vine Whip PP on the final elite. |
| 4716–4799 | The new `--trainer-credit` counts only trainer damage and victories for the extra branch score during a training invocation. `--tower` values PP on 5F and the ghost encounter and rescue on the upper floors. Reached level 43. After a 5F trainer win, HP rose from 94 to 119 and Razor Leaf from 7 to 25 PP in the purified zone at 4725. One candidate reached 6F at 4727. The population beat three more trainers, encountered the level-30 Marowak at 4766, set flag 271 at 4770 and entered 7F at 4771. The first Rocket fell at 4792. |
| 4800–4809 | Corrected a battle counter and tried again from the retained generation-4776 bank. The parent cutoff admitted only states from before 4764. The actual first parents were all from 4762 or 4763. A new branch beat Marowak at 4809, this time with the win, KO and event all observed. |
| 4810–4883 | Reached 7F at 4810. Won three Rocket battles at 4831, 4844 and 4863. Both rescue flags changed at 4869. The game brought the player to Mr. Fuji's house at 4870. At 4872 there were 132 machines with both rescue flags and zero with a Poké Flute. The first Flute appeared in the bag at 4873, ahead of event 296 at 4874. At 4884 there were 648 bags with the Flute, one of them already in the Lavender Center. |
| 4884–4895 | The earlier visit to the Lavender Center allowed another transfer of the recovery interaction. Refilled to 122/122 HP and 25/40/30/10 PP at 4885. |
| 4896–4907 | Reached Route 12 at 4897 and the gate at 4898. The same Route 12 map ID occurs on both sides of the gate. The gate bonus kept the population inside, even when the actor sampled both exits. |
| 4908–4967 | The estimated long axis of Route 12 distinguished the two exits. Ivysaur won three battles against Fishermen at 4918, 4927 and 4943, keeping full HP and 16 Razor Leaf PP. The population then crowded the same end of the pier for 24 generations. No retained machine at 4968 was adjacent to Snorlax. |
| 4968–4991 | Replaced the axis estimate with distance from previously explored tiles. By the 4980 checkpoint, 392 machines were next to Snorlax with the Flute in bag slot 12. None had scrolled the list. At 4992 there were 988 such machines and no active Flute list selections. The first version of `--flute` rewarded only adjacency and matching item indices. |
| 4992–5027 | To distinguish the bag from unrelated menus, the bonus now checks the list pointer against D31D, list length against the bag size and visible list bounds. It scores distance from the cursor and scroll offset to the observed Flute slot. The population played the Flute, woke Snorlax and started a battle at 4996. At 5004 the archive included five live encounters. At 5016 the screen buffer contained the Flute, awakening and attack messages. The menu bonus still favored staying in menus. No damage was retained in this segment. |
| 5028–5051 | Disabled the menu bonus. There were 45 live Snorlax encounters in the 5052 bank, plus 1,971 adjacent states still carrying the selected item. The normal wild-battle penalty kept favoring the wake-up dialogue. The damage counter stayed at 11,208. |
| 5052–5059 | Increased encounter credit relative to the transient wake-up flag. Node 324289 fought a level-30 Snorlax from decision 49,781. HP went from 142 to 19 to 0 as Razor Leaf PP went from 16 to 14. The KO was at 49,848, victory 106 at 49,905, and the change to stage 14 at 49,919. The checkpoint at 5064 had 258 machines with event 1167. Ivysaur reached level 45. |
| 5060–5123 | Two more Route 12 wins led to Route 13 at 5086. The population kept taking fights. Ivysaur reached level 46 at 5113 and ran out of Razor Leaf. At the checkpoint it had 121 HP and 28/10 PP for Cut and Vine Whip. |
| 5124–5159 | Survey mode with distance from visited tiles finished the previous fight at 5126 and crossed Route 13 without using additional PP. Entered Route 14 at 5138. All 1,173 retained Route 14 entries at 5160 were on the same five-tile stretch. One end led back to Route 13 and the other triggered a battle which survey mode avoided. |
| 5160–5195 | Enabling trainer credit beat the first Bird Keeper at 5170 and a second at 5185, but both victories collided in the hashed reward set. Ivysaur had 108 HP and 19/10 Cut and Vine Whip PP. |
| 5196–5231 | Restored survey mode. Route 15 appeared at 5204, the gate at 5207, Fuchsia City at 5209 and the Center and Gym at 5221. The scout avoided more battles and restored 127/127 HP and all four moves at the Center at 5229. |
| 5232–5243 | Selected for healthy parents and confirmed 891 full-resource entries at the end of the segment. |
| 5244–5339 | Retained the focus on trainer fights and survival while returning to the Gym. Five trainer wins came at 5263, 5281, 5293, 5314 and 5327. Ivysaur reached level 48 with 118 HP and 5 Razor Leaf PP remaining. |
| 5340–5411 | Removed the PP bonus. The last regular trainer fell at 5351. Reached Koga at 5356, level 49 at 5370 and won at 5384. The event count rose at 5386 and the first Soul Badge arrived at 5387. The 5388 snapshot had 127 machines with the leader flag and 47 with a badge mask of 0x1F. The trainer reward hash did not give credit for Koga. |
| 5412–5447 | Left the Gym. All 2,048 slots carried the badge by 5424. Distance from previously visited tiles drew the population into a small pocket of Fuchsia. Several candidates entered the Warden's house. None reached the Safari gate. |
| 5448–5483 | A second frozen novelty field led to several different corners and back out to the Route 15 gate. The scouts remained in the same part of town. |
| 5484–5567 | Recomputed the distance field every four generations as the scouts explored. They entered the Safari gate at 5504, the center area at 5511, east at 5514, north at 5536 and west at 5552. At 5568 all 914 retained entries in the western area were missing both the Gold Teeth and HM03. They had 138–254 steps left on the game's Safari counter. |
| 5568–5591 | Nearly equal scores for north and west let the scout use a different exit. At 5581 it picked up the Gold Teeth. It entered the Secret House at 5584, received HM03 at 5587 and set the next event flag at 5588. The checkpoint had 257 bags with both items, including 218 inside the house. The machines there had 15–58 Safari steps left. No step counter was changed. |
| 5592–5639 | The Safari counter reached zero. The game returned the scout to the gate at 5594. It reached Fuchsia at 5595, the Warden's house at 5603 and stage 18 at 5608. The inventory confirmed that the Gold Teeth had been exchanged for HM04 while HM03 was still in the bag. |
| 5640–5687 | The scout returned to the gate at 5646, entered the park at 5649 and reached the eastern area at 5652. At 5655 it encountered a level-25 Kangaskhan. At 5664 the archive contained 399 encounters and no catches. At 5670 the highest party level sum rose from 49 to 74. At 5676 there were 324 parties with a second member. In 323 the full record had been populated with Kangaskhan at level 25, 89 HP and two moves. |
| 5688–5711 | Menu exploration with an inventory score for new HM moves reached stage 19 at 5690 and stage 20 at 5692. Of 2,048 party records at the checkpoint, 1,240 had taught Kangaskhan both Strength and Surf, 110 just Strength and 698 neither. The original attacks were still present. |
| 5712–5759 | With both skills, the scout returned to the central area at 5722 and the gate at 5725. It left the park early and returned to town at 5726. All slots at 5736 had both HMs and both skills. The return graph with reversed walking edges then kept favoring a small area of town. |
| 5760–5771 | Using only observed walking directions, with a refreshed novelty bonus, reached Fuchsia Center at 5763. It had 487 retained entries at 5772. The two party members had 179/225 HP in total. |
| 5772–5795 | The recovery context transferred from Vermilion again. At 5773 the elite recovered from 179/225 to 225/225 HP with 25/40/30/10 PP for Ivysaur. At the final save all 2,048 slots had two party members with both skills on Kangaskhan. In 1,414 the party had full HP and Ivysaur had full PP. |

### Checking the ghost battle

The first Scope reveal recalculated the wild opponent's maximum HP. At node 305729, its HP changed from 81/81 to 80/80 before the first attack. At node 305793 a different branch showed 82/82, 80/80, 0/80 and the next event bit. The earlier detector expected the first maximum throughout the battle, so it missed the knockout and win. At the generation 4776 checkpoint, 321 machines had the Marowak defeat flag. The version of the counter used on those branches undercounts the fight. Those files are preserved unchanged.

The corrected CUDA detector can initialize from a changed maximum while an untouched wild opponent is still at full HP. It cannot increase the damage budget after a hit. A synthetic test checks both cases. In a second live encounter, node 308289 recorded 83/83 changing to 81/81 at decision 46,892, then 0/81 at 46,933. Damage increased by 81, KOs increased to 211, victory 99 registered at 46,955 and the event count reached 118 at 46,957. The four-badge student never encountered this recalculation. Its evaluated trajectory ends in Celadon Gym.

The `--revisit-before` filter limits the retained parents by original node ID. It leaves the earlier trace, current policy, random streams and continuous lanes intact. Its selection mask survives a checkpoint until those slots are replaced. The `--trainer-credit` score starts at zero at invocation boundaries, with the existing episode statistics still in the observations. It has no effect on the CUDA rewards or the student's inputs.

### Using the Poké Flute

The interaction score checks adjacent sprites, the current bag and the game's own item list. In the supplied ROM, Snorlax is picture 67 in the sprite sheet pointer table. The code subtracts the map border from the live sprite data to test adjacency. It contains no Snorlax coordinates. In particular, playing the Flute on an empty tile does not advance the stage. The training objective can favor a relevant encounter and a menu context. Each action still comes from the actor. The route event and the actual knockout and victory are reported separately.

### Koga with two Razor Leaf PP

In the ancestry of node 345537, class 38 appeared in Fuchsia Gym at decision 54,272. Ivysaur spent its last two Razor Leaf PP beating a level-37 Koffing. The remaining opponents were Muk (level 39), Koffing (37) and Weezing (43). Cut dropped from 30 to 19 PP. The last opponent fell at 54,662. Victory 120 registered at 54,717, a new event bit at 54,747 and the badge mask changed at 54,766. The final two event changes correspond to the Koga flag and Soul Badge script. Each of the four opponents increased the knockout counter. The ancestry records the 160 features and action at each decision, with the full machine state available for occupied slots only.

### Safari Zone and move compatibility

The old distance field was static for an entire invocation. A new corner could score well indefinitely, even after many repeated visits. The optional `--refresh 4` rebuilds that field from updated visit counts every four generations. It applies to the training objective at branch boundaries. After the first two Fuchsia attempts stalled, the next run reached the gate in 21 generations. Two outdoor areas had to remain viable at once for the scout to reach another entrance into the western area. The game managed its own entry fee, walking budget, balls and return to the gate.

The cartridge's `BaseStats` table at 0E:43DE has 28 bytes per species, in Pokédex order. In byte 26, HM03 and HM04 are bits four and five. Ivysaur's byte is 0x06. Kangaskhan's is 0x32. The first trip included a live encounter with this species. During a second admission the new `--catch-species 2` training objective prioritized wild encounters with it. Full credit requires a matching species in both the occupied party list and the Pokémon data. The catch does not add a knockout or battle victory.

The new `--new-hm` option scores item access and teaching progress for HMs the current party has yet to learn. It scans all four moves in every occupied slot and checks the bag count and quantities. The same menu score now serves the Flute and HM searches. Teaching changes the stage only when the actual move appears in the party records.

### Long training runs

At generation 5712 the 128 continuous lanes had each reached 91,936 decisions. The previous 100,000-decision default would soon have stopped the entire population even though none had reached the Hall of Fame. After this checkpoint the environment defaults to continuing play. The step fraction still uses the historical scale and saturates at one. An explicit positive `max_steps` is still honored. A detector test checks the old boundary, the new termination rule and an explicitly limited episode. The four-badge video was made before this change, entirely below the old boundary.

### Five-badge frontier audit

The `rocket` archive contains 5,796 generations and 47,759,360 sampled policy decisions including bootstrap. The structural audit checked 371,456 nodes, all 2,048 occupied snapshots and their WRAM. The SHA-256 of the actions and parent edges was `a73111a9d9b12fc993785913033d0254c3610de19ebd9581cd4ee13cf0291b60`. Retained paths visited 117 map IDs. Of those, 107 appeared at retained endpoints. Histograms before selection recorded 139 endpoint maps. These population counts combine different histories.

One retained history, node 371456 from bootstrap lane 84, spans 3,678 nodes, 59,376 decisions, 83 maps and 261 map changes. It has five badges (0x1F), 149 distinct changed event bits, stage 20, 120 wins and 269 KOs. There were 110 trainer victories and 97 distinct trainer reward credits. The Hall of Fame count was zero. Its Rainbow Badge arrived at decision 40,237, one decision earlier than in the Celadon recording.

| Decision on this branch | Milestone |
| ---: | --- |
| 43,707 / 47,970 / 49,919 | Silph Scope, Poké Flute and Route 12 Snorlax event |
| 54,717 / 54,766 | Koga defeated and Soul Badge acquired |
| 56,703 / 56,784 / 57,096 | Gold Teeth, HM03 and HM04 |
| 57,680 | The party count rose to two in Safari East |
| 58,011 / 58,038 | Strength and Surf learned by Kangaskhan |

At Fuchsia Center, the level-49 Ivysaur had 112,725 XP, 136/136 HP and all four moves replenished. The level-25 Kangaskhan had 89/89 HP, Comet Punch, Rage, Strength and Surf. Learning a field move is distinct from proving that the policy can navigate with it. The unbranched training lanes each ran for 93,280 decisions. Their endpoint maxima were level 11, 30 wins, zero unique trainer credits and zero badges.

## From Fuchsia to the Pokémon League

The search resumed at generation 5,796 on commit `87da92c`, which includes the PTX-derived CUDA emulator from `67a1e15`. The original `rocket` directory is still the five-badge snapshot. The `plateau` copy continued the archive with the same 160 observations, bank of 2,048 machines, 64 new nodes per generation, bootstrap data and parent IDs. A training pause saves the bank atomically at a generation boundary. Resuming an earlier bank with `--revisit` keeps the current actor and numbering. Training branches and revisits are confined to the search.

The scout explored Route 19, then branched again from Fuchsia to take the eastern routes through Lavender and Celadon. It bought Fresh Water on the department store roof and gave a drink to a Saffron guard. At Silph it obtained the Card Key, defeated the rival and Giovanni in separate battles, and evolved Ivysaur into Venusaur. The rival battle included a fainted starter and a win by Kangaskhan. Sabrina's four knockouts preceded the sixth badge.

The route to Cinnabar went through Diglett's Cave, Route 2, Viridian and Pallet. Kangaskhan used Surf on Route 21. The scout explored the Mansion, fell from 3F to a different part of 1F and operated the basement switches to get the Secret Key and leave. It healed between Cinnabar Gym fights and defeated Blaine. These are snapshots of single retained histories from the search.

| Archive | Generations | Node | Decisions | Badges | Victories | KOs | Hall of Fame teams |
| --- | ---: | ---: | ---: | --- | ---: | ---: | ---: |
| `marsh` | 6,821 | 437056 | 70,928 | 0x3F | 139 | 321 | 0 |
| `volcano` | 7,439 | 476608 | 77,440 | 0x7F | 146 | 338 | 0 |
| `earth` | 7,681 | 492096 | 80,736 | 0xFF | 154 | 355 | 0 |
| `indigo` | 8,196 | 525056 | 85,808 | 0xFF | 155 | 361 | 0 |
| `plateau` | 8,847 | 566663 | 91,232 | 0xFF | 160 | 387 | 1 |

After Blaine the scout returned by Surf to Pallet, defeated Giovanni in Viridian Gym, and beat the Route 22 rival. On the selected Hall of Fame path it returned to Viridian Center, passed the Route 23 gates and reached Indigo Plateau via Victory Road. The `earth` snapshot received its badge 28 decisions after the battle. The longer history received it 25 decisions after the battle. Different branches can finish the same interaction at different times.

Victory Road required moving boulders with Strength. The search read the resident map blocks and sprites from each machine. It decoded the matching ROM collision tiles and computed distances to the visible floor switches and holes. A reverse search through the terrain checks room for a push, including the tile where the player would have to stand. It ignores intervening sprites, so it can overestimate reachability. The resulting distances rank sampled states. They produce no action or path. Exploration and the actual switch bits supplied additional feedback. Outdoor entrance distances also account for one-way ledges.

At Indigo Plateau, the bag was full. The selected history made space for 12 Full Restores and used two. One branch ran out of Grass attacks against Agatha's final Gengar. Adding a bonus for remaining PP on particular moves let Cut take some of the load against the other Pokémon. The winner taught Mega Drain from TM21 before Lance and Toxic from TM06 before the Champion. An earlier attempt with no Mega Drain lost Venusaur against Aerodactyl. In the final battle Venusaur faced the level-65 Charizard with only Toxic left.

### Hall of Fame archive audit

The plateau search added 3,051 generations. The full archive contains 72,753,152 sampled decisions including bootstrap. The audit checked all 566,720 nodes and all 2,048 occupied slots. The SHA-256 of the actions and parent edges is `4e7c0183f4f3519684964bd1a03bf89b32cd5b514f8a9476e7f5e9f3b3ad1626`. Across all histories, 171 map IDs occurred on retained paths, 160 at retained endpoints and 191 in candidate endpoint histograms. The 128 unbranched training lanes each ran for 142,096 decisions with endpoint maxima of level 14, 79 wins, zero unique trainer credits and zero badges.

The final generation, 8846, saved seven Hall of Fame endpoints, nodes 566657–566663. The archive audit breaks ties by newest ID and therefore reports 566663. We chose 566657 for the student to end exactly at the first team registration, without any decisions after the terminal flag. The independent audit of the original `rocket` directory still matched the five-badge report exactly.

### Training and detection changes

The scout still samples its neural logits. The new priorities score the resulting experiences, including drink and guard status, lift destinations and other exits from the live warp table, encounters with item balls and leaders, actual badge and inventory changes, and switch states. Reversible switches use the current value of an event bit. Unique event credit remains cumulative. Searching a region, inspecting the current room's objects and reusing a graph of observed crossings supplies no controller input. The student receives none of the branch scores or navigation aids.

On one route out of Fuchsia, trainer introductions could still show an untouched opponent from the Safari Zone. The detector now accepts a new full-health maximum or a trainer's changed slot while the old opponent is untouched. After damage, healing cannot reset the low-water mark. The search resumed from a bank preceding that battle. The live comparison checks all features from reset, including the part of the lineage created with the earlier detector.

Distillation computes the 512 rotating history columns with a CUDA kernel. Each thread follows a diagonal through time with the same separate FP32 roundings as the student. On the 59,376-decision input, the recurrence alone took about 0.025 seconds versus 1.23 seconds for the PyTorch loop, with identical outputs. This measures only the fixed recurrence. The scout, encoder, readout optimization and live neural inference still use PyTorch. Distillation reduces the learning rate at low cross entropy and still requires a minimum greedy logit margin above one. The archive, distiller and evaluator release the shared GPU lock between segments and during long CPU-only passes.

## Running the experiment

Run from the repository root with the CUDA-enabled uv environment, local game files and `target/oaks_parcel_solved.pt` from the parcel experiment. The bootstrap policy SHA-256 was `1c916e9ff66e880e643f7a42e997eb95a275aca1da4e34062d46b56b04863094`. The trainer works in `target/kanto/` and automatically resumes `scout/frontier.pt`. Use a fresh output directory for a new experiment. Keep the previous seed, frontier, and `lineage-*.pt` files together when archiving a run.

```sh
export PATH="$HOME/.blood/bin:$HOME/.local/bin:/usr/local/cuda/bin:$PATH"
blood/build_rl.sh
run_kanto_training() {
    flock --no-fork /tmp/t3-gb10-gpu.lock uv run --no-sync python -u tools/rl_train_blood_kanto.py "$@"
}
run_kanto_training --bootstrap
run_kanto_training --focus explore --generations 84
run_kanto_training --focus combat --generations 48
run_kanto_training --focus forest --generations 36
cp target/kanto/scout/frontier.pt target/kanto/trainers-start.pt
run_kanto_training --focus trainers --generations 72
run_kanto_training --focus challenge --generations 24 --dyna --revisit target/kanto/trainers-start.pt
run_kanto_training --focus recover --generations 36 --dyna
run_kanto_training --focus care --generations 12
run_kanto_training --focus gym --generations 48 --dyna
run_kanto_training --focus duel --generations 36
run_kanto_training --focus care --generations 60
run_kanto_training --focus care --generations 36 --return-map 58
run_kanto_training --focus care --generations 12 --return-map 58 --restore-hp
run_kanto_training --focus leader --generations 60 --return-map 54
run_kanto_training --focus tactics --generations 36
run_kanto_training --focus rest --generations 36 --return-map 58
run_kanto_training --focus rest --generations 24 --return-map 58 --stable
run_kanto_training --focus rest --generations 24 --return-map 58 --stable
run_kanto_training --focus expedition --generations 48 --dyna
run_kanto_training --focus refuel --generations 24 --return-map 58 --stable --dyna
run_kanto_training --focus passage --generations 24 --dyna
run_kanto_training --focus expedition --generations 72 --dyna
run_kanto_training --focus expedition --generations 36 --dyna --spread
run_kanto_training --focus caves --generations 36 --dyna
cp target/kanto/scout/frontier.pt target/kanto/depths-start.pt
run_kanto_training --focus depths --generations 36 --dyna --spread
run_kanto_training --focus maze --generations 36 --dyna --revisit target/kanto/depths-start.pt
run_kanto_training --focus maze --generations 24 --dyna --revisit target/kanto/depths-start.pt
run_kanto_training --focus fossil --generations 60 --dyna
run_kanto_training --focus sustain --generations 60
run_kanto_training --focus attrition --generations 60
run_kanto_training --focus pressure --generations 36
cp target/kanto/scout/frontier.pt target/kanto/exit-start.pt
run_kanto_training --focus exit --generations 24 --dyna
run_kanto_training --focus daylight --generations 12 --dyna --spread --revisit target/kanto/exit-start.pt
run_kanto_training --focus daylight --generations 36 --revisit target/kanto/exit-start.pt
run_kanto_training --focus care --generations 12 --restore-hp --return-map 58 --transfer-map 64
run_kanto_training --focus cascade --generations 12 --dyna
run_kanto_training --focus cascade --generations 36
run_kanto_training --focus tactics --generations 36
```

The commands describe the curriculum as implemented at the end of the experiment. During development the second `rest` attempt used an earlier filter for transient coordinates. The final implementation uses the most frequent approach per observed source map and includes the correction to the Cerulean PP filter. Training order, atomics, sampled trajectories and any change to the objectives can affect which node wins. Read `train.jsonl` for the new run's outcomes and select a node from that run. A checkpoint is written every 12 generations and on normal completion. `touch target/kanto/scout/pause` requests a stop at the next periodic save.

The `--no-fork` option keeps the lock descriptor available to the process. The trainer synchronizes and yields it every ten generations. Bootstrap yields every 128 decisions, evaluation every 320, and distillation every 500 epochs. A waiting sibling can take the device between segments. Lock handoffs do not reset the live machines.

### Continuing the experiment

The commands below continue the initial run. Start with a copy of the 1,404-generation `scout` directory named `league` next to it. The `lineage-*.pt` files already there are immutable. Further training will update the new copy of the frontier checkpoint and append to its log. Use the locked `run_kanto_training` function shown above.

```sh
continue_kanto_training() {
    local count="$1" focus="$2"
    shift 2
    run_kanto_training --name league --generations "$count" --focus "$focus" "$@"
}
continue_kanto_training 12 care --restore-hp --return-map 64
continue_kanto_training 24 care --restore-hp --return-map 58 --transfer-map 64
continue_kanto_training 18 care --interaction --restore-hp --return-map 64
continue_kanto_training 66 venture --region 3=19 35=44 36=71 88=110
continue_kanto_training 36 venture --group --variety --region 3=19 35=44 36=71 88=110
continue_kanto_training 30 care --interaction --stable --restore-hp --return-map 64 --region 3=35 64=62
continue_kanto_training 66 reserve --max-age 24 --return-map 35 --region 3=19 35=44 36=71 88=110
continue_kanto_training 24 survey --interaction --stable --restore-hp --return-map 64 --region 3=28 64=54
continue_kanto_training 36 reserve --max-age 16 --return-map 35 --region 3=19 35=44 36=71 88=110
continue_kanto_training 120 reserve --graph --return-map 35 --resupply 64 --region 3=19 35=44 36=71 88=110
continue_kanto_training 60 reserve --graph --return-map 35 --resupply 64 --pp-threshold 0.4 --region 3=12 35=28 36=105 88=160
continue_kanto_training 144 reserve --graph --stable --spread --return-map 36 --resupply 64 --pp-threshold 0.4 --region 3=12 35=28 36=105 88=160
cp target/kanto/league/frontier.pt target/kanto/cottage3-start.pt
continue_kanto_training 48 venture --variety --region 36=40 88=130
continue_kanto_training 48 pressure --region 36=40 88=130
continue_kanto_training 36 survey --revisit target/kanto/cottage3-start.pt --region 36=30 88=180 --spread
continue_kanto_training 72 reserve --graph --stable --spread --variety --return-map 36 --resupply 64 --pp-threshold 0.75 --region 3=12 35=28 36=105 88=160
continue_kanto_training 60 survey --region 36=65 88=180
continue_kanto_training 84 reserve --region 3=22 62=47 16=87 71=115 119=140 74=165 17=190 5=220 89=242 --resupply 64 --pp-threshold 0.25 --max-age 24
continue_kanto_training 24 reserve --region 3=22 62=47 16=87 71=115 119=140 74=165 17=190 5=220 89=242 --resupply 64 --pp-threshold 0.25 --max-age 24 --settled --reverse-walks
continue_kanto_training 36 reserve --region 62=11 16=80 71=115 119=150 74=190 17=220 5=270 89=300 --group --settled
continue_kanto_training 36 reserve --region 3=9 62=11 16=80 71=115 119=150 74=190 17=220 5=270 89=300 --spread --settled
cp target/kanto/league/frontier.pt target/kanto/route6-start.pt
continue_kanto_training 48 reserve --region 3=9 62=11 16=80 71=115 119=150 74=190 17=220 5=270 89=300 --spread --settled
continue_kanto_training 30 survey --region 17=40 5=120 89=170 --revisit target/kanto/route6-start.pt --settled
cp target/kanto/league/frontier.pt target/kanto/route6b-start.pt
continue_kanto_training 36 survey --region 17=45 5=150 89=190 --spread --settled
continue_kanto_training 54 reserve --region 17=45 5=150 89=190 --axial --settled --variety --revisit target/kanto/route6b-start.pt
continue_kanto_training 48 pressure --region 17=45 5=150 89=190 --settled
continue_kanto_training 12 survey --region 17=45 5=150 89=190 --axial --settled
continue_kanto_training 12 care --region 5=30 89=75 --return-map 64 --restore-hp --transfer-map 89 --interaction --settled
continue_kanto_training 24 survey --region 5=20 94=60 95=105 96=150 101=210 --settled --max-age 8
continue_kanto_training 36 venture --region 95=25 96=100 101=210 --settled --variety --axial
continue_kanto_training 36 pressure --region 96=100 101=220 --vitality 20 --settled
continue_kanto_training 36 pressure --region 96=100 101=220 --vitality 35 --settled
continue_kanto_training 12 survey --region 101=100 --settled
continue_kanto_training 60 survey --region 101=50 --menus --settled
continue_kanto_training 12 survey --region 101=50 --menus --hm --settled
continue_kanto_training 36 survey --region 96=25 95=52 94=81 5=110 89=155 --graph --stable --reverse-walks --return-map 89 --settled
continue_kanto_training 24 survey --region 5=50 92=205 --vitality 45 --settled --max-age 10
continue_kanto_training 48 survey --region 5=50 92=205 --settled --cut --menus
continue_kanto_training 36 survey --region 5=50 92=205 --settled --cut --menus
continue_kanto_training 12 maze --region 5=50 92=205 --settled --cut
continue_kanto_training 12 survey --region 92=110 --locks --settled
continue_kanto_training 12 venture --region 92=110 --locks --settled --vitality 14 --max-age 8
continue_kanto_training 60 venture --region 92=110 --locks --settled --max-age 12
continue_kanto_training 48 venture --region 92=110 --locks --settled --finish --max-age 12
```

The continuation also evolved during training. It first applied the Cut bonus to both tile IDs in the outdoor tileset. The implementation now checks the tileset. The first 84-generation exploration after the emulator upgrade is split above to save the intermediate Route 6 bank. Earlier versions also lacked the newer return heuristics. The commands give the objectives and segment lengths. They do not guarantee a particular winning node.

For the fourth badge, copy the `league` directory at generation 3228 to `tunnel`. The lock and bootstrap remain the same.

```sh
advance_kanto_frontier() {
    local count="$1" focus="$2"
    shift 2
    run_kanto_training --name tunnel --generations "$count" --focus "$focus" "$@"
}
advance_kanto_frontier 24 survey --region 92=0 5=25 17=60 74=100 119=140 71=180 16=220 3=265 20=300 --settled --graph --stable --reverse-walks --return-map 3
advance_kanto_frontier 48 survey --region 5=25 17=120 74=160 119=210 71=250 16=290 3=340 20=445 21=550 --settled --cut
advance_kanto_frontier 48 venture --region 20=80 21=175 81=205 82=245 --axial --settled --finish
advance_kanto_frontier 36 maze --region 20=80 21=175 81=220 82=240 --settled --finish
advance_kanto_frontier 60 venture --region 20=80 21=175 81=220 82=240 --settled --finish --max-age 15
advance_kanto_frontier 12 care --region 20=80 21=140 81=210 --return-map 89 --transfer-map 81 --restore-hp --interaction --settled
advance_kanto_frontier 72 venture --region 21=35 82=110 232=170 4=265 --settled --finish --max-age 6
advance_kanto_frontier 36 reserve --region 21=220 82=180 232=40 4=320 --settled --finish --max-age 9
cp target/kanto/tunnel/frontier.pt target/kanto/rock3-start.pt
advance_kanto_frontier 12 survey --region 21=215 82=50 232=150 4=310 --settled --finish --max-age 7
advance_kanto_frontier 36 maze --region 21=220 82=85 232=85 4=320 --settled --max-age 6 --revisit target/kanto/rock3-start.pt
advance_kanto_frontier 48 venture --region 21=240 82=85 232=95 4=345 --settled --max-age 14 --finish
advance_kanto_frontier 60 reserve --region 232=70 82=120 21=240 4=350 141=450 --settled --unexplored 5 --finish --max-age 12
advance_kanto_frontier 24 survey --region 21=75 4=180 141=275 --settled --finish --max-age 14 --axial
advance_kanto_frontier 36 venture --region 21=75 4=180 141=275 --settled --finish --max-age 9 --axial
advance_kanto_frontier 24 survey --region 21=75 4=180 141=275 --settled --finish --axial --unexplored 2.5
advance_kanto_frontier 12 care --region 4=55 141=155 --interaction --restore-hp --return-map 89 --transfer-map 141 --settled
advance_kanto_frontier 24 reserve --region 141=20 4=70 19=160 80=265 121=365 77=465 18=565 6=680 133=785 --settled --max-age 5 --finish --spread
advance_kanto_frontier 36 venture --region 4=30 19=100 80=230 121=350 77=460 18=570 6=680 133=785 --settled --max-age 8 --finish --axial --unexplored 3
advance_kanto_frontier 24 venture --region 4=30 19=100 80=310 121=435 77=550 18=680 6=840 133=960 --settled --finish --axial --max-age 30
advance_kanto_frontier 48 survey --region 6=95 134=320 --settled --cut --unexplored 1.5 --max-age 16
cp target/kanto/tunnel/frontier.pt target/kanto/celadon2-start.pt
advance_kanto_frontier 36 maze --region 6=95 134=320 --settled --cut --unexplored 5
advance_kanto_frontier 36 survey --region 6=95 134=320 --settled --trees --unexplored 4 --revisit target/kanto/celadon2-start.pt
advance_kanto_frontier 84 venture --region 134=160 --finish --settled --max-age 18
advance_kanto_frontier 36 survey --region 134=160 --finish --trees --settled --unexplored 3
advance_kanto_frontier 72 venture --region 134=160 --finish --settled --max-age 12 --unexplored 1.5
advance_kanto_frontier 60 venture --region 134=175 --finish --settled --max-age 7
CUDA_VISIBLE_DEVICES="" uv run --no-sync python tools/audit_blood_kanto.py --path target/kanto/tunnel --output target/kanto_tunnel.json
```

For the additional exploration after Erika, copy the `tunnel` directory at generation 4272 to `rocket`. Keep the seed file in the parent directory. The commands record the generation counts actually completed, including interrupted segments. Interaction scores evolved during training. See the experiment log for which adjustments occurred between runs.

```sh
continue_kanto_search() {
    local count="$1" focus="$2"
    shift 2
    run_kanto_training --name rocket --generations "$count" --focus "$focus" "$@"
}
continue_kanto_search 24 survey --region 134=25 6=165 133=295 --settled --trees --graph --stable --return-map 133 --reverse-walks
continue_kanto_search 24 survey --region 134=25 6=165 133=295 --settled --graph --stable --return-map 133 --reverse-walks
continue_kanto_search 12 care --region 6=55 133=155 --interaction --restore-hp --return-map 89 --transfer-map 133 --settled
continue_kanto_search 72 venture --region 133=25 6=110 135=230 199=360 200=485 201=610 202=750 --settled --finish --max-age 7
continue_kanto_search 48 venture --region 200=40 201=120 202=230 203=340 --settled --finish --hideout --max-age 10
continue_kanto_search 36 survey --region 202=25 201=100 200=210 199=90 203=345 --settled --hideout --graph --stable --return-map 200 --reverse-walks --max-age 8
continue_kanto_search 24 venture --region 203=105 202=295 --settled --finish --hideout --max-age 8
continue_kanto_search 60 venture --region 203=105 202=295 --settled --finish --lift --max-age 8
continue_kanto_search 36 venture --region 202=25 203=120 199=230 135=345 6=470 133=610 --lift --settled --finish --max-age 8
continue_kanto_search 12 care --region 6=55 133=155 --interaction --restore-hp --return-map 89 --transfer-map 133 --settled
continue_kanto_search 24 survey --region 133=15 6=110 18=210 77=320 121=430 80=540 19=650 4=760 142=870 143=980 144=1090 --graph --stable --reverse-walks --return-map 4 --settled --max-age 9
continue_kanto_search 72 reserve --region 143=50 144=185 145=320 146=455 147=590 148=725 149=860 --settled --finish --max-age 9
# During this run, copy the generation 4776 checkpoint before the next save.
# cp target/kanto/rocket/frontier.pt target/kanto/tower-with-ghost.pt
continue_kanto_search 84 reserve --region 145=50 146=180 147=365 148=520 149=690 --tower --trainer-credit --settled --max-age 8
continue_kanto_search 84 reserve --region 146=30 147=145 148=290 149=450 --tower --trainer-credit --settled --max-age 20 --revisit target/kanto/tower-with-ghost.pt --revisit-before 4764
continue_kanto_search 12 care --region 149=15 4=60 141=155 --interaction --restore-hp --return-map 89 --transfer-map 141 --settled --max-age 8
continue_kanto_search 12 reserve --region 141=10 4=90 23=220 87=255 24=415 --settled --trainer-credit --flute --max-age 8
continue_kanto_search 60 reserve --region 87=55 23=190 24=365 25=540 --settled --trainer-credit --flute --axial --max-age 8
continue_kanto_search 24 reserve --region 23=190 24=365 25=540 --settled --trainer-credit --flute --unexplored 4 --max-age 10
continue_kanto_search 36 reserve --region 23=190 24=365 25=540 --settled --finish --flute --menus --max-age 8
continue_kanto_search 24 venture --region 23=190 24=395 25=600 26=810 184=950 7=1100 --settled --finish --flute --axial --max-age 12
continue_kanto_search 72 venture --region 23=190 24=395 25=600 26=810 184=950 7=1100 --settled --finish --flute --axial --max-age 12
continue_kanto_search 36 survey --region 24=50 25=190 26=330 184=465 7=610 154=740 --settled --unexplored 4 --max-age 6
continue_kanto_search 36 reserve --region 25=85 26=250 184=410 7=575 154=730 --settled --trainer-credit --max-age 8 --unexplored 2
continue_kanto_search 36 survey --region 25=80 26=245 184=405 7=570 154=720 --settled --unexplored 4 --max-age 12
continue_kanto_search 12 care --region 7=60 154=180 --interaction --restore-hp --return-map 89 --transfer-map 154 --settled --max-age 7
continue_kanto_search 96 reserve --region 154=20 7=125 157=285 --settled --trainer-credit --max-age 8 --vitality 30
continue_kanto_search 72 venture --region 157=180 --settled --trainer-credit --max-age 8 --vitality 30
continue_kanto_search 36 survey --region 157=25 7=140 156=270 220=390 217=510 218=640 219=790 222=920 --unexplored 3 --settled --max-age 8
continue_kanto_search 36 survey --region 7=120 156=270 220=390 217=510 218=640 219=790 222=920 --unexplored 3 --settled --max-age 10
continue_kanto_search 84 survey --region 7=120 156=270 220=390 217=510 218=640 219=790 222=920 --unexplored 4 --refresh 4 --settled --max-age 12
continue_kanto_search 24 survey --region 218=120 219=121 222=240 --unexplored 5 --refresh 4 --settled --max-age 32
continue_kanto_search 48 survey --region 222=20 219=35 156=150 7=260 155=385 --settled --max-age 8 --graph --stable --return-map 155 --reverse-walks
continue_kanto_search 48 survey --region 155=20 7=110 156=240 220=365 217=490 --settled --max-age 9 --graph --stable --return-map 156 --reverse-walks --catch-species 2
continue_kanto_search 24 survey --new-hm --menus --settled --max-age 8
continue_kanto_search 48 survey --region 217=20 220=140 156=255 7=380 154=505 --settled --max-age 8 --graph --stable --return-map 154 --reverse-walks
continue_kanto_search 12 survey --region 7=150 154=325 --settled --max-age 6 --graph --stable --return-map 154 --unexplored 2 --refresh 4
continue_kanto_search 24 care --region 7=60 154=180 --interaction --restore-hp --return-map 89 --transfer-map 154 --settled --max-age 7
CUDA_VISIBLE_DEVICES="" uv run --no-sync python tools/audit_blood_kanto.py --path target/kanto/rocket --output target/kanto_frontier.json
```

### Repeating the Fuchsia continuation

Start with the original 5,796-generation `rocket` directory, its matching `target/kanto/seed.pt` and the locked `run_kanto_training` function above. The following log gives the actual generation counts, including runs stopped by a pause. The last `--max-age` on a line overrides the default of nine. The option values are training objectives. They never run during evaluation. Several scores and the trainer-introduction detector evolved during this experiment. A fresh search with the final implementation can take different branches. Use the preserved archive and the [playback procedure](#audit-and-playback) to check the reported result.

<details>
<summary>All 133 training invocations from Fuchsia to the Hall of Fame</summary>

```bash
# Use fresh output directories. This subshell exits on an existing archive.
(
set -eu
export GBXCULE_SKIP_WARP_WARMUP=1 OMP_NUM_THREADS=1
test ! -e target/kanto/plateau
mkdir target/kanto/push
cp -a --reflink=auto target/kanto/rocket target/kanto/plateau
advance_plateau() {
    local phase="$1" count="$2" focus="$3"
    shift 3
    cp --reflink=auto target/kanto/plateau/frontier.pt "target/kanto/push/$phase.pt"
    run_kanto_training --name plateau --generations "$count" --focus "$focus" \
        --settled --max-age 9 "$@"
}
advance_plateau coast 30 survey --region 154=10 7=125 30=260 31=410 --unexplored 3 --refresh 4
advance_plateau east 72 survey --revisit target/kanto/rocket/frontier.pt --region 154=30 7=120 184=230 26=350 25=465 24=580 23=700 87=815 4=935 19=1050 80=1170 121=1290 77=1410 18=1530 6=1660 122=1790 127=1900 126=2100 --graph --stable --reverse-walks --return-map 4
advance_plateau mart 42 survey --region 23=80 87=30 4=200 19=325 80=450 121=575 77=700 18=825 6=950 122=1075 123=1180 124=1290 125=1400 127=1430 136=1530 126=1650 --graph --stable --reverse-walks --return-map 6 --saffron --doors
advance_plateau route8 12 reserve --region 19=50 80=235 121=405 77=575 18=755 6=925 122=1100 123=1275 124=1450 125=1625 127=1690 136=1810 126=2000 --saffron --doors --trainer-credit --vitality 25
advance_plateau meowth 36 venture --region 19=50 80=235 121=405 77=575 18=755 6=925 122=1100 123=1275 124=1450 125=1625 127=1690 136=1810 126=2000 --saffron --doors --trainer-credit
advance_plateau lass 84 venture --region 19=50 80=235 121=405 77=575 18=755 6=925 122=1100 123=1275 124=1450 125=1625 127=1690 136=1810 126=2000 --saffron --doors --trainer-credit --revisit target/kanto/push/meowth.pt
advance_plateau roof 24 survey --region 19=50 80=235 121=405 77=575 18=755 6=925 122=1100 123=1275 124=1450 125=1625 127=1690 136=1810 126=2000 --saffron --doors --graph --stable --reverse-walks --return-map 122 --unexplored 1 --refresh 6
advance_plateau water 36 survey --region 122=45 123=150 124=260 125=380 127=425 136=510 126=620 --saffron --doors --unexplored 2 --refresh 5
advance_plateau guard 26 survey --region 126=10 136=120 125=155 124=190 123=225 127=275 122=385 6=500 18=620 76=730 10=875 181=1020 --doors --saffron --graph --stable --reverse-walks --return-map 18
advance_plateau permit 10 survey --region 18=40 76=160 10=290 182=415 --saffron --doors --unexplored 1 --refresh 4
advance_plateau saffcare 10 care --region 10=60 182=200 --interaction --restore-hp --return-map 89 --transfer-map 182 --max-age 7
advance_plateau silph 12 venture --region 10=120 181=275 207=425 208=575 209=730 236=755 210=985 --trainer-credit --doors --evolve
advance_plateau company 39 venture --region 10=120 181=275 207=425 208=575 209=730 236=755 210=985 --trainer-credit --doors --evolve --unexplored 4 --refresh 3
advance_plateau stairs 31 venture --region 181=40 236=85 207=220 208=365 209=490 210=665 --trainer-credit --doors --evolve --unexplored 2 --refresh 5
advance_plateau card_key 24 venture --region 208=80 210=155 --pickup 48 --evolve --trainer-credit --unexplored 3 --refresh 4
advance_plateau pads 38 venture --region 210=110 208=125 233=140 --doors --trainer-credit --evolve --unexplored 5 --refresh 3
advance_plateau ball 10 venture --region 233=55 210=250 --pickup 48 --doors --trainer-credit --evolve --unexplored 2 --refresh 5
advance_plateau door3 25 venture --region 210=100 236=135 209=220 207=215 208=410 212=450 235=480 --silph --doors --evolve --trainer-credit --unexplored 2 --refresh 5
advance_plateau back 42 venture --region 210=35 233=180 208=360 212=550 235=655 --silph --evolve --trainer-credit --graph --stable --reverse-walks --return-map 233
advance_plateau reload 12 survey --region 212=20 211=85 210=125 209=165 208=215 207=260 236=305 181=460 10=620 182=780 --doors --graph --stable --reverse-walks --return-map 182 --unexplored 1 --refresh 5
advance_plateau center2 10 care --region 10=60 182=200 --interaction --restore-hp --return-map 89 --transfer-map 182 --max-age 7
advance_plateau third 37 venture --region 182=10 10=165 181=325 207=485 236=525 208=740 --doors --silph --evolve --trainer-credit --graph --stable --reverse-walks --return-map 181 --unexplored 1.5 --refresh 4
advance_plateau lift3 17 venture --region 181=40 207=120 236=190 208=400 --silph --evolve --trainer-credit --graph --stable --reverse-walks --return-map 236 --unexplored 2 --refresh 3
advance_plateau choose3 41 venture --region 181=40 207=120 236=190 208=400 212=605 235=635 --silph --doors --evolve --trainer-credit --unexplored 2 --refresh 4
advance_plateau unlock 60 venture --region 208=120 212=320 235=390 --silph --trainer-credit --unexplored 2 --evolve --refresh 4
advance_plateau afterrival 12 survey --region 235=10 212=95 208=220 207=345 236=495 181=650 10=820 182=995 --silph --doors --graph --stable --reverse-walks --return-map 182 --unexplored 2 --refresh 3
advance_plateau center3 10 care --region 10=60 182=200 --interaction --restore-hp --return-map 89 --transfer-map 182 --max-age 7
advance_plateau office 15 venture --region 182=10 10=140 181=275 236=425 207=525 208=700 212=880 235=1040 --silph --evolve --trainer-credit --graph --stable --reverse-walks --return-map 235 --unexplored 2 --refresh 3
advance_plateau chief 39 venture --region 212=50 235=210 --silph --trainer-credit --evolve --vitality 14 --unexplored 1 --refresh 5
advance_plateau postchief 19 survey --region 235=10 212=95 208=220 207=345 236=495 181=650 10=820 182=995 --silph --doors --graph --stable --reverse-walks --return-map 182 --evolve --unexplored 2 --refresh 3
advance_plateau center4 10 care --region 10=60 182=200 --interaction --restore-hp --return-map 89 --transfer-map 182 --max-age 7
advance_plateau marsh 60 venture --region 182=20 10=160 178=340 --trainer-credit --doors --vitality 16 --unexplored 4 --refresh 5
advance_plateau sabrina 32 venture --region 178=175 --gym-leader --trainer-credit --vitality 20 --max-age 19
advance_plateau psychic 44 venture --region 178=250 --gym-leader --trainer-credit --unexplored 3 --refresh 3 --vitality 14
advance_plateau badge6 4 venture --region 178=90 --finish --max-age 6
advance_plateau home6 10 survey --region 178=10 10=140 182=300 --graph --stable --reverse-walks --return-map 182 --doors --unexplored 3 --refresh 3 --max-age 14
advance_plateau center6 10 care --region 10=60 182=200 --interaction --restore-hp --return-map 89 --transfer-map 182 --max-age 7
advance_plateau diglett 80 survey --region 182=15 10=145 73=280 17=430 5=580 22=710 85=845 197=990 46=1130 13=1260 49=1310 1=1480 12=1610 0=1750 --doors --unexplored 4 --refresh 3
advance_plateau trees2 21 survey --region 13=70 49=170 1=370 12=500 0=700 --trees --menus --doors --refresh 4 --unexplored 3
advance_plateau cut2 22 survey --region 13=70 49=260 1=460 12=610 0=800 --cut --doors --menus --unexplored 2 --refresh 4 --max-age 14
advance_plateau cut3 8 survey --region 49=30 13=92 1=270 12=450 0=630 --trees --unexplored 5 --refresh 4 --max-age 6
advance_plateau cross2 11 survey --region 49=60 13=98 1=280 12=480 0=640 --unexplored 6 --refresh 3 --max-age 1 --revisit target/kanto/push/cut3.pt
advance_plateau cut4 18 survey --region 13=98 1=280 12=480 0=640 --cut --menus --max-age 7 --unexplored 2 --refresh 4
advance_plateau pallet 9 survey --region 1=70 12=210 0=360 32=560 8=790 171=940 --graph --stable --reverse-walks --return-map 0 --unexplored 2 --refresh 4 --field-move surf --menus
advance_plateau pallet2 5 survey --region 1=70 12=210 0=360 32=560 8=790 171=940 --graph --stable --reverse-walks --return-map 0 --unexplored 2 --refresh 4
advance_plateau ocean 15 survey --region 0=95 32=290 8=500 171=710 --field-move surf --menus --unexplored 2 --refresh 4
advance_plateau island 6 survey --region 0=15 32=295 8=590 171=810 --axial --doors --unexplored 3 --refresh 4 --max-age 6
advance_plateau mansion 20 survey --region 8=25 165=170 214=325 215=490 216=700 --doors --unexplored 4 --refresh 3
advance_plateau secret 31 survey --region 165=40 214=75 215=75 216=215 --unexplored 9 --refresh 4 --max-age 23
advance_plateau switch1 15 survey --region 214=35 215=65 165=78 216=280 --event 632=65 --doors --unexplored 6 --refresh 3 --max-age 21
advance_plateau cellar 33 survey --region 216=250 --event 632=-70 --unexplored 6 --refresh 4
advance_plateau statue1 7 survey --region 216=250 --event 632=-63 --statues --unexplored 1 --refresh 5 --max-age 32
advance_plateau scientist 22 venture --region 216=240 --event 632=-95 --trainer-credit --unexplored 4 --refresh 4 --max-age 7 --vitality 10
advance_plateau statue2 11 survey --region 216=250 --event 632=65 --statues --unexplored 1 --refresh 4 --max-age 4
advance_plateau secret_key 4 survey --region 216=260 --event 632=46 --pickup 43 --unexplored 3 --refresh 4 --max-age 5
advance_plateau exitkey 11 survey --region 216=105 165=265 8=435 171=600 --doors --graph --stable --reverse-walks --return-map 8 --unexplored 2 --refresh 4
advance_plateau statue3 5 survey --region 216=105 165=265 8=435 171=600 --event 632=-52 --statues --max-age 11
advance_plateau climb 26 survey --region 216=105 165=265 8=435 171=600 --event 632=-46 --doors --unexplored 2 --refresh 3 --max-age 5
advance_plateau statue4 9 survey --region 216=235 165=190 8=480 171=640 --event 632=110 --statues --max-age 17 --unexplored 1 --refresh 3
advance_plateau outside 17 survey --region 216=105 165=185 8=435 171=600 --event 632=120 --doors --unexplored 2 --refresh 3 --max-age 5
advance_plateau outside2 8 survey --region 216=105 165=185 8=435 171=600 --event 632=120 --graph --stable --reverse-walks --return-map 165 --unexplored 3 --refresh 3 --max-age 7
advance_plateau heal7entry 8 survey --region 8=250 171=440 --doors
advance_plateau center7 10 care --region 8=60 171=200 --interaction --restore-hp --return-map 89 --transfer-map 171 --max-age 7
advance_plateau volcano 66 venture --region 171=15 8=190 166=390 --doors --gym-leader --trainer-credit --vitality 17 --unexplored 4 --refresh 4
advance_plateau home7 18 survey --region 166=50 8=200 171=360 --graph --stable --reverse-walks --return-map 171 --doors --unexplored 1 --refresh 3 --max-age 9 --event 685=95
advance_plateau home7a 5 survey --region 166=50 8=200 171=360 --graph --stable --reverse-walks --return-map 171 --unexplored 1 --refresh 3 --max-age 9 --event 685=95 --max-age 5
advance_plateau center8 10 care --region 8=60 171=200 --interaction --restore-hp --return-map 89 --transfer-map 171 --max-age 7
advance_plateau blaine 38 venture --region 171=20 8=145 166=305 --gym-leader --trainer-credit --vitality 44 --unexplored 4 --refresh 4 --event 686=60 665=95
advance_plateau blainetry 29 venture --region 166=185 --gym-leader --trainer-credit --vitality 12 --unexplored 1 --refresh 5 --event 686=60 665=95 --spread --max-age 18
advance_plateau homevolcano 7 survey --region 166=80 8=260 171=440 --graph --stable --reverse-walks --return-map 171 --unexplored 2 --refresh 3 --max-age 6
advance_plateau center9 10 care --region 8=60 171=200 --interaction --restore-hp --return-map 89 --transfer-map 171 --max-age 7
advance_plateau north 9 survey --region 171=10 8=130 32=300 0=540 12=680 1=850 45=1040 --field-move surf --menus --unexplored 3 --refresh 4
advance_plateau viridian 25 survey --region 32=180 0=370 12=520 1=680 41=840 --graph --stable --reverse-walks --return-map 41 --unexplored 2 --refresh 4 --max-age 6
advance_plateau center10 10 care --region 1=60 41=200 --interaction --restore-hp --return-map 89 --transfer-map 41 --max-age 7
advance_plateau earth 18 venture --region 41=20 1=175 45=360 --doors --gym-leader --event 81=120 --trainer-credit --vitality 14 --unexplored 4 --refresh 4 --max-age 5
advance_plateau earth2 100 venture --region 41=20 1=175 45=360 --gym-leader --event 81=120 --trainer-credit --vitality 14 --unexplored 4 --refresh 4 --max-age 19
advance_plateau chief2 63 venture --region 45=185 --gym-leader --event 81=100 87=65 89=85 --trainer-credit --vitality 15 --max-age 6 --unexplored 3 --refresh 4
advance_plateau home8 7 survey --region 45=80 1=250 41=410 --graph --stable --reverse-walks --return-map 41 --unexplored 2 --refresh 4
advance_plateau center11 10 care --region 1=60 41=200 --interaction --restore-hp --return-map 89 --transfer-map 41 --max-age 7
advance_plateau rival22 43 venture --region 41=20 1=145 33=320 193=505 34=690 108=905 --event 1318=80 1328=20 1329=20 1330=20 --unexplored 4 --refresh 4 --max-age 5 --trainer-credit --vitality 23
advance_plateau rival22b 87 venture --region 41=20 1=145 33=320 193=505 34=690 108=905 --event 1318=80 1328=20 1329=20 1330=20 --unexplored 1 --refresh 4 --max-age 5 --rival --trainer-credit --vitality 22 --max-age 32
advance_plateau home22 6 survey --region 33=90 1=240 41=420 --graph --stable --reverse-walks --return-map 41 --event 1318=170 --unexplored 2 --refresh 4 --max-age 8
advance_plateau center12 10 care --region 1=60 41=200 --interaction --restore-hp --return-map 89 --transfer-map 41 --max-age 7
advance_plateau gates 20 survey --region 41=20 1=145 33=320 193=505 34=690 108=905 --event 1318=80 1328=25 1329=25 1330=25 1331=25 1332=25 1333=25 1334=25 --unexplored 4 --refresh 4 --max-age 5 --doors
advance_plateau gates2 52 survey --region 41=20 1=145 33=320 193=505 34=690 108=905 --event 1318=80 1328=25 1329=25 1330=25 1331=25 1332=25 1333=25 1334=25 --unexplored 7 --refresh 4 --max-age 5 --revisit target/kanto/push/gates.pt
advance_plateau gates3 15 survey --region 41=20 1=145 33=320 193=505 34=690 108=905 --event 1318=80 1328=25 1329=25 1330=25 1331=25 1332=25 1333=25 1334=25 --unexplored 1 --refresh 4 --max-age 5 --entrances --max-age 22
advance_plateau gates4 11 survey --region 193=25 34=245 108=615 --event 1328=25 1329=25 1330=25 1331=25 1332=25 1333=25 1334=25 --unexplored 3 --refresh 4 --max-age 6 --axial --field-move surf
advance_plateau gates5 9 survey --region 193=25 34=245 108=615 --event 1328=25 1329=25 1330=25 1331=25 1332=25 1333=25 1334=25 --unexplored 3 --refresh 4 --max-age 6 --axial --entrances
advance_plateau strength1 3 survey --region 108=210 --field-move strength --menus --event 2327=40 --max-age 6
advance_plateau rock1 12 survey --region 108=260 194=800 --boulders --event 2327=285 --max-age 12
advance_plateau road2 20 survey --region 108=105 194=390 198=640 --event 2327=75 1336=75 --doors --unexplored 4 --refresh 3 --max-age 6
advance_plateau road2b 19 venture --region 108=105 194=390 198=640 --event 2327=78 1336=75 --trainer-credit --unexplored 5 --refresh 4 --max-age 10 --vitality 15
advance_plateau ladder2 5 survey --region 108=90 194=400 198=660 --event 2327=120 --doors --max-age 21
advance_plateau strength2 2 survey --region 194=240 --field-move strength --menus --max-age 9
advance_plateau rock2 4 survey --region 194=320 198=945 --boulders --event 1336=285 1343=285 --max-age 14
advance_plateau road3 18 survey --region 194=150 198=425 --event 1336=90 --doors --unexplored 4 --refresh 4 --max-age 6
advance_plateau road3b 10 venture --region 194=150 198=465 --event 1336=100 --trainer-credit --unexplored 6 --refresh 4 --max-age 17 --spread --vitality 14
advance_plateau strength3 5 survey --region 198=260 --field-move strength --menus --max-age 5
advance_plateau rock3 20 survey --region 198=390 --boulders --event 1632=280 1638=280 --max-age 9
advance_plateau drop 21 survey --region 198=375 194=120 --drop --event 1632=100 1638=680 --unexplored 5 --refresh 3 --max-age 6
advance_plateau cross3 40 venture --region 198=375 194=120 --event 1632=110 1638=650 --trainer-credit --unexplored 8 --refresh 4 --max-age 23 --vitality 12
advance_plateau descent 2 survey --region 198=80 194=400 --event 1638=130 1343=320 --unexplored 3 --refresh 4 --max-age 3
advance_plateau strength4 5 survey --region 194=315 --event 1638=60 --field-move strength --menus --max-age 3
advance_plateau rock4 8 survey --region 194=460 --boulders --event 1638=130 1343=850 --max-age 8 --unexplored 1 --refresh 3
advance_plateau lastladder 3 survey --region 194=90 198=380 34=750 9=950 174=1160 --event 1343=100 --doors --unexplored 4 --refresh 3 --max-age 5
advance_plateau indigo 18 survey --region 198=180 194=200 34=495 9=700 174=930 --doors --unexplored 5 --refresh 3 --max-age 2
advance_plateau indigo2 12 survey --region 198=180 194=179 34=550 9=765 174=965 --unexplored 7 --refresh 3 --max-age 4 --revisit target/kanto/push/indigo.pt
advance_plateau lobby 8 survey --region 9=210 174=415 --doors
advance_plateau center13 10 care --region 9=60 174=200 --interaction --restore-hp --return-map 89 --transfer-map 174 --max-age 7
advance_plateau mart2 29 survey --region 174=280 --medicine buy --menus --max-age 20
advance_plateau mart3 40 survey --region 174=280 --medicine buy --menus --max-age 21
advance_plateau shop 2 survey --region 174=280 --medicine buy --max-age 31
advance_plateau lorelei 14 reserve --region 174=170 245=520 246=620 --medicine buy --event 2273=140 --vitality 29 --trainer-credit --max-age 6 --doors --unexplored 2 --refresh 4
advance_plateau lorelei2 23 reserve --region 174=170 245=510 246=560 --event 2273=110 --vitality 26 --trainer-credit --max-age 5 --doors --unexplored 2 --refresh 4
advance_plateau ice 23 reserve --region 245=290 --event 2273=130 --trainer-credit --max-age 6
advance_plateau bruno 20 reserve --region 245=100 246=370 --event 2281=120 --trainer-credit --vitality 12 --max-age 7
advance_plateau agatha 103 reserve --region 246=100 247=360 --event 2289=120 --trainer-credit --vitality 26 --max-age 12
advance_plateau ghosts 18 reserve --revisit target/kanto/push/agatha.pt --region 246=100 247=360 --event 2289=120 --trainer-credit --vitality 62 --keep-pp 75=13 22=6 --max-age 10
advance_plateau spare 62 reserve --region 247=360 --event 2289=120 --trainer-credit --vitality 22 --keep-pp 75=11 22=3 --max-age 7
advance_plateau lance 49 reserve --region 247=100 113=380 --event 2297=150 2302=120 --trainer-credit --vitality 25 --max-age 10 --keep-pp 75=17 22=5
advance_plateau drain 52 survey --revisit target/kanto/push/lance.pt --region 247=245 113=221 --event 2289=135 --teach-tm 21 --menus --keep-pp 75=12 22=9 --max-age 8
advance_plateau drain2 6 survey --revisit target/kanto/push/lance.pt --region 247=245 113=210 --event 2289=135 --teach-tm 21 --keep-pp 75=12 22=9 --max-age 6
advance_plateau dragons 7 reserve --region 247=90 113=360 --event 2297=150 2302=120 --trainer-credit --vitality 29 --max-age 10 --keep-pp 75=20 72=5 22=3
advance_plateau aero 16 reserve --revisit target/kanto/push/dragons.pt --region 247=100 113=170 --event 2297=150 2302=120 --trainer-credit --vitality 29 --max-age 8 --teach-tm 21 --keep-pp 75=19 72=5 22=3
advance_plateau lance2 4 reserve --region 113=200 --event 2297=150 2302=150 --trainer-credit --vitality 21 --max-age 8
advance_plateau dragonhp 5 reserve --region 113=260 --event 2297=140 2302=140 --trainer-credit --vitality 114 --max-age 4 --keep-pp 72=6
advance_plateau health2 40 reserve --revisit target/kanto/push/dragonhp.pt --region 113=260 --event 2297=140 2302=140 --trainer-credit --vitality 103 --max-age 2 --keep-pp 72=6
advance_plateau recover 6 survey --region 113=250 120=120 --event 2297=120 --medicine heal --menus --max-age 7
advance_plateau toxic 6 survey --region 113=250 120=120 --event 2297=120 --teach-tm 6 --max-age 2 --vitality 67 --keep-pp 15=4
advance_plateau rival 12 reserve --region 113=200 120=275 118=500 --event 2305=155 --trainer-credit --vitality 23 --teach-tm 6 --max-age 3
advance_plateau champ 18 reserve --region 120=300 118=590 --event 2305=155 --trainer-credit --vitality 112 --keep-pp 15=14 --max-age 4
advance_plateau champ2 72 reserve --revisit target/kanto/push/champ.pt --region 120=300 118=590 --event 2305=155 --finish --vitality 96 --keep-pp 15=9 --max-age 5
advance_plateau fire 24 venture --region 120=240 118=530 --event 2305=155 --finish --vitality 42 --max-age 7
)
```

</details>

## Audit and playback

Run these commands from the repository root with the local game files, the matching seed and plateau archive, and the shared library built by `blood/build_rl.sh`. They use the Hall of Fame node from this experiment. The default output paths replace any earlier policy and recording. Preserve existing runs before reusing those paths. The audit reads every saved parent edge. It checks the root hashes, initial observations, step continuity, monotonic stages, agreement of recorded actions with the next observation, complete feature equality at branch joins and agreement of occupied GPU slots with their saved endpoints. The edge digest covers the seed actions, IDs, parent IDs and actions. This is an internal consistency check across the archive. The selected paths have independent end-to-end playthroughs. Other archive branches receive structural checks only. The continuous training lanes use an evolving stochastic policy and are separate from the frozen evaluation.

To avoid assembling a fictional trajectory from different population peaks, the audit also traces one retained branch. Among occupied slots it prioritizes Hall of Fame teams, badges, stage, event count, lead level, total wins and party HP in that order, breaking ties by newest node. This is the `representative` field. Its map coverage includes the intermediate observations of its own ancestors only. Its inventory and HP are from that slot's WRAM. The independent `peaks` field may refer to several nodes. The representative’s `timeline` records the first observation of each milestone, changes of party size, and the most recent trainer victory with its individual knockouts before each new badge. The separate party list includes both the roster ID and the per-member record, moves, PP, level and health. The audit checks the party level sum and actual HM move flags in every occupied slot.

```sh
export PATH="$HOME/.blood/bin:$HOME/.local/bin:/usr/local/cuda/bin:$PATH"
export GBXCULE_SKIP_WARP_WARMUP=1 OMP_NUM_THREADS=4
CUDA_VISIBLE_DEVICES="" uv run --no-sync python tools/audit_blood_kanto.py --path target/kanto/plateau --output target/kanto_plateau.json
flock --no-fork /tmp/t3-gb10-gpu.lock uv run --no-sync python tools/distill_blood_kanto.py 566657 --path target/kanto/plateau
flock --no-fork /tmp/t3-gb10-gpu.lock uv run --no-sync python tools/eval_blood_kanto.py --record 2 --audit
CUDA_VISIBLE_DEVICES="" uv run --no-sync python tools/render_blood_kanto.py
CUDA_VISIBLE_DEVICES="" uv run --no-sync python tools/render_blood_kanto.py --verify-only
CUDA_VISIBLE_DEVICES="" uv run --no-sync python tools/verify_blood_kanto.py --path target/kanto/plateau --video
```

Evaluation without `--audit` needs only the exported policy, the root, the ROM and the built library. Video encoding needs ffmpeg with libx264, ffprobe and DejaVu fonts. The renderer uses the native PPU captures from the same live evaluation. It samples two frames per decision, scales 160 × 144 pixels to 640 × 576 with nearest neighbor, and adds the HUD below. The video is silent and accelerated. Chapter markers point to the recorded frames used for the main milestone screenshots. The first and last frames are held briefly. For short fades the PNG index distinguishes the triggering decision from the nearby clear screenshot. At the end, the game registers the team during a longer fade. The Hall of Fame chapter starts on the last clear dialogue frame. The separate registration still shows the pale screen and the updated HUD. The video retains the fade and ends at registration, before the credits.

| Local file under `target/` | Contents |
| --- | --- |
| `kanto/seed.pt` and `kanto/plateau/lineage-*.pt` | Bootstrap machines and observations, then per-generation observations, decisions and parent links |
| `kanto/league/frontier.pt` and `kanto/league/train.jsonl` | Resumable bank, continuous lanes, optimizer and RNG state, plus experiment log |
| `kanto_league.json` | Verified three-badge parent tree, map coverage and per-metric maxima over archived endpoints |
| `kanto/tunnel/frontier.pt` and `kanto/tunnel/train.jsonl` | Four-badge bank and cumulative log used to select node 273665 |
| `kanto_tunnel.json` | Parent and coverage audit for the four-badge archive |
| `kanto/rocket/frontier.pt` and `kanto/rocket/train.jsonl` | Original five-badge bank and cumulative log at Fuchsia Center |
| `kanto_frontier.json` | Five-badge archive audit |
| `kanto/{marsh,volcano,earth,indigo}/` | Training snapshots after badges six, seven and eight and arrival at Indigo Plateau |
| `kanto/plateau/frontier.pt` and `kanto/plateau/train.jsonl` | Final bank and cumulative search history |
| `kanto_plateau.json` | Hall of Fame archive audit, including a representative lineage and independent population peaks |
| `kanto/celadon/` | Earlier continuous recording, policy and evidence at four badges |
| `kanto/thunder/` | Earlier continuous recording, policy and evidence at three badges |
| `kanto/cascade/` | Earlier continuous recording, policy and evidence at two badges |
| `kanto_proof.json` | CPU cross-check of the checkpoint, archive ancestry, greedy actions, trace and frame hashes |
| `kanto_movie_proof.json` | MP4 digest, chapter and PNG counts, and decoded picture checks |
| `kanto_policy.pt` and `kanto_policy.lineage.pt` | Frozen neural policy and separate post-play audit data |
| `kanto_eval.json` | Hashes, comparisons, transitions and final statistics |
| `kanto_eval.trace.json` | Every action and the full 8 KiB WRAM at every decision, including reset |
| `kanto_eval.frames.npy` | Raw 160 × 144 shade indices |
| `kanto_rl_run.milestones.json` | Screenshot filenames, timestamps, video frame numbers and SHA-256 digests |
| `kanto_rl_run.mp4`, `kanto_rl_run.ffprobe.json` and `kanto_milestones/` | H.264 recording, stream metadata and PNG stills |

For each trace row, base64-decode `wram_xor_zlib`, decompress with zlib and XOR the result with the previous image. Start from 8,192 zero bytes. The SHA-256 of the reconstructed image must equal `wram_sha256`. Address C000 is offset zero. The verifier reads map, coordinates, badge mask, quest flags, bag slots, Hall of Fame count and the event-bit union again from those bytes. It checks each party and battle field against raw WRAM, verifies the parcel transaction, all eight gym teams and defeat flags, the fossil and ticket, and obtaining, teaching and using Cut. It also checks the two earlier Giovanni fights, the Silph and Route 22 rival fights, the five League rosters, the order of their defeat flags and the Hall of Fame registration. The lock bits must both be set in the Gym before the Thunder Badge. Each knockout and victory must match the battle RAM.

The additional CPU checker traces the archived parent files back to the original bootstrap, checks the audit sidecar and computes every greedy action once more from the policy and those observations. When the selected node still occupies a bank slot, the checker also compares the entire final WRAM against that slot. A continued search can reuse slots while retaining immutable parent links. It does not change the inputs to the live game. With `--video` it checks each PNG against the corresponding native capture, verifies chapter timing and frame counts, and compares the decoded H.264 frames with those PNGs. The movie comparison allows for lossy encoding. The ROM, save, training snapshots and media are local only.

## Verification on GB10

For the Python tests, use the same inherited lock as the trainer. On the shared GB10 the following pytest hook yielded between tests. The separate `blood/test_cuda.sh` runner locks its own executables.

```sh
flock --no-fork /tmp/t3-gb10-gpu.lock uv run --no-sync python - <<'PYTHON'
import time
import pytest
from gbxcule.rl.blood_kanto_env import share_gpu

class Handoff:
    last = 0.0

    def pytest_runtest_teardown(self, item, nextitem):
        if time.monotonic() - self.last >= 1.5:
            share_gpu()
            self.last = time.monotonic()

raise SystemExit(pytest.main([
    "-q", "tests/test_blood_ppo.py", "tests/test_blood_kanto.py",
    "tests/test_blood_kanto_cpu.py",
], plugins=[Handoff()]))
PYTHON
```

- Blood check and lint passed. All 48 Blood tests passed with the shared GPU lock on the test executables. The separate CUDA suite passed all 10 tests.
- The three Python files above passed 86 tests, including recording parity, archive integrity, trainer introduction, terrain, item and move selection scores, and bitwise equivalence of the fixed recurrence.
- Ruff format and lint passed for the Makefile's `src bench tools tests` scope. Pyright reported zero errors and six missing-source warnings for optional Gymnasium and PufferLib imports.
