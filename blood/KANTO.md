# Learning beyond Oak's Parcel on Blood CUDA

The goal is continuous play from the post-starter save through the Hall of Fame. This is a partial result on one deterministic game. The archived frontier measures the best experiences a population of neural policies found. The recorded run measures what one frozen neural network can do from reset. Generalization to another start or a changed action sequence remains untested.

## Continuous policy result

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

**Limits.** This is a single deterministic success after trajectory-specific distillation. A small change in inputs could send the student off the recorded path. The population's observed progress ended around Cerulean. Rival and Nugget Bridge, Bill's ticket, the ship, teaching and using Cut, the remaining six badges and the Pokémon League are open. The highest-value next experiment is to maintain several successful paths with varied battles, HP and PP, then test whether the recurrent model can recover from different outcomes. The game-completion machinery alone does not establish that the actor has learned those tasks.

## Starting point

The only root is `states/rl_oak_parcel/start.state`, SHA-256 `c152482e04c9032df7830f62d0e5635b586c03777a06a14c4a78ed472d003dfe`. The English `red.gb` is `5ca7ba01642a3b27b0cc0b5349b52792795b62d3ed977e98a09390659af96b7b`. Both hashes are checked before starting a machine. At reset the player is in Oak's Lab at (5, 4) with no badges, D74E = 0, an empty bag, and ₽3,000. The party consists of Bulbasaur (species 0x99), level 5, 135 XP, 20/20 HP, attack 10, defense 10, speed 10 and special 11. It knows Tackle (35 PP) and Growl (40 PP).

## Learning system

1. **Bootstrap.** The [previous parcel policy](PPO.md) sampled 544 decisions in each of 512 live machines. At the end 365 had the Pokédex. The first 64 successful machines seeded the bank. The small scout learned from the policy's observations and actions with extra weight on successful movement. The only outside model in this process is the parcel policy trained from this same start.
2. **Branching.** Of 512 lanes, 128 keep running continuously from reset. The other 384 draw self-discovered parents from 2,048 GPU slots. The scout embeds the stage and move IDs, sees menu, facing, PP and health features, and has separate battle and overworld logits. Per-lane output bias noise stays fixed for 16 decisions. Each action is sampled from the resulting neural logits. The optimizer reinforces combat actions on segments that inflict damage or win. This is reward-weighted self-imitation and population search after the initial PPO policy.
3. **Selection.** Every 16 decisions, 64 offspring enter the ring. Selection combines novelty, age, fitness, random perturbations and tile diversity. Some slots keep alternatives at the same battle tile. The curriculum gives training credit for reaching named regions, leveling, surviving, or recovering. For return visits it can weight parents near a transition or healing interaction previously observed by the population. No coordinate list or button sequence is supplied. These priorities select training parents only.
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

The kernel tracks both Snorlax encounters, the fossils, ticket, scope, flute, teeth, keys, HMs, party HM knowledge, Silph Giovanni, the Elite Four, champion and Hall of Fame. Later-game detectors have isolated WRAM fixture coverage. Only the events reached in live play have gameplay evidence. The diagnostic damage and win counters continue after the dense reward caps. Some training objectives use those counters to rank branches, so the population can still over-prioritize fighting.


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

## Frontier results

The audited bank contains 2,048 active slots. Across 1,404 generations and 11,780,096 policy decisions including bootstrap, the audit checked 90,368 nodes (512 roots plus 89,856 descendants). All recorded joins matched. The SHA-256 of the recorded actions and parent links is `2a32ec1aefde9e8cede5d872782f6379321c88fb52e6c2268e52adec022dc146`. The archive saw 32 distinct map IDs across all retained segments, including intermediate frames. Before selection, the branch endpoint histograms covered 35 map IDs. Museum 1F, Pewter Mart and the Bike Shop were observed but did not survive selection. The archived maxima were stage 6, 2 badges, 26 changed event bits, level 22, 7,709 XP, 26 victories, 18 trainer wins, 42 enemy KOs, and zero Hall of Fame teams. Node 89537 in Cerulean Gym was the first retained two-badge endpoint. Additional branches had the same peak and moved around Cerulean. No branch obtained the SS Ticket.

The 128 continuous *training* lanes ran for 23,008 decisions each under the changing stochastic scout. Their best endpoint had zero badges. Across these lanes the maximum lead level was 9, the maximum win count was 13 and none won a trainer battle. This gap is one reason for distilling an elite lineage. A smaller preliminary distillation ran for 1,232 decisions from reset, reached Route 2 and won two wild battles. Its actions and observations matched its own lineage.

Dyna was enabled in 552 generations. The largest per-invocation support had 1,437 occupied keys. Both overflow counters stayed at zero. The CUDA support test inserts 32,768 synthetic keys and checks the backed-up values. The 262,144-key capacity has not been stress-tested to saturation in gameplay.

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

## Audit and playback

The audit reads every saved parent edge. It checks the root hashes, initial observations, step continuity, monotonic stages, agreement of recorded actions with the next observation, complete feature equality at branch joins and agreement of occupied GPU slots with their saved endpoints. The edge digest covers the seed actions, IDs, parent IDs and actions. This is an internal consistency check across the archive. Only the chosen path has an independent end-to-end playthrough. The continuous training lanes use an evolving stochastic policy and are separate from the frozen evaluation.

```sh
export PATH="$HOME/.blood/bin:$HOME/.local/bin:/usr/local/cuda/bin:$PATH"
uv run --no-sync python tools/audit_blood_kanto.py
flock --no-fork /tmp/t3-gb10-gpu.lock uv run --no-sync python tools/distill_blood_kanto.py 89537
flock --no-fork /tmp/t3-gb10-gpu.lock uv run --no-sync python tools/eval_blood_kanto.py --record 2 --audit
uv run --no-sync python tools/render_blood_kanto.py
uv run --no-sync python tools/render_blood_kanto.py --verify-only
flock /tmp/t3-gb10-gpu.lock uv run --no-sync pytest -q tests/test_blood_ppo.py tests/test_blood_kanto.py tests/test_blood_kanto_cpu.py
```

Evaluation without `--audit` needs only the exported policy, the root, the ROM and the built library. Video encoding needs ffmpeg with libx264, ffprobe and DejaVu fonts. The renderer uses the native PPU captures from the same live evaluation. It samples two frames per decision, scales 160 × 144 pixels to 640 × 576 with nearest neighbor, and adds the HUD below. The video is silent and accelerated. Chapter markers point to the recorded frames used for the main milestone screenshots. The first and last frames are held briefly. During an in-game fade, the PNG index records both the triggering decision and the nearby clear screenshot. The full video retains the fades.

| Local file under `target/` | Contents |
| --- | --- |
| `kanto/seed.pt` and `kanto/scout/lineage-*.pt` | Bootstrap machines and observations, then per-generation observations, decisions and parent links |
| `kanto/scout/frontier.pt` and `kanto/scout/train.jsonl` | Resumable bank, continuous lanes, optimizer and RNG state, plus experiment log |
| `kanto_frontier.json` | Verified parent tree, map coverage and per-metric maxima over archived endpoints |
| `kanto_policy.pt` and `kanto_policy.lineage.pt` | Frozen neural policy and separate post-play audit data |
| `kanto_eval.json` | Hashes, comparisons, transitions and final statistics |
| `kanto_eval.trace.json` | Every action and the full 8 KiB WRAM at every decision, including reset |
| `kanto_eval.frames.npy` | Raw 160 × 144 shade indices |
| `kanto_rl_run.milestones.json` | Screenshot filenames, timestamps, video frame numbers and SHA-256 digests |
| `kanto_rl_run.mp4`, `kanto_rl_run.ffprobe.json` and `kanto_milestones/` | H.264 recording, stream metadata and PNG stills |

For each trace row, base64-decode `wram_xor_zlib`, decompress with zlib and XOR the result with the previous image. Start from 8,192 zero bytes. The SHA-256 of the reconstructed image must equal `wram_sha256`. Address C000 is offset zero. The verifier reads map, coordinates, badge mask, quest flags, bag slots, Hall of Fame count and the event-bit union again from those bytes. It also checks the parcel transaction, both gym leaders’ teams, their defeat flags and the fossil transaction. The ROM, save, training snapshots and media are local only.

## Verification on GB10

- Blood check and lint passed, along with 35 CPU/CLI and 9 CUDA tests.
- All 32 tests across the parcel, Kanto CUDA and Kanto CPU files passed in the CUDA-enabled environment. These include rollouts with PyTorch synchronization debugging enabled and updates, archive integrity, synthetic signal fixtures and native recording parity.
- The CPU project check passed with 485 tests, 95 skips and two Dreamer configuration warnings. Ruff passed. Pyright had zero errors and six missing-source warnings for optional Gymnasium and PufferLib imports.
