# Retail Red through the Rainbow Badge

The Blood SM83 replay starts in Viridian Mart, activates through the Bag,
cleans up in Viridian Center, then learns and uses Cut and earns the first
four badges. From release, the physical pad carries only neutral frames and
complete weight transfers. The SM83 chooses the actions. This is one
deterministic TAS trajectory, with emulator timing, seed and starting state
fixed.

## Reproduce

Run from the repository root with Blood, PyBoy and the local US Red
cartridge. The runners check the ROM hash before and after use. They never
write a battery file.

```sh
sha256sum red.gb
uv run --frozen python -m tools.haunted_live.kanto_train
uv run --frozen python -m tools.haunted_live.kanto_train --refit --tape target/kanto.pad
GBXCULE_SKIP_WARP_WARMUP=1 uv run --frozen pytest -q tests/test_haunted_live.py tests/test_haunted_kanto_live.py
```

The second replay command also refits from live observations, compares every
published byte and creates a new file containing one pad mask per frame.
Its SHA-256 is
`064d0d71c1761b97d3b5033f134dd36adaf9f893f7b69c5b379ef106d31fd420`.
Run it with a fresh output path.

## What is prepared

`kanto_starter.charmander()` replays 27,800 frames from PyBoy DMG power-on
with no save. It picks the right ball, fights Squirtle, loses and obtains
Oak's Parcel. Red generates the trainer ID A2EE, DVs E2FF, Scratch, Growl
and the level-5 stats of 19 HP, 11 Attack, 9 Defense, 13 Speed and 11
Special. Both Hall of Fame traces start with a 19 HP Charmander with those
moves and reach the Mart at **level 6**. The loss preserves level 5. The
trainer ID and rival outcome come from this new playthrough.

The proof adds a checksummed battery from a separate in-game save for the
integrity check. Before the first proof frame, `prepare` places that same
starter in the active Box 1 in WRAM, puts the Parcel in PC items and sets
up the five helpers and one listed Bag item, 8F. The bootstrap occupies
unused Bag storage past its terminator. There is no claim that the setup
party or 8F was acquired in normal play.

The opening uses 7,780 frames to install through 8F, 17 additional SELECT
frames and 6,871 frames of PC cleanup. On both CPUs the player leaves
Viridian Center on frame 14,668 with zero battles and zero policy commits,
the original starter alone, the five helpers in Box 1, 8F and the Potion in
the PC, and only the Parcel in the Bag. The Bulbasaur regression uses the
Phase 2 loader and the same cleanup in 10,202 frames. Its SHA-256 is
`61c62ea357bd91f69f3bd075759ee17b6daeb498a136f1394af425e13607779e`.

## Section and receiver

| Bank | Inclusive addresses | Bytes | Contents |
| --- | --- | ---: | --- |
| 1 | A000–A15F | 352 | Header and 16 descriptors |
| 1 | A160–A19F | 64 | Latch, PRNG, counters and pending decision |
| 1 | A1A0–A29F | 256 | 32 committed actions and seven cue bytes per slot |
| 1 | A2A0–A39F | 256 | Scratch and private stack |
| 1 | B524–BD7D | 2,138 | Scheduler, receiver, coordinates and noise table |
| 1 | BD7E–BE44 | 199 | Initial loader |
| 1 | BE80–BEA6 | 39 | Relay and DMA staging |
| 0 | B880–BEFF | 1,664 | Rows 0–63 |
| 2 | BAF0–BEFF | 1,040 | Rows 64–103 |
| 3 | BAF0–BEFF | 1,040 | Rows 104–143 |
| 0–3 | BF00–BFFF | 1,024 | Bank-local scratch, comparison, switchers and IDs |

Total reserved is 8,072 of 9,334 available SRAM bytes. Red owns 23,434
bytes and the margin is 1,262. The copied Phase 2 relay occupies 29 WRAM
bytes and the DMA hook uses ten HRAM bytes. Blood traps transient stores
by the runtime outside its reserved SRAM. Red itself uses its sprite
buffers. The verifier compares the final SRAM image, including the save,
Hall of Fame and twelve PC boxes, and checks the main save checksum.

A section starts with `HK`, version 1, a little-endian 16-bit section ID
and a descriptor count in 1–16. The rest of the 32-byte header is reserved.
Each 20-byte descriptor contains a little-endian latch, first row, count
and 16 feature indices. Each row bank stores its keys, signed logits and
little-endian next latches in that order. The wire order is directory,
bank 0, bank 2, bank 3. There are exactly 4,096 bytes per section.

The student reads 16 selected grid, HUD or action-history values. It uses
both tilemaps, LCDC, SCX, SCY, WX and WY, and waits for accessible VRAM.
It reads no game WRAM or OAM features. Earliest rows win ties, including
a zero-hit tie. Capture, up to 18 slices, readout and an eight-poll hold
take 28 eligible polls. The commit draws eight xorshift16 samples at scale
0.17 from seed 61. Human input cancels pending work. Hold SELECT+B for 16
polls and release to restore stock DMA.

After a committed latch leaves the directory, the triggering action
finishes its hold and inference waits. Send eight SELECT+START masks
(`0C`), the section, two big-endian CRC-16/CCITT-FALSE bytes and one
neutral confirmation. All 4,107 polls forward neutral to Red. Payload
masks are raw, including other chords. Destination addresses are resident
constants. CRC, version, consecutive ID, required latch, row bounds,
feature indices and confirmation must all pass. A rejected transfer stays
suspended until a complete retry. Success starts a fresh capture with the
same history, latch and RNG. The tape leaves extra neutral time at
boundaries where Red temporarily stops polling.

## Training and verification

The two archived Hall of Fame traces train the initial parcel memory.
An exit on row 45 handles the Viridian ledge. For later sections the
route coach followed the Blood Hall of Fame waypoints and supplied TAS
corrections during exploratory retail rollouts. `kanto_lessons.npz`
contains 10,526 distinct labeled cues across 725 subsequent contexts,
the feature sets, section end frames and reproducible signed readouts.
The labels encode actions and exit transitions. There are no full
screens, WRAM values or per-frame gameplay inputs in the archive.

The training fork tries a sparse student with one exemplar per class.
It queries the recurrent `haunted_neural_rl` checkpoint on each live
capture. OAM is available to the teacher and diagnostics only. A new cue
takes the teacher's sampled action. Existing route corrections take
precedence where the teacher drifts. Only the training fork can replace a
pending readout before the SM83 samples it. The refit recorded 3,007
student corrections including 1,180 wrong latch transitions. The teacher
agreed on 14,381 of 20,361 sampled actions. The route therefore depends
on supervised corrections.

The fitter starts with the majority medoid and adds the farthest
misclassified cue until all training actions and exits agree. Each
section fits four 16-row and eight 10-row contexts. Per winning row it
projects the teacher logits onto the constraints for all eight noisy
scores at every visit. The integer sampler remains active. It chose a
strictly lower raw logit on 1,186 commits.

The distinct proof executable takes a fixed tape with no training channel.
The offline verifier reconstructs each capture from the PPU and the
reference ring, checks the winning row, similarity, signed logits, action,
seed, latch, entire ring and forwarded input, and audits the receiver and
DMA. All **20,361** commits matched NumPy across **62** sections (253,952
weight bytes), 61 successful swaps, 145 battles and 831,511 eligible polls.
No transfer failed and no human input was forwarded after release.

| Event | First proof frame | Sections used |
| --- | ---: | ---: |
| Parcel delivered | 25,236 | 2 |
| Boulder Badge | 174,593 | 19 |
| S.S. Ticket | 402,409 | 32 |
| Cascade Badge | 454,397 | 35 |
| HM01 | 493,213 | 37 |
| Cut learned | 499,254 | 38 |
| Thunder Badge | 536,853 | 41 |
| Rainbow Badge | 841,208 | 62 |

The 841,215-frame run took 14,763,938,863 emulated M-cycles. The 154-byte
kernel costs exactly `194 * rows + 19` M-cycles. Peak callback time was
3,821 M-cycles including DMA, and 1,750 while waiting or receiving.
Vector entry through RETI peaked at 16,725. Including hardware dispatch
gives 16,730 of 17,556 M-cycles. Separate tests exercise all eight
bank/enable combinations on both CPUs.

This progression is specific to Blood. On PyBoy the first live transfer
succeeds and NumPy parity holds, but at the second transfer boundary the
route is still on Route 1. Extending to PyBoy requires its own live
corrections and transfer timing.

## Continue from Celadon

The last commit leaves a level-38 Charizard with Slash, Cut, Ember and
Leer in Celadon Gym. The active section ID is 61, latch 725, seed
`96D7`. The last 20 neutral polls are already preparing the next decision.
Use the published prefix when collecting the next cues. Split congested
contexts with `kanto_train.split`, marking a distinct exit cue, and
replay every changed boundary because a transfer changes the game's RNG.
The next waypoints are Rocket Hideout, Silph Scope, Pokémon Tower,
Poké Flute, Fuchsia and Koga. Plan the Safari Zone HMs and a Surf user,
then finish the remaining gyms, Victory Road, League and Hall of Fame.
Recheck the entire prepared-state tape after each extension.
