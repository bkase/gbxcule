# Retail Red from Viridian Mart to the Hall of Fame

A single Blood SM83 replay of **1,840,579 frames** earns all eight badges
and wins all five League battles. Red inducts Charizard, Rhyhorn and Lapras
on map 118. The proof starts at the prepared Viridian Mart fixture, loads
the student through 8F and releases control after PC cleanup. From that
point the physical pad carries only neutral frames and complete weight
transfers. The SM83 chooses the actions. This is a deterministic TAS
trajectory with a fixed emulator, seed and starting state.

## Reproduce

Run from the repository root with Blood, PyBoy and the local US Red
cartridge. The runners check the ROM hash before and after use. They never
write a battery file.

```sh
sha256sum red.gb
uv run --frozen python -m tools.haunted_live.kanto_train
uv run --frozen python -m tools.haunted_live.kanto_train --refit --export target/haunted_live/hof
GBXCULE_SKIP_WARP_WARMUP=1 uv run --frozen pytest -q tests/test_haunted_live.py tests/test_haunted_kanto_live.py
```

With `--refit`, the trainer fits from live observations, compares every
published tape byte, then builds a separate replay executable. The
`--export` option writes the verified run to a fresh destination. The optional
`--tape PATH` writes just the pad. Each frame is one mask byte, in the
order A, B, Select, Start, Right, Left, Up, Down from bit 0 to bit 7.
The local ROM must hash to
`5ca7ba01642a3b27b0cc0b5349b52792795b62d3ed977e98a09390659af96b7b`.

### Frozen rendering inputs

| File in `target/haunted_live/hof/` | Contents |
| --- | --- |
| `charmander-8f.state` | 167,676-byte pre-frame-1 PyBoy v15 DMG state |
| `charmander-hof.pad` | 1,840,579 physical pad masks, including bootstrap and swaps |
| `kanto-hof.sections` | 159 consecutive 4,096-byte images, indexed by section ID |
| `hof-manifest.json` | Hashes, milestones, upload boundaries, CRCs, decision frames, timing, party and Hall record |

All frame indices are **one-based and inclusive**. To render frame `f`,
advance the same Blood CPU from the fixture using `pad[f - 1]` for that
frame. Advance through every frame, including transfers, even when omitting
frames from the video. Section IDs start at zero. The manifest's
`decision_frames` are observed SM83 commits. Milestones identify the
active section by the last accepted transfer. The files are generated
locally in the ignored target directory.

| Artifact | SHA-256 |
| --- | --- |
| Fixture | `37d536f20441b0efde6cf7c203b31d20903a867fd1162afdcde27ad59b143d00` |
| Pad | `58611c4b39d4ec102c8c21f74da5f43c1fff21ab38a5d232f980a999db69ba0f` |
| Sections | `724fbb75efa9fe81a65a9de267c9ca912c2064e62e2bab95410c6961f43ace1c` |

## Capture and render the evidence video

Run these commands after the frozen export. Capture needs about 28 GB
of temporary space including the output. Rendering needs FFmpeg with
libx264, ffprobe and the local [film fonts](../haunted_film/README.md).
Supply `--fonts DIR` if the fonts live outside `target/film/fonts`.
The five TTFs used are Barlow Black Italic, Barlow SemiBold, Barlow
Condensed Bold, Barlow Condensed Black Italic and IBM Plex Mono SemiBold.

```sh
uv run --frozen python -m tools.haunted_live.evidence_video capture
uv run --frozen python -m tools.haunted_live.evidence_video render
uv run --frozen python -m tools.haunted_live.evidence_video qc
```

`all` combines capture and render. Render already runs QC. The separate
`qc` step repeats the decode and contact sheet extraction without encoding.
Use `--directory DIR` to select a different copy of the frozen export.
The video is silent. All generated files stay in the same ignored directory.

The Blood replay samples visible lines on entry to pixel transfer at dot 80
using the core's background, window, sprite and palette renderer. This is
Blood's scanline model. It does not simulate mid-line pixel FIFO effects.
The capture branch never writes to emulated RAM or changes input or CPU
timing. Before publishing any footage, the tool checks the ROM, replays
the complete tape, verifies the starter, compares all decisions with
NumPy, checks SRAM and regenerates the exact frozen manifest. Fixture
index 0 is rendered from the imported state before the first pad mask.

| Output | Contents |
| --- | --- |
| `hof-lcd.gray` | 577,707 raw 160×144 gray8 samples, row-major, 23,040 bytes each, 255/170/85/0 from lightest to darkest |
| `hof-lcd.frames.npy` | Strictly increasing uint32 source frame for each sample |
| `hof-telemetry.npy` | Structured data at every tape frame including physical pad, forwarded joypad, party, badges, battles, counters, latch and PRNG |
| `hof-lcd.json` | Indexing notes, capture hashes, verification counts and final state |
| `haunted-live-hof-evidence.mp4` | 1920×1080, 60 fps, 6× nearest-neighbour LCD in four olive shades |
| `hof-evidence.frames.csv` | Zero-based video index, source frame, speed and zero-based LCD sample index |
| `hof-contact-sheet.png` | 40 decoded video frames from the Mart to the trainer screen |
| `hof-evidence-qc.json` | ffprobe metadata, decode and LCD comparison results, contact sheet frames and video hash |

The file contains every fourth frame, plus **every frame** from 0 through
26,000 and from 1,832,000 through 1,840,579, within 900 frames of every
milestone, starting 2,400 frames before each badge, and from 600 frames
before to 600 frames after the section 080 upload. Use the index for
random access. This example reads Charizard's induction without emulation.

```python
from pathlib import Path

import numpy as np
from PIL import Image

p = Path("target/haunted_live/hof")
frames = np.load(p / "hof-lcd.frames.npy")
lcd = np.memmap(p / "hof-lcd.gray", "u1", "r").reshape(-1, 144, 160)
f = 1_839_150
i = frames.searchsorted(f)
assert frames[i] == f
Image.fromarray(lcd[i]).save(p / "charizard.png")
print(np.load(p / "hof-telemetry.npy")[f])
```

The multiplier is the exact number of tape frames advanced per video
frame. At 1× one tape frame appears per 60 Hz video tick. Every output
image uses its own physical mask, with no button persistence. A section
number denotes the last accepted image. Gold marks incoming weight bytes
and mint marks accepted data. The 4,096 bytes are part of the 8,072-byte
reservation. The counter excludes the loader, headers, chords and CRCs.
Gym dialogue comes before the badge flags, so the edit slows for both.
Red's own single-colour fades remain in the footage. QC decodes the entire
video and checks the centre of each enlarged LCD pixel against the
corresponding source shade, including during those fades.

## What is prepared

`kanto_starter.charmander()` replays 27,800 frames from PyBoy DMG power-on
with no save. It picks the right ball, fights Squirtle, loses and obtains
Oak's Parcel. Red generates the trainer ID A2EE, DVs E2FF, Scratch, Growl
and the level-5 stats of 19 HP, 11 Attack, 9 Defense, 13 Speed and 11
Special. Both archived teacher traces start with a 19 HP Charmander with
those moves and reach the Mart at **level 6**. The loss preserves level 5. The
trainer ID and rival outcome come from this new playthrough.

The proof adds a checksummed battery from a separate in-game save for the
integrity check. Before the first proof frame, `prepare` places that same
starter in the active Box 1 in WRAM, puts the Parcel in PC items and sets
up the five helpers and one listed Bag item, 8F. The bootstrap occupies
unused Bag storage past its terminator. There is no claim that the setup
party or 8F was acquired in normal play.

On frame 125 the CPU enters the party through 8F. Frames 126–7,747
deliver the loader, records and checksum. The boot CRC `19E1` covers the
records starting at frame 325, including the runtime and weights. The
section-0 weights alone have CRC `74A9`. The DMA hook activates at 7,748.
The menu closes by 7,780. After 17 additional SELECT frames, PC cleanup
runs from 7,798 through 14,668. On both CPUs the player leaves
Viridian Center on frame 14,668 with zero battles and zero policy commits,
the original starter alone, the five helpers in Box 1, 8F and the Potion in
the PC, and only the Parcel in the Bag. The full proof captures WRAM at
release and compares the starter, OT, nickname, boxed helpers and both
inventories to the original fixture. The Bulbasaur regression uses the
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
buffers. The verifier compares the full final SRAM image. Both PC banks,
including all twelve boxes and their checksums, and the checksummed main
save are byte-identical to their starting contents. The only changes in
Red's occupied space are sprite data and the first Hall of Fame record.
The verifier reconstructs that exact 96-byte record from the final party
and checks the species, levels, eleven-byte nicknames, terminator and
padding. The other 49 team slots remain empty.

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
contains 24,876 distinct labeled cues across 1,885 subsequent contexts,
the feature sets, section end frames and reproducible signed readouts.
The labels encode actions and exit transitions. There are no full
screens, WRAM values or per-frame gameplay inputs in the archive.

The training fork tries a sparse student with one exemplar per class.
It queries the recurrent `haunted_neural_rl` checkpoint on each live
capture. OAM is available to the teacher and diagnostics only. A new cue
takes the teacher's sampled action. Existing route corrections take
precedence where the teacher drifts. Only the training fork can replace a
pending readout before the SM83 samples it. The refit recorded 7,895
student corrections including 2,923 wrong latch transitions, with zero
unseen cues. The teacher agreed on 26,028 of 41,648 sampled actions.
The route therefore depends on supervised corrections.

The fitter starts with the majority medoid and adds the farthest
misclassified cue until all training actions and exits agree. Each
section fits four 16-row and eight 10-row contexts. Per winning row it
projects the teacher logits onto the constraints for all eight noisy
scores at every visit. The integer sampler remains active. It chose a
strictly lower raw logit on 3,622 commits.

The distinct proof executable takes a fixed tape with no training channel.
The offline verifier reconstructs each capture from the PPU and the
reference ring, checks the winning row, similarity, signed logits, action,
seed, latch, entire ring and forwarded input, and audits the receiver and
DMA. All **41,648** commits matched NumPy across **159** sections
(651,264 weight bytes), 158 successful swaps, 223 battle entries and
1,829,098 eligible polls. The trajectory visited 1,886 latch values
including section 0 and used 12,368 distinct section/row pairs. No
transfer failed. Checking the complete tape against the observed
confirmations also rules out stray masks between polls. The first
decision committed at 14,689 and the last at 1,840,552.

## Verified route

The route uses Routes 12–15 to Fuchsia, then crosses Route 21 from
Pallet on Lapras. It uses Strength on all three floors of Victory Road.
The table records the first observed badge bits, received items, map
entries and field actions. Rival wins use the end of trainer battle
with a surviving lead. League victories use bit 1 of Red's respective
`$D863`–`$D867` flag on the matching battle map.

| Event | Frame | Section ID |
| --- | ---: | ---: |
| Parcel delivered | 25,236 | 1 |
| Brock · Boulder Badge | 174,593 | 18 |
| S.S. Ticket | 402,409 | 31 |
| Misty · Cascade Badge | 454,397 | 34 |
| HM01 | 493,213 | 36 |
| Cut learned | 499,254 | 37 |
| Lt. Surge · Thunder Badge | 536,853 | 40 |
| Erika · Rainbow Badge | 841,208 | 61 |
| Rocket Hideout | 865,896 | 64 |
| Lift Key | 889,880 | 67 |
| Silph Scope | 924,673 | 70 |
| Pokémon Tower | 984,667 | 77 |
| Pokémon Tower 7F | 1,031,345 | 80 |
| Mr. Fuji’s house | 1,048,916 | 81 |
| Poké Flute | 1,059,756 | 83 |
| Route 12 | 1,062,846 | 83 |
| Snorlax cleared | 1,089,926 | 85 |
| Route 13 | 1,102,131 | 86 |
| Route 14 | 1,116,898 | 87 |
| Route 15 | 1,128,296 | 88 |
| Fuchsia City | 1,134,572 | 89 |
| Safari Zone | 1,148,391 | 90 |
| Rhyhorn caught | 1,168,150 | 92 |
| Gold Teeth | 1,175,050 | 93 |
| Secret House | 1,175,856 | 93 |
| HM03 Surf | 1,176,574 | 93 |
| Warden’s house | 1,187,488 | 94 |
| HM04 Strength | 1,188,483 | 94 |
| Koga · Soul Badge | 1,227,445 | 97 |
| Silph Co. | 1,265,425 | 101 |
| Card Key | 1,275,021 | 102 |
| Silph Co. 7F | 1,282,268 | 102 |
| Silph Co. rival defeated | 1,296,588 | 103 |
| Lapras received | 1,298,438 | 103 |
| Silph Co. 11F | 1,299,410 | 103 |
| Silph Co. Giovanni defeated | 1,322,520 | 105 |
| Sabrina · Marsh Badge | 1,349,482 | 107 |
| Lapras learns Strength | 1,358,849 | 108 |
| Lapras learns Surf | 1,364,814 | 109 |
| Pallet Town | 1,425,547 | 116 |
| Surf on Route 21 | 1,426,728 | 116 |
| Cinnabar Island | 1,442,759 | 118 |
| Pokémon Mansion | 1,445,994 | 118 |
| Secret Key | 1,469,282 | 121 |
| Blaine · Volcano Badge | 1,530,639 | 128 |
| Giovanni · Earth Badge | 1,596,995 | 134 |
| Route 22 rival defeated | 1,617,567 | 135 |
| Victory Road 1F | 1,636,717 | 137 |
| Strength on 1F | 1,642,788 | 138 |
| Victory Road 2F | 1,652,039 | 139 |
| Strength on 2F | 1,652,421 | 139 |
| Victory Road 3F | 1,662,595 | 140 |
| Strength on 3F | 1,663,004 | 140 |
| Indigo Plateau | 1,698,457 | 144 |
| Indigo Plateau Pokémon Center | 1,698,792 | 144 |
| Lorelei battle begins | 1,714,559 | 146 |
| Lorelei defeated | 1,722,523 | 146 |
| Bruno battle begins | 1,729,638 | 147 |
| Bruno defeated | 1,741,618 | 148 |
| Agatha battle begins | 1,743,294 | 148 |
| Agatha defeated | 1,758,142 | 149 |
| Lance battle begins | 1,766,090 | 150 |
| Lance defeated | 1,798,572 | 154 |
| Champion battle begins | 1,808,721 | 155 |
| Champion defeated | 1,834,202 | 158 |
| Hall of Fame room · map 118 | 1,837,289 | 158 |
| Hall of Fame counter `$D5A2 = 1` | 1,838,707 | 158 |
| Team written to SRAM | 1,840,254 | 158 |
| Trainer screen · end of tape | 1,840,579 | 158 |

The first 61 sections (IDs 0–60) and the tape through frame 825,396
are byte-identical to Phase 3B-1. The original last context needed an
exit to continue, so section 61 was refitted. At frame 841,215, the
original 20,361 decisions have left the level-38 Charizard at the same
Celadon Gym handoff with latch 725 and seed `96D7`. The regression checks
the original commit frames, actions, latches and seeds against a digest
from the Phase 3B-1 replay. The next decision commits on frame 841,216.
New section boundaries change the RNG during
transfer, so the entire route was refitted and replayed from the Mart.

The League run uses X Accuracy and Fissure against Lorelei, Flamethrower
against Bruno and Agatha, and Slash against Lance. Charizard learns Fire
Blast before the Champion. The final party is Charizard Lv.59 (125/183 HP,
Slash, Cut, Fire Blast, Fissure), Rhyhorn Lv.26 (81/81 HP) and Lapras
Lv.15 (64/64 HP, Water Gun, Growl, Strength, Surf). The tape continues
past the first counter increment to capture Red's SRAM write and the
trainer screen. The final badge byte is `FF`, the five League bytes are
`42 42 42 C2 02`, the latch is 1,885 and the seed is `92E0`.

## Timing and scope

The run took 32,304,406,763 emulated M-cycles. The 154-byte kernel costs
exactly `194 * rows + 19` M-cycles. Peak callback time was 3,821 M-cycles
including DMA, 1,750 while waiting or receiving, and the initial receiver
peaked at 567. Vector entry through RETI peaked at 16,725. Including five
cycles for hardware dispatch gives **16,730 of 17,556 M-cycles**, leaving
826. Separate tests exercise all eight bank/enable combinations on both
CPUs.

This full trajectory is specific to Blood. On PyBoy the first live
transfer succeeds and NumPy parity holds, but at the second transfer
boundary the route is still on Route 1. Extending to PyBoy requires its
own live corrections and transfer timing.
