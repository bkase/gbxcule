# A controller-loaded neural policy for retail Red

**A 3,331-frame controller tape loaded the network and closed the menus in
55.768 seconds.** With only neutral input afterward, PyBoy delivered
Oak's Parcel after 10,209 total frames and Blood after 10,293. Both ran
the original 1 MiB US Red ROM. Across the four continuous trials per CPU,
NumPy reproduced **1,156/1,156 PyBoy and 1,247/1,247 Blood decisions**.
Those totals include the runs with a Route 1 detour and a second live
weight upload.

This is a prepared `8F` TAS experiment. The starting point is Viridian
Mart after pickup. A fixture editor arranges the party and Bag. The game
loads every policy byte from the pad after frame zero. There is no
organic dry-underflow setup, cold boot, hardware trial or full Kanto
run in this experiment.

## Reproduce

Use a local `red.gb` with SHA-256
`5ca7ba01642a3b27b0cc0b5349b52792795b62d3ed977e98a09390659af96b7b`.
The recorded versions were PyBoy 2.6.1, NumPy 1.23.3 and Blood 0.0.21.
From the repository root run the following commands.

```sh
sha256sum red.gb
blood --version
GBXCULE_SKIP_WARP_WARMUP=1 uv run --frozen pytest -q tests/test_haunted_live.py
GBXCULE_SKIP_WARP_WARMUP=1 uv run --frozen pytest -q -s tests/test_haunted_live.py -k 8f
uv run --frozen ruff check tools/haunted_live tests/test_haunted_live.py
uv run --frozen pyright tools/haunted_live tests/test_haunted_live.py
sha256sum red.gb
```

The [runner example](../tools/haunted_live/README.md) replays the same
tape on both CPUs. [The tests](../tests/test_haunted_live.py) include
28 direct-image checks and 25 controller checks. A missing ROM or Blood
compiler causes skips. The recorded run executed all 53.

## What fits on the retail cartridge

Red's header bytes `13 05 03` select MBC3, 1 MiB of ROM and four 8 KiB
SRAM banks. Of **32,768 SRAM bytes**, 23,434 belong to Red, leaving
**9,334 bytes** outside all five occupied ranges, including the volatile
sprite buffers in the occupied count. The micro-network needs **2,213
bytes** for weights and inference, 23.71% of that free space.

Earlier builds added 16 KiB ROM banks to a patched MBC5 image. The table
uses their allocated expansion spans, including padding and support code.
The [Neural Hall of Fame release](NEURAL_RL_LAB.md) has a **6,833,726-byte
BPS patch (6.83 MB)**, a 6,832,128-byte expansion span and 1,263,833
bytes of neural checkpoint files alongside Wave 2. These measure three
different artifacts. The 2,213-byte figure counts the live model and
kernel alone.

| Haunted Cartridge family | Extra ROM banks | Allocated ROM bytes |
| --- | ---: | ---: |
| [Synthetic 8 / 32 experts and sparse Parcel](HAUNTED_CARTRIDGE.md) | 44 / 142 / 44 | 720,896 / 2,326,528 / 720,896 |
| [RL S2 parcel / S4 Forest](HAUNTED_RL.md) | 44 / 70 | 720,896 / 1,146,880 |
| [H4 cold boot](HAUNTED_COLDBOOT.md) | 21 | 344,064 |
| [Wave 1 Q3, R6, R8 / North2](HAUNTED_EXPERIMENTS.md) | 38 / 43 | 622,592 / 704,512 |
| [Wave 2, 14 experts](HAUNTED_WAVE2.md) | 65 | 1,064,960 |
| [Threshold MoE, four badges / Koga / Sabrina](HAUNTED_HOF.md) | 16 / 60 / 104 | 262,144 / 983,040 / 1,703,936 |
| [Threshold MoE, Blaine / Giovanni / Indigo / Hall of Fame](HAUNTED_HOF.md) | 142 / 147 / 192 / 200 | 2,326,528 / 2,408,448 / 3,145,728 / 3,276,800 |
| [Hopfield small / sparse / large / wide](NEURAL_HOPFIELD_LAB.md) | 20 / 19 / 41 / 38 | 327,680 / 311,296 / 671,744 / 622,592 |
| [Hopfield compact / lean / transfer](NEURAL_HOPFIELD_LAB.md) | 36 / 21 / 37 | 589,824 / 344,064 / 606,208 |
| [Compact Kanto, original / repacked / 512 benchmark / combined](NEURAL_COMPACT_ARCH.md) | 351 / 111 / 44 / 154 | 5,750,784 / 1,818,624 / 720,896 / 2,523,136 |
| [Packed neural RL, 85 / 438 / 1,854 experts](NEURAL_RL_LAB.md) | 85 / 175 / 365 | 1,392,640 / 2,867,200 / 5,980,160 |
| [Neural Hall of Fame, 2,220 experts](../tools/haunted_neural_rl/experiments.jsonl) | 417 | 6,832,128 |
| Live parcel model, 80 prototypes | 0 | 0 |

The [live model](../tools/haunted_live/model.py) learns from two recorded
parcel segments. Each query contains 16 selected background/window tiles.
The SM83 compares it with 80 rows, keeps the first maximum match count
and then the first maximum of eight unsigned scores. The 1,280 key bytes,
16 column indices and 640 score bytes sum to 1,936. The forward pass
adds 277 bytes. The [linker](../tools/haunted_live/sm83.py) adds 367
bytes of scheduling and capture code, 37 initialized state bytes and
four 64-byte switchers. That makes **2,873 initialized SRAM bytes**.
The WRAM and HRAM copies bring the transmitted image to **2,912 bytes**.

## Memory map

All CPU address endpoints below are inclusive. A bank switch remaps the
entire `$A000–$BFFF` window.

| Bank | Red's occupied regions | Free before upload |
| --- | --- | ---: |
| 0 | `$A000–$A497` three sprite buffers, `$A598–$B857` Hall of Fame | 2,216 B |
| 1 | `$A598–$B523` main save including checksum | 4,212 B |
| 2 | `$A000–$BA52` six boxes and checksums | 1,453 B |
| 3 | `$A000–$BA52` six boxes and checksums | 1,453 B |

| Space | CPU range | Bytes | Contents |
| --- | --- | ---: | --- |
| SRAM 1 | `$A000–$A4FF` | 1,280 | 80 × 16 keys |
| SRAM 1 | `$A500–$A50F` | 16 | OBS_V2c column numbers |
| SRAM 1 | `$A510–$A51F` | 16 | Captured query |
| SRAM 1 | `$A520–$A52C` | 13 | Best + 1, winner, next, limit, action, eight logits |
| SRAM 1 | `$A52D–$A534` | 8 | Phase, delay, chord, physical mask, output, poll count, little-endian commit count |
| SRAM 1 | `$A540–$A547` | 8 | Game SP, scroll Y/X, window Y/X, background and window page |
| SRAM 1 | `$B524–$B7A3` | 640 | 80 × 8 scores |
| SRAM 1 | `$B800–$B914` | 277 | Reset, ten-row slice and readout |
| SRAM 1 | `$B915–$BA83` | 367 | Poll, scheduler, disarm, button table, stock DMA copy and capture |
| SRAM 1 | `$BD7E–$BD7F` | 2 | Sticky header error and current transfer bank |
| SRAM 1 | `$BD80–$BE07` | 136 | Streamed receiver |
| SRAM 1 | `$BE08–$BE44` | 61 | Twelve expected headers and an end marker |
| SRAM 1 | `$BE80–$BE9C`, `$BE9D–$BEA6` | 29 + 10 | Relay and DMA staging |
| SRAM 1 | `$BF80–$BFBF` | 64 | Private stack growing down from `$BFC0` |
| SRAM 0–3 | `$BFC0–$BFFF` | 4 × 64 | Identical 43-byte switcher, 20 padding bytes and one bank ID |
| WRAM | `$D163–$D2F6` | 404 | Prepared party, OT names and nicknames |
| WRAM | `$D31D–$D346` | 42 | Bag count, 20 item pairs and terminator |
| WRAM | `$DEE2–$DEFE` | 29 | Activated relay, leaving `$DEFF` untouched |
| HRAM | `$FF80–$FF89` | 10 | Red's DMA entry, then the armed entry |
| HRAM | `$FFF8–$FFF9` | 2 | Red's joypad byte and polling lock |

Counting all scratch, stack capacity, receiver and staging gives **3,183
reserved SRAM bytes** and **6,151 free**. The existing party and Bag
occupy game WRAM. There is no intermediate WRAM copy of the receiver.

### VBlank, DMA and inference

Red's VBlank handler calls `$FF80` at `$2051` with interrupts masked.
The stock ten bytes are `3E C3 E0 46 3E 28 3D 20 FD C9`. The replacement
`F5 C3 E2 DE E0 46 3C 20 FD C9` saves AF and jumps to the relay. The
relay loads A with `$C3` and calls `$FF84`. Execution stays in HRAM from
the write to `$FF46` through the 61-iteration wait (243 M-cycles before
RET). The DMA source is still `$C300`. STAT gates subsequent bus access.

The relay saves BC and reads `$BFFF` before enabling SRAM. A closed gate
reads `$FF`. The switcher reads the actual bank ID with SRAM enabled,
saves HL, selects bank 1 and switches to the private stack. Identical
code at the same address in every bank keeps instruction fetches valid
across both switches. It restores the game SP and original bank, then
returns the old gate value to the WRAM relay. The relay restores the
gate, BC and AF and returns to `$2054`. Blood checks register, SP, IE,
IME, ROM bank and SRAM state preservation. Separate tests start with
each of the eight bank/gate combinations.

The callback calls Red's ReadJoypad at `$015F` once per eligible VBlank.
It marks `$FFF9` with `$80` so Red skips its duplicate poll and respects
the game's SGB lock. The model reads the two PPU tile maps and LCDC,
SCX, SCY, WX and WY. After a 30-poll initial delay, phase 0 captures,
1–8 compare ten rows each, 9 scores, 10 commits, 10–17 hold, and
18–27 release. Any nonzero physical mask cancels the delay, the pending
calculation and the hold. SELECT is removed from the forwarded value.
The first neutral poll starts a fresh capture.

## The 8F tape

[The fixture builder and assembler](../tools/haunted_live/tas_load.py)
start with [the Mart snapshot](../states/rl_oak_parcel/after_mart.state).
At frame zero `$FF80` is stock, `$DEE2–$DEFF` is zero and the entire
battery matches the source. The test compares every snapshot byte outside
the party and Bag. An optional raw 32 KiB checksummed battery can supply
the SRAM instead. Upload destinations must be blank.

The party starts with `05 24 2E 22 18 02 FF 00 24 00 E9` at `$D163`.
The species are Pidgey, Parasect, Onix, Tentacool and Kangaskhan. They
use Red's base stats, types and first moves, level 100, full PP, all-15
DVs and 2,704 HP stat experience. Pidgey's current and maximum HP are
233. Its low HP byte `$E9` executes JP HL after the party bytes form
`$D322`. The sequence depends on the party order and HP.

The first two Bag slots hold one `8F` (`$5D`) and one Oak's Parcel
(`$46`). Slots 3–20 encode these 36 bytes as ID/quantity pairs.

```text
3E 0A 47 AF 67 6F 70 26 40 3C 77 21 7E BD 06 C7 CD AF
20 F0 F8 22 05 20 F7 C3 80 BD F3 02 71 3E 01 02 FB C9
```

The first 28 bytes enable SRAM (`$0A` to `$0000`), select bank 1
(`$01` to `$4000`), call DelayFrame (`$20AF`) once per byte, copy
`$FFF8` into `$BD7E–$BE44` and jump to `$BD80`. The last eight bytes
at `$D33E` are a bank writer. Under DI it selects the target bank via
`$40xx`, stores byte `xx` from C, reselects bank 1 and returns via EI.
Running those instructions in the Bag keeps the receiver mapped when
it resumes. The final return shares the last three bytes at `$D343`.

### Wire format and timing

One active-high mask per emulator tick, bits 0–7 in A, B, SELECT, START,
Right, Left, Up, Down order. This requires a raw TAS input path capable of
all 256 values. Frame ranges here are zero-based and inclusive. Durations
use 59.73 FPS.

| Frames | Input or effect |
| --- | --- |
| 0–124 | Start `08` at 27–29, Down `80` at 52–54, A `01` at 68–70, 102–104 and 124. All other frames neutral. |
| 125–323 | 199 bytes of scratch initialization, receiver and layout |
| 324–3,295 | Twelve records, 60 header bytes and 2,912 payload bytes |
| 3,296–3,297 | CRC high byte, then low byte. Model A sends `93 A6`. |
| 3,298 | Neutral. Check the result, activate on success, restore the mapper and return. |
| 3,299–3,315 | Neutral while the Bag redraws |
| 3,316–3,318 | B `02` to leave the Bag |
| 3,319–3,326 | Neutral for eight frames, shorter than the ten polls to commit |
| 3,327–3,329 | B `02` to leave Start |
| 3,330 onward | Neutral. The returned tape includes the first zero. |

Each record is `bank:u8, address:u16le, length:u16le, data[length]`.
The first six target bank 1 at `$A000, $A500, $A510, $B524, $B800,
$B915` with lengths 1,280, 16, 37, 640, 277 and 367. Four 64-byte
records target `$BFC0` in banks 0, 1, 2, 3. The last two target bank 1
at `$BE80` and `$BE9D` with lengths 29 and 10. The reader compares
every header against its fixed table and uses the table for addresses
and lengths. A bad header cannot redirect a write or shorten the stream.

CRC-16/CCITT-FALSE uses polynomial `$1021`, initial `$FFFF`, no reflection
and no final XOR. It covers every header and data byte in order. Reading
the big-endian trailer must leave a zero remainder. The initial receiver
and its table are trusted bootstrap bytes outside this CRC. A final
neutral DelayFrame clears any checksum buttons. Only a zero CRC and
clear header-error flag permit Red's CopyData (`$00B5`) under DI to
copy the relay first and the DMA handler last. Success and rejection
both restore enabled bank 0, the state at entry, and return to the Bag.

Seven rejection cases per CPU tested flips in the bank, address, length,
key, staged DMA or CRC, plus an invalid address with a recomputed CRC.
All retained stock DMA, zero relay, normal polling and the Bag cursor on
`8F`. Blood observed zero activation copies. A rejected transfer can leave
inactive data in the reserved SRAM. There is no rollback of those bytes.
Stop before the closing B presses to inspect the Bag.

The receiver and records take **3,173 frames (53.122 s)**. Activation
completes after **3,299 frames (55.232 s)**, exactly **57,917,244
M-cycles** from the fixture on each CPU. The complete tape through the
first neutral release takes **3,331 frames (55.768 s)**. Model A's tape
SHA-256 is `d81adb434a3b49e94dcd5916b9c6ac5535133f6578e94cc35d4d3cb9ac0e4c28`.

## Continuous replay results

Each row starts at the prepared Mart and ends on the first tick with
map 40, Oak's event bit set, lab script 3 and no parcel in the Bag.
Every run crossed maps 42, 1, 12, 0 and 40 in order. Each used one
emulator instance with no reload or host policy calls. Frame counts
include the uploads. M-cycles are whole-run CPU counter deltas divided
by four, including Red and all waits. Parity is per CPU against its own
captured screens.

| Trial | CPU | Frames | M-cycles | Policy polls | Wild battles | Matched / committed |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Save, standard tape | PyBoy | 10,209 | 179,201,181 | 6,896 | 0 | 245/245 |
| Save, standard tape | Blood | 10,293 | 180,675,895 | 6,980 | 0 | 248/248 |
| Wild, one extra initial zero | PyBoy | 11,396 | 200,025,116 | 8,072 | 1 | 287/287 |
| Wild, one extra initial zero | Blood | 13,908 | 244,096,014 | 10,564 | 3 | 376/376 |
| Save, Route 1 override | PyBoy | 12,748 | 223,745,858 | 9,414 | 2 | 333/333 |
| Save, Route 1 override | Blood | 13,990 | 245,535,275 | 10,646 | 3 | 377/377 |
| Save, disarm and update | PyBoy | 14,847 | 260,610,866 | 8,217 | 1 | A 2/2, B 289/289 |
| Save, disarm and update | Blood | 13,577 | 238,329,815 | 6,957 | 0 | A 2/2, B 244/244 |

The standard runs needed 6,878 and 6,962 further frames after the
3,331-frame tape. The wild runs used the unsaved Mart battery. One extra
initial zero shifts encounter timing without changing any payload byte.
The trajectories are deterministic examples. Other timings, encounters
or human interventions may change the outcome.

**Route 1 recovery.** Prepend one zero, play the tape, then wait 1,333
neutral frames. Starting at frame 4,665, send Right for 10 frames,
Right+SELECT for 10 and SELECT for 24. Red received 20 Right masks
then 24 zeros. The player moved from x=7 to x=9. No decision committed
during the diversion. Release at 4,709 captured a different screen and
both CPUs committed at 4,719. Delivery took another 8,039 PyBoy frames
or 9,281 Blood frames counting from release. The six B polls for closing
menus account for the difference between 44 diversion polls and 50 total
overrides.

**Live replacement.** After the standard tape and 40 zeros, hold
SELECT+B (`06`) for 16 polls and release both for 25 frames. Release at
3,387 restores all ten stock bytes and clears `$FFF9`. At 3,412 begin
the 3,315-frame repeat tape (55.500 s). Start remembers ITEM, so omit
Down and its 13 neutral frames. Model B activates at 6,694. Its score
table adds one to every Model A byte and sets zero-based row 6, column
5 to 75. Its CRC is `C0 A7`. Every committed score vector differed from
A's on the same query. Both CPUs chose Down where A's tie would select
Up and went on to deliver. The inactive relay may remain during disarm.

This demonstrates sequential replacement within one session. Regional
streaming would need suitable models and a usable `8F` setup at every
handoff. Losing HP, changing party order or removing Oak's Parcel from
slot 2 can invalidate this setup. The current update is performed in the
Mart before any of those changes.

**Memory integrity.** A separate Red Save-menu run produced the
3,980-byte main save. Its last byte was `$D6` and its sum including the
checksum was `$FF` modulo 256. The save, Hall of Fame, PC boxes and
their checksums stayed byte-identical. The exact activation test checks
all ten SRAM segments, the relay and DMA before the first callback.
The standard saved delivery checks **all 23,434 occupied bytes**, including
the sprite buffers. Red reuses the 1,176 sprite bytes during battles, so
battle runs check the other 22,258 occupied bytes and permit sprite
changes. The verifier also rejects changes outside the declared upload
and runtime scratch regions.

### Timing and observation

[The harness](../tools/haunted_live/harness.py) gives PyBoy button events
and passes the identical raw masks to a temporary Blood SM83 build.
Neither runner evaluates the policy. The tests disable host inference
during replay. Afterward the verifier rebuilds each query from both PPU
maps and display registers, compares the winning row, match count,
eight scores, action and commit counter, and checks the actual joypad
byte at every eligible poll.

[Blood's read-only probe](../tools/haunted_live/monitor.blood) observed
`$D163 → $D322 → $BD80`, the original item stack depth and mapper on
return, and all 39 activation bytes copied with IME clear. Two uploads
copied 78. The peak receiver interval was **567 M-cycles** from a
DelayFrame RET through the next CALL or final item RET, excluding the
frame wait. The rejection peaks were 230–244. The maximum armed callback
was **3,451 M-cycles**, including DMA and waits. The largest complete
VBlank from vector entry through RETI was **13,324** against **17,556**
per frame. The activation-only replay peaked at 7,134 for VBlank.

An isolated PyBoy SM83 bus test measured 742 queries. Reset took 13
M-cycles, each ten-row slice 1,856–1,901, and the head 105–117. The
kernel totaled **14,975–15,050 M-cycles** spread across ten polls.
Those kernel counts exclude capture, DMA and Red's own code.
