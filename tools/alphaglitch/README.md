# AlphaGlitch

The dedicated CUDA library targets DMG Pokémon Red with MBC3, 32 KiB of
battery RAM, no RTC and sound emulation off. It runs the 256-byte DMG boot
ROM shipped with the local PyBoy 2.6.1 package. Supply the audited `red.gb`
at the repository root. The repository contains button movies, reports and
PyBoy screenshots. All replays start at boot frame zero with empty SRAM.

## Phase 3 result

The fastest verified movie enters the Hall at **5,279 ticks**, needs its
last button at **6,654** and finishes at **12,743**. Timings use the same
59.7275 ticks/s convention as Phase 2. LCD transitions can shorten a tick.

| Event | Phase 2 | Phase 3 | Ticks saved |
| --- | ---: | ---: | ---: |
| Interrupt the save | 3,345 | 3,324 | 21 |
| Reloaded bedroom at full contrast | 4,174 | 4,152 | 22 |
| First floor | 4,289 | 4,267 | 22 |
| START menu active | 4,540 | 4,480 | 60 |
| Bag swap sets last map | 5,246 | 5,190 | 56 |
| Hall map | 5,299 | 5,279 | 20 |
| Hall flag at D5A2 | 6,164 | 6,141 | 23 |
| Last non-neutral input in the movie | 7,295 | 6,654 | 641 |
| First of 15 credits entries | 7,191 | 7,168 | 23 |
| THE END at full contrast | 12,745 | 12,722 | 23 |
| Final SRAM checksum changes | 12,762 | 12,739 | 23 |
| Finish, 16 ticks after the Hall script resets | 12,766 | 12,743 | 23 |

The shortest save prefix (3,291 ticks) starts farther from the stairs.
Saving at (5, 6) takes 33 more ticks and reaches 1F two ticks sooner.
The winner swaps party slots 6 ↔ 10 and 10 ↔ 11, then bag slots 30 ↔ 36.
The player opens START at x=6. This moves part of the walk to after
the menu and costs two ticks overall from 1F to the Hall versus Phase 2.
Oak's flag comes three ticks sooner relative to Hall entry.

`optimize_speedrun.py` uses 32,768 lanes and seed 3703. This guided
search tests the six Phase 2 families, both bag selection orders, UP at
the top of the list, button timing and door approaches. Two generations
mutate menu durations and Oak inputs. On the winning path the GPU tested
every cutoff from Hall entry through the last B press. Only the full
prefix reached credits by tick 7,168. A separate PyBoy run omitting just
that press stayed at zero credits through 12,743. This establishes a
cutoff for this movie. Global optimality remains open.

### Unguided exploration

Both experiments begin in a bedroom. The clean prefix uses 3,153 ticks
through bedroom initialization and 40 neutral ticks. The second prefix
interrupts SAVE at tick 3,291 and uses 855 ticks of A/neutral to Continue.
After initialization both use the same random joypad generator with
80-tick branches, no resets, no destination and no menu sequences.
MAP-Elites retains the shortest observed path per map, x, y, party count,
bag count, badges, Hall flag and WRAM hash. Parent sampling balances
maps and cells before drawing additional hashes from the same cell.

Both runs reached five map IDs (00, 25, 26, 27, 28 hex), 426 distinct
(map, x, y) endpoints, zero badges and no Hall flag. The GPU time limit
allowed 19 clean and 18 rebooted generations. At 18 generations each
(589,824 trajectories), the archives held 390,279 and 402,914 cells.
The hash distinguishes menu and timing changes. A cell count measures
the diversity of sampled states, including those changes.
PyBoy verified a rare endpoint for every observed combination of map,
party, bag, badges and Hall flag, 19 cold boots in all.

### Replay and verification

Files below are relative to `target/alphaglitch/`. The winning script is
`hof_route_best.json`. The CPU report is `hof_pyboy.json`, with PNGs in
`best_screens/` and a silent, accelerated replay in `best_speedrun.gif`.
`phase3_summary.json` provides segment timings, GPU work by stage,
checksums and the hashes of every full 64 KiB bus and 32 KiB SRAM
comparison. `unguided_qd_summary.json` contains the coverage, compressed
boot inputs, suffixes and independent verification results.

```sh
# CPU only, from the repository root
CUDA_VISIBLE_DEVICES='' uv run --no-sync python tools/alphaglitch/verify_pyboy.py \
  target/alphaglitch/hof_route_best.json --output /tmp/alpha3-report.json
tools/alphaglitch/run_phase3.sh gif

# Shared GPU. Build once if the library is absent.
tools/alphaglitch/run_phase3.sh build
tools/alphaglitch/run_phase3.sh verify
tools/alphaglitch/run_phase3.sh tests
tools/alphaglitch/run_phase3.sh search
```

`verify` uses the published movies without a search cache. `search`
resumes from completed files in `search/phase3/` and republishes after
parity. Every CUDA command in the launcher takes the shared lock,
times out after 44 seconds with a one-second kill grace period and
releases the device for at least two seconds. Run PyBoy outside the
lock with CUDA hidden. The work totals count each completed checkpoint
once, including discarded proposals, with prefix reconstruction separate.

## Phase 2 result

The fastest verified movie lasts **12,766 ticks** (213.737391 seconds at
59.7275 fps). The first boot runs 3,345 ticks and the second runs 9,421.
One power cycle interrupts a save. Red then walks from the bedroom (0x26)
to the first floor (0x25) and enters the Hall of Fame (0x76) through the
front door. The game never loads the outdoor Pallet Town map. PyBoy observed
zero battle frames after Continue and zero badges at the end.

| Cumulative tick | Observed event |
| ---: | --- |
| 3,345 | Power cut after 234,441,192 T-cycles |
| 4,289 | First floor |
| 4,634 and 4,703 | Party switches 5 ↔ 10 and 10 ↔ 11 |
| 5,246 | Bag switch 30 ↔ 36, copying trainer ID high byte 0x76 to wLastMap |
| 5,299 | Hall of Fame map loads |
| 6,164 | Oak's Hall script sets the Hall flag |
| 7,191 | First credits entry |
| 12,629 | Fifteenth credits entry |
| 12,745 | THE END at full contrast |
| 12,766 | Closing save complete after 660,951,596 T-cycles on boot 1 |

Slots are one-based. The separate fastest opening reached a usable expanded
party in 3,297 + 828 ticks, saving 1,040 ticks against the 5,165-tick
control. The full movie uses a different opening to obtain trainer ID
0x76DB and save at (5, 6). The first party switch expands the bag and sets
152 Pokédex owned bits. The second clears those bits while leaving the bag
expanded. The bag switch trades the byte at 0xD359 (trainer ID high) with
0xD365 (last map). Both exit destinations stay 0xFF, so the house door
looks up the new last map. The summary records these bytes before and after
each change. These are the fastest results of this seeded,
goal-directed search. Global optimality and historical novelty are open.

### Reproduce from the repository root

Replay the single winner with the independent CPU verifier. This needs the
ROM and PyBoy 2.6.1. It works without the CUDA library or a search cache.

```sh
CUDA_VISIBLE_DEVICES='' uv run --no-sync python tools/alphaglitch/verify_pyboy.py \
  target/alphaglitch/routes/phase2_best.json --output /tmp/alpha-report.json \
  --screenshots-dir /tmp/alpha-screens
CUDA_VISIBLE_DEVICES='' uv run --no-sync python -m pytest -q tools/alphaglitch/test_search.py
```

The following commands target the shared GB10. Each starts by building the
library using CUDA 13, C++17 and `-O3 -arch=sm_121 --shared -Xcompiler -fPIC`.
The launcher applies `flock /tmp/t3-gb10-gpu.lock timeout -k 2s 54s` to
each build or CUDA process, releases the lock and sleeps two seconds.
PyBoy runs separately with `CUDA_VISIBLE_DEVICES=''`.

```sh
# Check all published traces and frame-accessible cuts without a new search.
tools/alphaglitch/run_phase2.sh verify

# Regenerate the Phase 1 CPU fixtures, then run unit, parity and benchmark suites.
tools/alphaglitch/run_phase2.sh tests

# Recompute the opening, SAVE atlas, archive, movies, parity and reports.
tools/alphaglitch/run_phase2.sh search
```

All outputs live under `target/alphaglitch/`. The `search` command replaces
the reports. Stage checkpoints live in the ignored `search/` subdirectory.
Each GPU stage reconstructs its starting states by playing ancestor inputs.
To resume, run the remaining stage commands in the launcher with the same
lock, timeout and sleep. A single stage can be repeated after a timeout.

* `routes/phase2_best.json` and `routes/route-01.json` through `route-05.json`
  are the fastest observed representatives of six ordered swap sequences.
* `route_archive.json` stores all 155 winning traces as parent indices and
  shared action lists. Hold neutral after the last action through the
  recorded endpoint. `verify_routes.py recheck` reconstructs all scripts and
  milestone labels under `search/proof/` and checks their SHA-256 digests.
* `routes/phase2_pyboy.json` and `hof_screens/` contain the best run's measurements
  and screenshots. `discovery_summary.json` records branch counts, GPU work,
  observation counts, both SRAM hashes and exact route timings.
* `opening_best.json` is the standalone fastest opening. `save_atlas.json`
  stores the variants, intervals and post-reboot observations.

### Search and verification scope

`sweep_save_atlas.py` uses 16,384 lanes (seed 2701). It searches title
clearing, options, text, preset names, movement, SAVE and Continue timing.
An extra START probe tests whether the overworld accepts input. The opening
movie ends before this probe. The atlas covers 108 concrete prefixes,
combining two player names, two rival names, three positions, three text
speeds and three trainer ID classes (high byte 0x76, low byte 0x76 or
control). The first 36 diverse prefixes supply the route search.

Each prefix stores its raw mask bytes as zlib + base64. Hold A for the next
170 ticks. A separate CUDA kernel records every SRAM store at retirement and
every tick boundary. Between changed stores the entire battery is identical.
The main save passes when the sum of bytes 0x2598 through 0x3523 inclusive is
255 modulo 256. Each valid interval lists inclusive T-cycle bounds, any
inclusive tick bounds, battery SHA-256 and a state index. Gaps within each
variant's bounds fail the checksum. The sweep exhausts those bounds for the
retained prefixes, covering 1,289,312,892 integer cut times.

Each distinct interval gets a real reset followed by 850 ticks of alternating
A and neutral. State IDs describe the recorded fields and WRAM hash. PyBoy
checked the first tick in each of the 217 frame-accessible intervals. Of
these, 109 yielded party count 255 and 108 yielded zero. The other 1,653
intervals are CUDA-only sub-frame measurements. Some contain uninitialized
0xFF flags. Those flags alone cannot establish Hall completion.

`discover_hof.py` uses 32,768 lanes (seed 7302) and a 4,096-slot pool.
It ranks trajectories by cumulative ticks, keeps the cheapest observed
arrival per retained cell and selects diverse parents for the next beam.
Cells include raw coordinates, menu and list state, party, bag, PC regions,
event flags, warp data and WRAM hash. The search uses knowledge of the warp
table, inventory layout, trainer ID and Hall script. It samples party
switches, scrolling, SELECT swaps, tosses, waits and door approaches, then
crosses successful prefixes and mutates button durations. This is a guided
experiment. Every winning trajectory uses only joypad inputs and one reset.

`verify_routes.py` replays every retained credits trajectory through
`verify_pyboy.py`. The credits byte also serves as a menu and party index,
so verification requires Oak's script, increments 1 through 15 in order and
both rows of THE END tiles at full contrast. Playback continues 16 ticks
after the Hall script resets to include the closing save. A separate CUDA
replay compares registers, T-cycles and all 65,536 bus bytes at each of
33 milestones per winner and all 32,768 SRAM bytes at each boot endpoint.
The temporary CPU evidence files are used only for comparison.

## Phase 1 engine

### Input and reset semantics

A script can be a JSON list such as
`[[70,700],{"mask":0,"frames":15},{"power_cycle":true},[1,4]]`.
Without explicit milestones, the verifier records each run endpoint. The
exported control movie also demonstrates the optional `events` and
`milestones` object. Milestone keys count ticks across all boots. The
reported frame and cycle counters restart at every power cycle. The
verifier opens the ROM and SRAM as in-memory streams, never loads an
emulator state and never writes to the emulated bus.

Bits 0 through 7 are A, B, Select, Start, Right, Left, Up, Down. Hold
`0x46` for Up+B+Select and `0x0f` for a software reset. P14/P15 select the
active-low direction and button rows. The high nibble follows PyBoy 2.6.1
readback. When software selects both rows at once, CUDA combines the pressed
lines. PyBoy leaves the low nibble high in this case. Red polls each row
separately on the tested routes.

```python
import numpy as np
from tools.alphaglitch.engine import Engine

with Engine(4096, pool_size=4096) as gpu:
    gpu.step_frames(0x46, 700)
    gpu.snapshot_to_pool([0], [10])
    gpu.fork(np.full(gpu.count, 10, np.uint32))
    gpu.step_frames(np.zeros((15, gpu.count), np.uint8))
    gpu.step_cycles(0x80, 32)
    print(gpu.telemetry()[["frame", "cycles", "pc", "cur_map", "wram_hash"]])
    gpu.restore_from_pool([10], [1])
    gpu.power_cycle([1])
```

Execute GPU examples under the same lock. All calls synchronize before
returning. Index arrays use zero-based IDs. Resets also take boolean masks
or no argument for all environments. Cold reset clears SRAM unless supplied
one 32 KiB image or a matrix with one image per selected ID. Power cycling
preserves each selected battery independently. The pool survives both resets.
A fork reads one occupied slot per active environment and copies full
machine images in a single kernel. Repeated sources are valid. Destinations
must be unique.

### Timing and telemetry

Frame zero starts at PC and SP zero, before the PyBoy boot ROM runs. A
frame is one PyBoy tick. VBlank requests an interrupt at LY 144. The
normal tick completes when LY wraps from 153 to 0, finishing the current
instruction first. LCD disable starts the off clock at the register write.
LCD enable starts the new clock at retirement. Both transitions finish a
tick early. Cycle stepping accepts integer DMG T-cycles and preserves
unretired operations across calls and forks. A battery store becomes
visible at instruction retirement. This sub-instruction convention is
tested by splitting writes and comparing complete machine images.
PyBoy only supplies an independent reference at tick boundaries here.

Telemetry tracks PC regions and retired non-ROM instructions since boot,
excluding the normal DMA stub at FF80–FF8A. A faulting PC sets its region
and first-visit fields without retiring. The first non-ROM frame is the
number of completed ticks at entry. Stack extrema start with the first
retired instruction. A trap freezes the lane until reset or restore. The
GPU reads the named gameplay fields on demand, counts event bits from
D747 through D886 inclusive and computes FNV-1a-64 over CC00–CC3F followed
by D000–D886. The WRAM hash is a search feature. Use the complete machine
image for bit-exact comparisons.

### Verification scope

The control test checks PC, SP, AF, BC, DE, HL, cycles and 12 game fields
on every one of 5,165 ticks and at both frame-zero states. It compares the
complete 64 KiB bus at 18 milestones, including VRAM, OAM and LCD registers.
CUDA is headless. The PNGs come from PyBoy. Both SRAM images must also
match byte for byte. Three 96-frame branches from the reloaded bedroom
check movement, soft reset and the menu against fresh cold-boot replays.

| Boot | Frame | T-cycles | PC | Observation |
| --- | ---: | ---: | --- | --- |
| 0 | 600 | 41,892,912 | 28D4 | Title |
| 0 | 1,700 | 118,944,836 | 28CE | Oak intro |
| 0 | 3,970 | 278,331,220 | 4B25 | Bedroom, map 26 hex, (3, 6), party 0 |
| 0 | 4,265 | 299,047,300 | 4B21 | Power cut, SRAM party 255 |
| 1 | 900 | 62,984,968 | 4B25 | Bedroom, map 26 hex, (3, 6), party 255 |

The benchmark recreates the post-cut boot from the independently collected
battery image, plays the 900 input frames, then restores from a 4,096-slot
archive before each timed run. Mixed inputs choose independently per lane
from no input, A, B, Start and the four directions every eight frames.
Reported FPS is aggregate emulated frames divided by the median of three
32-frame runs, including upload and synchronization. Fork time is measured
separately. Device bytes include ROM, boot image, active machines, pool,
index buffers and current scratch capacity. They exclude the CUDA context,
driver overhead and Python host memory.

One GB10 run with the default seed produced 77 distinct WRAM hashes for
each mixed batch. Each active or archived machine occupied 49,872 bytes.

| Environments | Mixed FPS | Idle FPS | Fork ms | Device MiB |
| ---: | ---: | ---: | ---: | ---: |
| 4,096 | 1,082,434 | 4,176,136 | 2.13 | 390.94 |
| 16,384 | 3,659,663 | 13,984,752 | 8.24 | 976.31 |
| 32,768 | 5,543,384 | 20,625,598 | 16.92 | 1,756.81 |
