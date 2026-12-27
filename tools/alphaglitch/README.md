# AlphaGlitch Phase 1

The dedicated CUDA library targets DMG Pokémon Red with MBC3, 32 KiB of
battery RAM, no RTC and sound emulation off. It runs the 256-byte DMG boot
ROM shipped with the local PyBoy 2.6.1 package. Supply the audited file
`red.gb` at the repository root. No save state, ROM data or battery file is
part of this package.

## Reproduce from the repository root

```sh
blood/build_tas.sh
CUDA_VISIBLE_DEVICES='' uv run --no-sync python tools/alphaglitch/verify_pyboy.py \
  --write-script /tmp/alpha.json --output /tmp/alpha-report.json \
  --screenshots-dir /tmp/alpha-screens
CUDA_VISIBLE_DEVICES='' uv run --no-sync python tools/alphaglitch/verify_pyboy.py /tmp/alpha.json
flock /tmp/t3-gb10-gpu.lock timeout 15s uv run --no-sync python tools/alphaglitch/test_parity.py --suite unit
flock /tmp/t3-gb10-gpu.lock timeout 26s uv run --no-sync python tools/alphaglitch/test_parity.py --suite parity
flock /tmp/t3-gb10-gpu.lock timeout 19s uv run --no-sync python tools/alphaglitch/test_parity.py --suite benchmark
```

On the shared GB10, run the suites separately to release the lock between
bursts. The build uses CUDA 13, C++17, `-O3 -arch=sm_121 --shared -Xcompiler -fPIC`.
The shared object lives beside `gbxcule_tas.cu` and is ignored by Git.

## Input and reset semantics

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

## Timing and telemetry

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

## Verification scope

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
