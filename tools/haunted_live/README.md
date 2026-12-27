# Retail Red runtime

[Phase 3B-2](KANTO.md) covers the genuine starter handoff, resident 4 KiB
section receiver, trainer and continuous Blood replay through the Hall of Fame.

## Phase 2 parcel runtime

Phase 2B starts in Viridian Mart with a prepared party and Bag. From the
first tick, a prerecorded **one-byte-per-frame controller tape** opens ITEM,
uses `8F`, sends the loader and 2,912-byte policy image, and closes both
menus. Release all buttons to let the Game Boy deliver Oak's Parcel.
The ROM stays read-only. The runners never write a battery file.

See [the memory map, wire format and measurements](../../blood/HAUNTED_LIVE.md)
and [the tests](../../tests/test_haunted_live.py). Run from the repository
root with a local US Red cartridge, PyBoy and Blood 0.0.21 available.

```sh
sha256sum red.gb
GBXCULE_SKIP_WARP_WARMUP=1 uv run --frozen pytest -q tests/test_haunted_live.py
GBXCULE_SKIP_WARP_WARMUP=1 uv run --frozen pytest -q -s tests/test_haunted_live.py -k 8f
```

## Replay the same tape on both CPUs

```sh
uv run --frozen python - <<'PY'
from pathlib import Path
from tempfile import TemporaryDirectory
from tools.haunted_live import harness, model, sm83, tas_load

net = model.train()
image = sm83.build(net)
state = tas_load.prepare(harness.MART.read_bytes())
upload = tas_load.build_tas_tape(image)
tape = upload + bytes(15000)
print(len(upload), "frames through menu exit")
with TemporaryDirectory() as tmp:
    runner = harness.build_blood(Path(tmp))
    for run in (harness.pyboy, lambda s, t: harness.blood(s, t, runner)):
        trace = run(state, tape)
        report, = tas_load.verify(state, trace, net)
        print(len(trace.frames), trace.elapsed_m, report, trace.timing)
        assert report.delivered
PY
```

The first 3,331 masks include a neutral release. Keep supplying zeros
afterward. Bits 0 through 7 mean A, B, SELECT, START, Right, Left, Up, Down.
All eight bits must survive the input path, including opposite directions.
To export the masks, write `Path("target/parcel.pad").write_bytes(tape)`.
The tape assumes the exact prepared state and menu cursor.

`prepare(mart)` changes only the party and Bag in a copy of the v15
snapshot. Use `prepare(harness.with_retail_save(mart))` for a checksummed
save made by Red in a separate session, or `prepare(mart, save=raw_sav)`
for an intact 32 KiB battery with empty upload regions. The live game
still resumes at the Mart. The trained network, receiver, WRAM relay and
HRAM patch are absent at frame zero. The setup assumes access to `8F`
and the required party. It does not obtain them through normal play.

## Control and verification

Any physical input cancels a pending decision and any held output. SELECT
is stripped when forwarding buttons to Red. Release all buttons to capture
again. **Hold SELECT+B for 16 polls, then release both together to disarm.**
This restores the stock DMA code and clears the polling gate. The inactive
SRAM and relay bytes remain. For a second transfer while still in the Mart,
use `build_tas_tape(second_image, repeat=True)` after disarming. Start now
remembers ITEM. The update test gives the exact timing and verifies both
models in one uninterrupted run.

`tas_load.verify(state, trace, net, *updates)` runs **after** emulation and
returns one report per activation. Each report starts with the VBlank after
activation, so the two three-frame B presses count as six overrides. Use
`len(trace.frames)` for the complete run including all uploads. The verifier
checks the raw stream, memory, captured PPU tiles, every NumPy decision and
each published joypad value. The Blood runner builds an isolated copy of
the CPU with read-only timing probes and raw controller support. Inventory,
map position and event flags serve only for observation and stopping.

## Phase 2A baseline

For the older direct-image experiment use
`state = harness.install(harness.MART.read_bytes(), image)` followed by
`harness.verify(net, state, harness.pyboy(state, bytes(14500)))`.
That fixture editor writes the sparse image into a copy of the snapshot.
Phase 2B uses the same `sm83.build` output through the controller.
