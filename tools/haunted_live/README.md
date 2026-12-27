# Retail Red parcel runtime

Phase 2A installs a sparse memory image into a **copy** of the v15 post-Mart
emulator state. The ROM stays read-only. No battery file is written. The
controller transfer is a separate phase.

Run from the repository root with the local US Red cartridge, PyBoy and Blood
0.0.21 available.

```sh
GBXCULE_SKIP_WARP_WARMUP=1 uv run --frozen pytest -q tests/test_haunted_live.py
GBXCULE_SKIP_WARP_WARMUP=1 uv run --frozen pytest -q -s tests/test_haunted_live.py -k live_delivery
```

## Image and control

`sm83.build(model.train())` returns an image. Each entry in `image.sram` has
a bank number, a CPU address and data. Write only those segments, then the
29-byte `image.relay` at `$DEE2`, then the 10-byte `image.dma` at `$FF80`.
The fixture editor is isolated in `harness.install`. The 2,873 initialized
SRAM bytes include 1,936 weights, 277 kernel bytes, 367 scheduler and
capture bytes, 37 initial state bytes and four 64-byte switchers. The
private stack grows down from `$BFC0` in bank 1.

Red's VBlank handler calls `$FF80` with interrupts already masked. The relay
calls back into HRAM to start OAM DMA, waits 243 machine cycles there and
uses STAT for bus timing. Reading the last byte of the active bank before
and after enabling SRAM distinguishes a closed gate from bank IDs 0–3.
The switcher restores the bank before the relay restores the gate.

The callback calls Red's own ReadJoypad once per eligible VBlank and marks
the poll complete via `hDisableJoypadPolling` (`$80`). It leaves the game's
SGB polling lock alone. Every physical mask cancels the held action and any
incomplete inference. SELECT is removed from the forwarded mask. Releasing
all buttons starts a fresh capture. **To disarm, hold SELECT+B for 16 polls
and release both together.** The callback restores the stock ten bytes and
clears the polling gate. The inactive SRAM and WRAM bytes remain in place.

After 30 initial polls the schedule repeats every 28 polls. Phase 0 records
16 tiles, phases 1–8 each compare ten prototypes, phase 9 computes the eight
scores, phases 10–17 press the selected button, and the rest are neutral.
The model sees only the two PPU tile maps and LCDC, SCX, SCY, WX and WY.

## Replaying a physical input tape

Both runners accept one active-high byte per frame in A, B, SELECT, START,
Right, Left, Up, Down bit order. A zero tape is autonomous. Verification
runs after emulation using independently recorded display snapshots,
telemetry and the game's actual joypad byte. Game position, battle flags,
inventory and story state are used only for scoring and stopping.

```python
from pathlib import Path
from tempfile import TemporaryDirectory
from tools.haunted_live import harness, model, sm83

net = model.train()
state = harness.install(harness.MART.read_bytes(), sm83.build(net))
tape = bytes(14500)
print(harness.verify(net, state, harness.pyboy(state, tape)))
with TemporaryDirectory() as tmp:
    runner = harness.build_blood(Path(tmp))
    trace = harness.blood(state, tape, runner)
    print(harness.verify(net, state, trace), trace.timing)
```

The tracked Mart fixture has no battery save. The tests also replay both tapes
with a checksummed save produced by Red's Save menu in a separate session.
The Blood build adapts its input codec for raw masks and observes CPU state in
a temporary copy of the core. Callback timing includes DMA and waits. IRQ
timing runs from the VBlank vector through RETI. These are deterministic
emulator trials, with no claim of success for arbitrary battle RNG or detours.
