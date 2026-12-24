# Haunted Red from a blank cartridge

The [trained weights](../tests/fixtures/haunted_coldboot/manifest.json) play from power-on through Oak’s Parcel and the Pokédex. The old Parcel policy learned from a lab state, so it could choose Option at the first menu and stay there. This checkpoint sees the intro, both naming screens, the starter selection, rival fight and both directions of the delivery route during training.

## Build and play

Use a clean local US Red dump with SHA-256 `5ca7ba01642a3b27b0cc0b5349b52792795b62d3ed977e98a09390659af96b7b`. From the repository root, run

```sh
uv sync --frozen
uv run python tools/compile_haunted_rom.py \
  --checkpoint tests/fixtures/haunted_coldboot \
  --seed 2 --capture-frame 20 --sampling-scale 0.17 \
  --out target/haunted_coldboot_red.gb
```

Open the new `.gb` from power-on with a fresh battery file and automatic resume disabled. Keep the original game's saves separate. Let go of all buttons to give control to the ghost. The first action is published after the game starts polling the controller and the first inference completes. Physical input wins immediately at a poll. **Hold `SELECT` at any time to pause the haunting completely for full human takeover** (`SELECT` itself is stripped from `hJoyInput` so you can freely pause, walk, or open menus without triggering item-swap side effects; releasing `SELECT` hands control back to the ghost with the sabotage bit set). During the eight recorded takeovers, the first new decision after release took 8–10 polls.

The build writes an 8 MiB MBC5 image and BPS and IPS patches. Share only the patches. The verifier checks both cartridge checksums, the BPS CRCs and byte identity after applying each patch to the clean source.

| Output | SHA-256 |
|---|---|
| Checkpoint manifest | `1a26bb126d8344c0f9a54e80fe4de475d95f07dc53c15ee12462209a877b9e89` |
| ROM | `4a94dcf1f1b2a4d7b74ad6a2807e2dd65efdcbbcb464eaa49c80e4d8937a8349` |
| BPS | `770efa2af0e30755033f854cdfbd1eb4dc4ec11c89d820074be78f660d3a39e9` |
| IPS | `9904ea344f7b3cc5297106657e35a95c7267b50447233f4915a006bdd52b2937` |

## What runs on the cartridge

- Header `1B 08 04` selects MBC5 with 128 KiB of battery RAM. Red owns SRAM banks 0–3. Bank 4 holds the driver stack, state and scratch. The policy occupies 21 additional ROM banks.
- The boot trampoline at `$00D9` invalidates any retained continuation and restores the initial RAM bank before jumping to Red. Blood’s MBC5 bootstrap sets a DMG stack, unmaps the boot overlay through `$FF50` and enters at `$0100`. The older short bootstrap left the trampoline hidden.
- The `ReadJoypad` hook at `$0192` keeps raw input priority. The `DelayFrame` hook at `$20AF` returns without a VBlank wait if LCDC.7 is clear. Both paths reselect the game bank. An uninitialized `$FFB8` maps to ROM bank 1 as on the original MBC3, while the mirror itself stays zero.
- [OBS_V2c](HAUNTED_SCALING.md) replaces 20 redundant tile samples with HUD, battle and cursor tiles. Existing OBS_V1 manifests retain their layout. The encoder uses composed VRAM tiles, OAM and previous action. The capture also provides the PPU flags and takeover bit. No game WRAM value enters inference.
- One 120-channel MT4 network selects one of three 160-unit ternary experts. Two slow recurrent cells retain visual cues from the starter portrait border and shop counter. The encoder and router implement these two gates with fixed sparse weights. The remaining recurrent cells are zero. Training learns the scalar embeddings, expert projections and per-row scales. There is no route, timer script or action list in the ROM policy.

## Reproduce the evidence

Build the [Blood CLI](README.md#build-and-run) at `target/gbxcule`. The matrix runs on CPU. Rendering requires FFmpeg with libx264, FFprobe and either Ubuntu or DejaVu fonts.

```sh
uv run python -m tools.haunted_coldboot.verify --matrix
uv run python -m tools.haunted_coldboot.render
uv run python -m tools.haunted_coldboot.stress
GBXCULE_SKIP_WARP_WARMUP=1 uv run pytest -q tests/test_haunted_cartridge.py \
  tests/test_haunted_coldboot.py tests/test_cartridge.py
```

[Verification](../tools/haunted_coldboot/verify.py) starts a new emulator for every run. PyBoy reads an anonymous ROM buffer. Blood starts without a state. Both prefill all 16 banks with zeros, `FF` or the same seeded pseudorandom bytes. For one case, use `--backend pyboy --fill ff --sabotage --record` in place of `--matrix`.

The host prepares all inputs before starting. In the clean run every byte is NOOP. In the other run a script sends ordinary controller events, simulating a person at the controls. The eight bursts target Options, the bedroom, Pallet, the starter table, the wrong door back into the lab, Route 1, the Mart and the return trip. Their timings were selected from pilot runs and differ by emulator. No action depends on live game state. The cartridge presses B to leave Options.

After play, [the checker](../src/gbxcule/rl/haunted_verify.py) recomputes every decision from the recorded input and its own previous state. It checks the logits, chosen expert, RNG state, action, JOYP mask and all recurrent bytes, including frozen state across interruptions. PyBoy separately compares captures against the source PPU data. It compares WRAM, VRAM, OAM, preserved registers, stack pointer and bank mirror at driver entry and restoration. The external scorer requires the bedroom–house–Pallet–lab sequence, a level gain from the rival, the outbound and return routes, item `46` in an occupied bag slot with `D74E = 02`, then its removal, `D74E = 03` and the Pokédex flag in the lab.

### Results

Each row repeated with all three SRAM fills. Each group had identical decision digests. All 12 runs passed, with 13,119 of 13,119 decisions matching the reference. Frames count from power-on through flag confirmation, inclusive.

| Emulator and input | Frames | Decisions | Override frames | Wild encounters | Active M-cycles, mean | Full M-cycles, mean / peak |
|---|---:|---:|---:|---:|---:|---:|
| PyBoy 2.6.1, clean | 30,833 | 1,095 | 0 | 4 | 81,468 | 94,493 / 103,459 |
| PyBoy 2.6.1, eight bursts | 32,905 | 1,147 | 631 | 4 | 81,586 | 94,621 / 103,484 |
| Blood CPU SM83, clean | 27,988 | 991 | 0 | 1 | ~81,054 | — |
| Blood CPU SM83, eight bursts | 32,682 | 1,140 | 623 | 4 | ~81,525 | — |

The PyBoy timings use the cycle counter divided by four, including driver scheduling and bank restoration in the full measurement. Blood reports a DIV-based active-work estimate. The recorded PyBoy run checked 1,151 PPU captures and 53,933 driver restorations with no observed corruption. Its three expert counts were 293, 543 and 311.

Clean smoke tests on SameBoy 1.0.2 DMG-B, mGBA 0.10.2 and Gambatte also reached `D74E = 03` in the lab with a level-six starter, for both zero and FF fills. These checks used the emulator cores. BGB, the OpenEmu and Delta applications, and physical EverDrive hardware remain untested.

The separate [timing stress test](../tools/haunted_coldboot/stress.py) shifts each burst independently by up to 12 frames, using 32 deterministic schedules on PyBoy with FF SRAM. All registered eight takeovers. 28 delivered within 38,000 frames, 29 within 100,000, and 26 both won the rival fight and delivered. Three runs kept making decisions without advancing. Two cycled through party screens and one pressed A north of the Mart. Arbitrary human inputs can still strand this policy.

### Evidence files

- `target/haunted_coldboot/metrics.json` combines the 12 reports. `proof/` beneath that directory holds per-case JSON, fixed input bytes and compressed NumPy telemetry and button arrays. `stress.json` records every shifted schedule.
- `target/haunted_coldboot_sabotage.mp4` uses the actual PyBoy FF takeover run. Every second emulated frame starting at zero is displayed at 30 fps with 4× nearest-neighbor scaling. The last confirmed frame stays on screen for two additional seconds. The banner shows the injected button or last committed ghost action. The HUD uses the latest completed expert and full cycle count. Intro and dialogue captions are annotations for this recording.
- `target/haunted_coldboot_sabotage.ffprobe.json` records 16,513 decoded H.264 frames at 640×800, 30 fps, yuv420p. `target/haunted_coldboot_milestones/` holds 20 PNGs. The delivery dialogue appears before the game updates the final flags.

## Retrain on CPU

```sh
uv run python -m tools.haunted_coldboot.collect --episodes 96 --jobs 8
uv run python -m tools.haunted_coldboot.train
diff -r tests/fixtures/haunted_coldboot target/haunted_coldboot/checkpoint
```

The [collector](../tools/haunted_coldboot/collect.py) begins each demonstration at frame zero of unmodified Red. A training-only teacher uses game state to label actions and schedule disturbances. Each stored example contains only a 138-byte screen observation and a target button. Sticky actions have probability 0.15. There were 17,528 sticky draws in 117,730 teacher steps, plus 2,817 override steps in 1,182 bursts. The teacher finished 91 of 96 episodes. This measures demonstration collection separately from cartridge performance.

The [CPU trainer](../tools/haunted_coldboot/train.py) uses seed 4401, a batch of 256 per expert and 3,200 AdamW steps. It transitions from continuous weights to hard ternary weights after 32% of training. A fresh collection and fit reproduced the checked-in tensors byte for byte with PyBoy 2.6.1 and PyTorch 2.9.1. For a different checkpoint, pass the same `--checkpoint` to the compiler and verifier. Retiming the video annotations may be necessary.
