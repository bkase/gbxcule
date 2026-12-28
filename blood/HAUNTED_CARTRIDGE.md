# Haunted Cartridge: Self-Playing, Sabotage-Proof Pokémon Red on 1989 Game Boy Silicon

## Vision & North Star

Build a **patched Pokémon Red Game Boy ROM (`.gb` + shareable `.bps`/`.ips` patch)** whose policy neural network **literally executes on the Game Boy's own 4.19 MHz Sharp SM83 (LR35902) CPU at 60 FPS**—with zero external computer, zero host policy, zero game-specific WRAM peeks in the policy (**C.1 Pure Screen-Honest**), and **live physical human sabotage support**.

When you flash the ROM onto an EverDrive (or run it in Blood DMG, PyBoy, or SameBoy):
1. **Hands off:** The 4 MHz Game Boy plays Pokémon Red autonomously in real time, reading only its own PPU screen tilemap (`$9800`/`$9C00`), OAM sprites (`$FE00`), and its private recurrent state in cartridge SRAM.
2. **Human sabotage:** The instant a human presses *any* physical D-pad / A / B / Start / Select button, the human overrides the ghost immediately—drag Red into a corner, open the Pokédex or Start menu, walk into tall grass, or pick a bad battle move.
3. **Autonomous recovery:** The moment the human lets go, the SM83 neural network takes back control within one decision tick (~0.27–0.40 s), reads the altered screen, updates its recurrent state, escapes the mess, and resumes beating the game.

This merges two projects:
- **`gbxcule`** (3.5M emulated FPS / 145k SPS native Blood+CUDA RL engine on NVIDIA GB10), and
- **`gbllm`** (`/home/bkase/Documents/gbllm`, ternary `{-1, 0, +1}` unrolled LR35902 codegen, Q8.8 row scales, Int8 activations on `[-8, 8]`, MT4 four-band bit-shift recurrence, and Sparse Top-1 MoE).

---

## Non-Negotiable Principles

1. **C.1 Pure Screen-Honest Policy (Zero Game-Specific WRAM):**
   - The deployed on-cartridge policy **never reads Pokémon Red's WRAM** (`$C000–$DFFF`) for map IDs, coordinates, quest flags, enemy HP/species, menu cursors, or story state.
   - It reads **only hardware PPU state** (visible composed BG+Window tilemap in VRAM `$9800`/`$9C00` via `LCDC`/`SCX`/`SCY`/`WX`/`WY`, OAM sprite table `$FE00`, previous action, and a 1-bit `human_just_released` indicator) plus its own private recurrent state in cartridge SRAM.
   - Training rewards and an **asymmetric critic** (discarded before deployment!) may read game state inside the training harness; the actor compiled onto the cartridge is 100% C.1 screen-honest.
2. **True Generalization & Live Human Sabotage:**
   - Every training run and evaluation enforces **sticky actions (`p = 0.15`)** and **adversarial human hijack bursts** (random walking, menu/Start/B/A mashing, wrong doors, grass detours) so open-loop trajectory memorization is impossible.
3. **Bit-Exact Silicon Conformance:**
   - The Python/CUDA integer reference forward pass and the unrolled SM83 machine code running inside `red.gb` must produce **100% bit-identical actions** on every decision.
4. **Real-Time 60 FPS Cartridge Execution:**
   - Our Swarm 1 SM83 dynamic profiler measured **48.41% idle `HALT` cycles** in Pokémon Red (~200,000 free M-cycles per 24-frame decision). Active neural inference targets **≤ 120,000 M-cycles per decision** (ideally 30k–80k M-cycles) via **Sparse Top-1 Ternary MoE**, keeping gameplay fluid at 60 FPS.
5. **Shared GB10 GPU Etiquette:**
   - Every GPU-executing command MUST run under `flock /tmp/t3-gb10-gpu.lock` with cooperative yields (max ~3–4 s per hold). Compilation and CPU tests run outside the lock.

---

## Compile and run

For a blank cartridge, use the [cold-boot checkpoint and build instructions](HAUNTED_COLDBOOT.md). It plays from power-on through Oak’s Parcel. The earlier H2 Parcel checkpoint starts in the lab and can get stuck in Options on a blank game.

Use a clean local US Red dump with SHA-256 `5ca7ba01642a3b27b0cc0b5349b52792795b62d3ed977e98a09390659af96b7b`. From the repository root, build the [Blood CLI](README.md#build-and-run) for the emulator tests. The compiler itself only needs the Python environment.

```sh
uv run python tools/compile_haunted_rom.py --dummy 8 --out target/haunted_test.gb
uv run python tools/compile_haunted_rom.py --checkpoint path/to/haunted_ckpt \
    --out target/haunted_red.gb --state states/rl_oak_parcel/start.state
GBXCULE_SKIP_WARP_WARMUP=1 uv run pytest -s tests/test_haunted_cartridge.py
```

Each build writes a local 8 MiB MBC5 ROM plus BPS and IPS patches. Share the patches only. Their literals contain modifications and generated banks. Unchanged bytes come from the recipient's own ROM. The BPS footer checks all three CRCs. The optional `--state` produces an adjacent PyBoy state by appending twelve blank SRAM banks before the state trailer. Blood accepts the stock state directly. Keep original saves separate.

The conformance tests use seeded synthetic checkpoints with 64 channels, 128 hidden units, 8 or 32 experts and 25% nonzero trits. Set `HAUNTED_CUDA_TEST=1` for two additional short CPU/CUDA comparisons. Each CUDA invocation takes the shared GPU lock and has a 2.8 second timeout. Set `HAUNTED_PARCEL_CKPT` to H2's `s2/hard-0050` directory for an optional end-to-end quest test. To reproduce that ROM, add `--capture-frame 16 --sampling-scale 0.032 --seed 1989` to the checkpoint command. Its manifest SHA-256 is `883ca1d13d81f85eb207551835a45ecee2c06e7293c56da0d7c63109dfe39e63`.

## Hardware & Cartridge Contract (`HAUNTED_ABI_V1`)

### 1. ROM patch and scheduling

* In this exact revision, `ReadJoypad` begins at `00:015f`. The `OR B` at `$0192` and `LDH [$FFF8],A` at `$0193` become a jump to `$3FA6`. The trampoline replays both instructions. Every nonzero physical input takes priority, including simultaneous buttons. A burst cancels in-flight work, freezes the last committed state, resets the countdown and latches the takeover bit. Release schedules a fresh capture immediately. The driver emits NOOP until the fresh decision is ready.
* On an uninterrupted run the button is held for polls 0–7. The driver emits NOOP for the rest of the `--cadence` interval (24 by default, also 16). It computes the next decision during that interval. `--capture-frame` specifies the earliest offset from the previous commitment, defaulting to 6 or 1 respectively. Later captures can see completed movement. If work runs past the deadline, the driver extends the NOOP interval. Profile each trained checkpoint and capture setting.
* A second hook at `DelayFrame` (`$20AF`) spends idle cycles between interrupts. In input loops that skip this call, the driver can also do work after polling. It checks LCD enable and scanline deadlines, waits for safe PPU modes to read VRAM and OAM, and stores a bank and resume address between slices. Only completed decisions update the recurrent state. The patched entry point clears stale continuation data on boot.
* Cartridge header bytes `1B 08 04` select MBC5 with 8 MiB ROM and 128 KiB battery RAM. The driver, normalization tables and unrolled code occupy banks `$040..$1FF` as needed. The linker retries without optional scale tables before reporting an oversized model. ROM0 also contains a helper at `$00BE` to mirror the game's SRAM bank selections. The policy uses SRAM bank 4 for its stack, state and scratch. Game banks 0–3 remain separate. No actor input comes from WRAM.

#### Telemetry in SRAM bank 4

Use banked reads in PyBoy or `verify-trace --cart-region 8000:818a` in Blood. All words are little endian. Read the observation when the decision count changes, before the next capture replaces it.

| CPU address | Value |
|---|---|
| `$A000..01` | ASCII `H1` after initialization |
| `$A002` | 0 idle, 1 human override, 2 awaiting capture, 3 computing, 4 ready |
| `$A003..05` | Last ghost action and expert per block |
| `$A006..09` | Two u16 counters for decisions and physical takeover bursts |
| `$A00A..0B` | Approximate active work in DIV increments, each worth 64 M-cycles |
| `$A00C..0E` | Remaining polls, takeover latch, last ghost button mask |
| `$A020` | Committed signed int8 MT4 vector of length `d_model` |
| `$A0A0..B1` | Eight signed int16 head logits followed by u16 sampler state |
| `$A100..A189` | Current 138-byte `OBS_V1` or `OBS_V2c` |

### 2. C.1 Pure Screen-Honest Observation Spec (`OBS_V1`)
The SM83 driver and Python reference use the following byte order by default. A checkpoint with `compact: true` uses [OBS_V2c](HAUNTED_SCALING.md), replacing only the 20 duplicate HUD samples at offsets 90–109.
- **Composed Visible Tilemap (`10 × 9 = 90` metatile samples + `20` HUD/dialogue row samples = `110` uint8 tile IDs):**
  - Helper `sample_tile(row, col)` for `0 ≤ row < 18, 0 ≤ col < 20`:
    - If `(LCDC & 0x20)` and `row >= (WY >> 3)` and `col >= max(0, ((WX - 7) >> 3))`: read Window tilemap (`$9C00` if `LCDC & 0x40` else `$9800`) at `(row - (WY >> 3), col - max(0, (WX - 7) >> 3))`.
    - Else: read BG tilemap (`$9C00` if `LCDC & 0x08` else `$9800`) at `((row + (SCY >> 3)) & 31, (col + (SCX >> 3)) & 31)`.
  - **90 metatile cells**: for `r in range(9)`, `c in range(10)`, sample `(2*r + 1, 2*c)` (bottom-left 8×8 tile of each 16×16 Pokémon Red metatile — uniquely distinguishes walkables, walls, grass, trees, ledges, doors, water, NPCs, battle frames, and menus).
  - **20 fine HUD/dialogue/cursor tiles**: rows `13` and `15`, cols `0, 2, 4, ..., 18` (20 tiles capturing text-box borders, battle HP bars, menu arrows `▶`, and fight/bag/pkmn/run cursor!).
- **OAM Sprite Summary (`8` visible sprites × `3` bytes = `24` uint8 values):**
  - Scan `$FE00..$FE9F` (40 sprites, 4 bytes each: `y, x, tile, attr`).
  - Collect the first 8 sprites with `8 <= y < 152` and `8 <= x < 168`, emitting `(y >> 3, x >> 3, tile)` (padded with `0, 0, 0` if fewer than 8 visible).
- **Control Metadata (`4` uint8 values):**
  - `prev_action` (`0..7`), `sabotage_flag` (`1` if human pressed buttons since last ghost decision, else `0`), `lcdc_flags` (`(LCDC >> 3) & 0x0F`), `scroll_phase` (`((SCY >> 3) & 1) | (((SCX >> 3) & 1) << 1)`).
- **Total raw C.1 observation:** `110 + 24 + 4 = 138 bytes`, with no Pokémon Red WRAM input.

### 3. Integer network and checkpoint (`HAUNTED_NET_V1`)

[haunted_spec.py](../src/gbxcule/rl/haunted_spec.py) defines the wire format, observation, reference forward pass and sampling. `save_checkpoint` and `load_checkpoint` validate shapes and types. The directory contains `manifest.json` with format `haunted_ckpt.v1`, configuration, tensor filenames, shapes, types and SHA-256 digests, plus one contiguous row-major little-endian `.bin` per tensor.

| Tensor | Shape and representation |
|---|---|
| `embed` | `[8,256]` signed bytes, one scalar per position. Shared tile table 0, OAM tables 1–3, control tables 4–7 |
| `enc`, `state_in`, `state_out` | `[d,138]`, `[d,d]`, `[d,d]` ternary signed bytes |
| `up`, `down` | `[b,e,f,d]`, `[b,e,d,f]` ternary signed bytes |
| `<projection>_scale` | For each of those five projections, remove the final input dimension. Store one unsigned Q8.8 word per row |
| `router`, `head` | `[b,e,d]`, `[8,d]` ternary signed bytes, unscaled signed dots |

Here `d` is a multiple of four in 4–128, `f` is 1–256, `e` is 1–128 and `b` is 1 or 2. The program must fit in 448 expansion banks. A quantized value `q` represents `8q/127`. Clip to signed `[-127,127]` and round integer divisions to nearest with ties away from zero. The first maximum wins all ties. The compiler emits `ADD [HL]` or `SUB [HL]` with carry correction for nonzero weights and skips zero weights.

```text
P(w, x) = round((w @ x) * w_scale / 256)
norm(x) = clip(round(127*x / (8*isqrt(floor(mean(x*x)) + 1))))
x = clip(P(enc, embedded_obs))
h = clip(round(h * decay / 256) + P(state_in, norm(x)))
x = clip(x + clip(P(state_out, h)))
for each block:
    n = norm(x)
    k = argmax(router @ n)
    hidden = GELU_LUT[clip(P(up[k], n))]
    x = clip(x + clip(P(down[k], hidden)))
logits = head @ norm(x)
```

MT4 uses four equal contiguous bands with decay numerators 128, 192, 224 and 240. Lookup tables fold the rounded bit shifts and the quantized tanh GELU into byte operations. The greedy default takes the largest logit in action order NOOP, A, B, Start, Up, Down, Left, Right. Optional `--sampling-scale` adds discrete Gumbel noise using eight xorshift16 draws per committed decision. Human input never advances the RNG.

### 4. Verification scope

[The conformance suite](../tests/test_haunted_cartridge.py) compares every committed action, logit, expert and state byte against the integer reference. PyBoy hooks also compare independent PPU snapshots, all 8 KiB of WRAM and preserved registers across driver calls. Timings use the emulated cycle counter divided by four. Active cycles measure capture and inference slices. Full driver cycles include polling, scheduling and bank restoration between consecutive commits or since the end of a takeover. The DIV telemetry is a lower-precision estimate of active work.

The 8- and 32-expert synthetic runs require 24 polls between uninterrupted commitments and fewer than 120,000 full driver M-cycles per decision. The optional Parcel test scores pickup and delivery from occupied bag slots and event flags outside the actor, independently in each emulator. A seeded controller can follow different paths when emulator timing changes the observed screen. These tests measure execution in emulators. Physical cartridge timing, higher-density models and other checkpoints need independent validation.

The following historical PyBoy measurements use the original 64 KiB build and Parcel start state. The [new boot and bank handling](HAUNTED_COLDBOOT.md) changes instruction timing. The first two runs each cover 6,000 frames and 60 physical takeover bursts. The third uses the nine-burst Parcel test. Bank counts exclude Red's 64 original banks.

| Build | Added banks | Decisions | Active M-cycles min / mean / max | Full driver M-cycles min / mean / max |
|---|---:|---:|---:|---:|
| Synthetic 8 experts | 44 | 235 | 92,577 / 95,141 / 97,786 | 97,114 / 104,675 / 110,107 |
| Synthetic 32 experts | 142 | 225 | 95,690 / 96,404 / 97,138 | 101,842 / 107,176 / 109,578 |
| Sparse Parcel, capture 16, seed 1989 | 44 | 562 | 97,625 / 100,452 / 102,602 | 103,645 / 111,977 / 116,744 |

The sparse policy delivered at frame 14,825 in PyBoy and 13,241 in Blood CPU with PyBoy timing. On the same button sequence with Blood's SM83 timing, seeds 1, 2 and 3 delivered within 28,000 frames. Seeds 4 and 1989 missed that deadline. All five runs matched the integer reference. The denser `s1/hard-0060` policy also delivered in PyBoy at capture 24 and scale 0.02, but averaged 192,893 full driver M-cycles. The 120,000-cycle target depends on sparsity.

---

## Training Strategy (Making the Cartridge Genuinely Smart & Sabotage-Proof)

1. **Stage 1 — Teacher Policy (Asymmetric Actor-Critic in `gbxcule` CUDA):**
   - **Actor** sees **strictly `OBS_V1` (138 bytes of C.1 VRAM+OAM)** + recurrent memory.
   - **Critic** *(training only, never compiled to ROM)* may see global RAM state for low-variance value estimation over long RPG horizons.
   - **Adversarial Human Sabotage baked into CUDA env:**
     - Random hijack bursts (every ~120–350 steps, 10–45 steps of random D-pad walks, Start/B/A menu mashing, entering wrong doors, stepping into grass).
     - Sticky actions (`p = 0.15`).
     - Perturbed start-state / recovery resets so the policy learns global recovery from anywhere it has explored.
   - **Escalating Mastery:**
     - **Milestone 1:** Oak's Parcel (100% C.1 VRAM+OAM + sabotage recovery → **>95% success under live sabotage**).
     - **Milestone 2:** Viridian Forest → Pewter City → **Brock (Boulder Badge)** under live sabotage.
     - **Milestone 3+:** Push deeper into Kanto (**Misty → Lt. Surge → Erika → ... → Hall of Fame**) using **Autonomous Sabotage-Augmented Online DAgger / Local Recovery Expansion** + **Sparse MoE scaling (16–64 experts in MBC5 8 MiB)** so every milestone is genuinely reactive and sabotage-proof from VRAM+OAM alone!
2. **Stage 2 — Online DAgger + Hard-QAT Student (`gbllm` Schedule):**
   - Student (`HAUNTED_NET_V1` ternary + Int8 + MT4 + Top-1 MoE) drives live `gbxcule` environments under sticky actions + human sabotage bursts; Teacher supplies soft logit supervision + PPO reward refinement.
   - `gbllm` schedule: 40% float warmup → 60% hard ternary STE + Int8 `[-8, 8]` activations + Q8.8 row scales + router balance/z-loss.
3. **Stage 3 — SM83 Compilation, Bit-Exact Verification & Video Proof:**
   - Lower hardened Student → SM83 assembly → patched `target/haunted_red.gb` + shareable `target/haunted_red.bps`.
   - **Ultimate proof:** Run `target/haunted_red.gb` inside `gbxcule` CPU/CUDA and PyBoy with **NO external policy code**—the host sends ONLY `NOOP` + scripted/random **Human Sabotage bursts**!
   - Verify 100% bit-exact agreement between Python/CUDA integer reference and SM83 ROM execution, verify 60 FPS cycle budget, and render an annotated H.264 MP4 (`target/haunted_cartridge_proof.mp4`) showing:
     - Live Game Boy screen playing natively from the patched ROM,
     - Real-time **"GHOST DRIVING (SM83 · Expert #k · Xk M-cycles)"** vs. **"HUMAN SABOTAGE (Manual Override)"** banner & button-press display,
     - Repeated live sabotage attacks (dragging into corners, opening Start/Pokédex menus, triggering battles) followed by instant on-cartridge SM83 recovery and milestone completion!

---

## Parallel Swarm Execution Plan (Codex Astra 6.3 Max)

| Worker | Role & Ownership | Isolation | Key Deliverables |
|---|---|---|---|
| **Swarm H1 (Astra 6.3 max)** | **Cartridge Hardware, SM83 Ternary/MoE Compiler & ROM Patcher** | `worktree` | MBC5 support in `gbxcule` (if needed) + `ReadJoypad` hook (`0x015f`/`$3FA6`) + C.1 VRAM/OAM SM83 extractor + unrolled ternary/MT4/MoE SM83 codegen + `.gb`/`.bps` patcher + bit-exact conformance test with dummy hardened weights + cycle-budget benchmark |
| **Swarm H2 (Astra 6.3 max)** | **CUDA C.1 VRAM/OAM Env, Sabotage Engine & Parcel→Brock QAT Trainer** | `worktree` | `gbxcule_haunted.cu` (bit-identical `OBS_V1` extractor + GPU sabotage injector + sticky actions) + Asymmetric Teacher + Online DAgger Hard-QAT `HAUNTED_NET_V1` Student + trained hardened checkpoints passing Parcel & pushing Brock under sabotage |
| **Swarm H3 (Astra 6.3 max)** | **Deep-Kanto C.1 Scaling & Sabotage-Proof Full-Game Research Lab** | `worktree` | Ideation & empirical experiments on scaling C.1 VRAM/OAM + Sparse MoE + Sabotage-Augmented Recovery beyond Brock toward Misty/Surge/Erika/Full Kanto (including leveraging verified Kanto frontier states for sabotage-recovery online RL/DAgger without open-loop memorization) |

After all three workers deliver, we integrate H1 + H2 (+ H3's scaling breakthroughs), compile the trained hardened neural policy into `target/haunted_red.gb`, run live native-SM83 sabotage stress tests across 64–256 seeds inside `gbxcule` & PyBoy, record and verify the H.264 video proof, and land everything cleanly.
