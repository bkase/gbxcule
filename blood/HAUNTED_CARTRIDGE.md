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

## Hardware & Cartridge Contract (`HAUNTED_ABI_V1`)

### 1. ROM Patch & `ReadJoypad` Hook (`red.gb` US, SHA-256 `5ca7ba01...`)
- **Original `ReadJoypad` at `00:015f`:**
  - Computes active-high physical joypad byte in register `A` (`or b` at `0x0191`) and stores it to `hJoyInput` (`$FFF8`) at `0x0192` (`e0 f8`).
- **Bank 0 trampoline (`$3FA6..$3FFF`, 90 free bytes in Bank 0):**
  - Replace `0x0192` with `jp $3FA6` (3 bytes).
  - Trampoline checks physical `A`:
    - **If `A != 0` (Human Sabotage Active):** Immediately pass `A` through to `hJoyInput` (`$FFF8`), set `human_active = 1` in private SRAM, reset the ghost's frame divider so the ghost reacts immediately on release, and return in ~15 M-cycles.
    - **If `A == 0` (Ghost Driving):** Preserve registers & `hLoadedROMBank` (`$FFB8`), bank-switch to Haunted Driver bank (`0x40`), enable SRAM + select private SRAM bank:
      - Advance frame counter (`0..23` for 24-frame decisions, or `0..15` for 16-frame decisions).
      - On tick `0` (or immediately when `human_active` transitions `1 → 0`): run C.1 VRAM/OAM extraction + SM83 neural forward pass → store chosen action `0..7` (`NOOP, A, B, START, UP, DOWN, LEFT, RIGHT` or hardware button bitmask).
      - Hold chosen button on frames `0..7`, release (`0x00`) on frames `8..23` (exact `gbxcule` action cadence!).
      - Restore `hLoadedROMBank`, disable SRAM, write ghost button byte to `hJoyInput`, and return cleanly to Pokémon Red.
  - **Safety guard:** Never run inference while LCD is off or mid-VBlank-DMA; trigger safely from `ReadJoypad` (which Pokémon Red calls once per frame right after VBlank!).
- **ROM Banking & Expansion:**
  - **Phase A (Stock MBC3 2 MiB, `cart_type=0x13`, `rom_size=0x06`):** Banks `0x00..0x3F` untouched Pokémon Red; **Banks `0x40..0x7F` (64 banks = 1,024 KiB)** free for SM83 inference engine + Sparse MoE ternary weights. Already supported by `gbxcule` CPU & CUDA (`low & 127`)!
  - **Phase B (Optional MBC5 8 MiB + 64 KiB SRAM, `cart_type=0x1B`, `rom_size=0x08`, `ram_size=0x05`):** Banks `0x40..0x1FF` (**448 banks = 7 MiB** free for 32–128 experts) + **SRAM Banks `4–7`** (32 KiB 100% private RAM, never touched by Pokémon Red's Banks `0–3`). Adding MBC5 support to `gbxcule_core` and `gbxcule_cuda` takes ~25 lines.
  - **Stock MBC3 Private Scratchpad:** SRAM Bank 3 `$B800..$BFFF` (2,048 bytes, strictly above Pokémon Red's Box 7–12 end `$B580` and untouched by `SaveSAVtoSRAM` / `EmptyAllSRAMBoxes`) holds activations, MT4 recurrent state, frame divider, and RNG/sabotage flags.

### 2. C.1 Pure Screen-Honest Observation Spec (`OBS_V1`)
Computed **bit-for-bit identically** in both SM83 assembly (`ReadJoypad` driver) and CUDA (`gbxcule_haunted.cu`):
- **Composed Visible Tilemap (`10 × 9 = 90` metatile samples + `20` HUD/dialogue row samples = `110` uint8 tile IDs):**
  - Helper `sample_tile(row, col)` for `0 ≤ row < 18, 0 ≤ col < 20`:
    - If `(LCDC & 0x20)` and `row >= (WY >> 3)` and `col >= max(0, ((WX - 7) >> 3))`: read Window tilemap (`$9C00` if `LCDC & 0x40` else `$9800`) at `(row - (WY >> 3), col - max(0, (WX - 7) >> 3))`.
    - Else: read BG tilemap (`$9C00` if `LCDC & 0x08` else `$9800`) at `((row + (SCY >> 3)) & 31, (col + (SCX >> 3)) & 31)`.
  - **90 metatile cells**: for `r in 0..9`, `c in 0..10`, sample `(2*r + 1, 2*c)` (bottom-left 8×8 tile of each 16×16 Pokémon Red metatile — uniquely distinguishes walkables, walls, grass, trees, ledges, doors, water, NPCs, battle frames, and menus).
  - **20 fine HUD/dialogue/cursor tiles**: rows `13` and `15`, cols `0, 2, 4, ..., 18` (20 tiles capturing text-box borders, battle HP bars, menu arrows `▶`, and fight/bag/pkmn/run cursor!).
- **OAM Sprite Summary (`8` visible sprites × `3` bytes = `24` uint8 values):**
  - Scan `$FE00..$FE9F` (40 sprites, 4 bytes each: `y, x, tile, attr`).
  - Collect the first 8 sprites with `8 <= y < 152` and `8 <= x < 168`, emitting `(y >> 3, x >> 3, tile)` (padded with `0, 0, 0` if fewer than 8 visible).
- **Control Metadata (`4` uint8 values):**
  - `prev_action` (`0..7`), `sabotage_flag` (`1` if human pressed buttons since last ghost decision, else `0`), `lcdc_flags` (`(LCDC >> 3) & 0x0F`), `scroll_phase` (`((SCY >> 3) & 1) | (((SCX >> 3) & 1) << 1)`).
- **Total raw C.1 observation:** `110 + 24 + 4 = 138 bytes` — **0 bytes from Pokémon Red WRAM**, takes **< 6,000 M-cycles** to extract on a real 1989 Game Boy!

### 3. Neural Architecture (`HAUNTED_NET_V1`, Exact `gbllm` Arithmetic)
Mirrors `/home/bkase/Documents/gbllm/training/gbtrain/model.py` & `gbf-kernel/src/state_model_ref.rs`:
- **Constants:** `ACT_RANGE = 8.0`, `QMAX = 127.0`, `NORM_EPS = 1e-5`, `MT4_RATES = (0.5, 0.75, 0.875, 0.9375)` (Q8.8 raws `128, 192, 224, 240`).
- **Encoder (`138 bytes → d_model`):**
  - Shared `256 × E_tile` Int8 tile embedding table (e.g. `E_tile = 4` → 1 KiB ROM), pooled across spatial sub-regions + OAM sprite embeddings + metadata embedding → projected via ternary `W_enc` (`{-1, 0, +1}` + Q8.8 scale) into residual stream `x ∈ R^{d_model}` (`d_model = 64` for v1 fast-60fps, scalable to `96` or `128`).
- **MT4 Multi-Band Recurrent State Block:**
  - `state_slots = d_model` (4 equal bands with bit-shift decays `0.5, 0.75, 0.875, 0.9375` — zero multiplies on SM83!).
  - Exact `gbllm` `rms_norm_clip` + Int8 activation quant + ternary `W_in` / `W_out` residual update.
- **Sparse Top-1 Ternary MoE FFN (`n_blocks = 1..2`, `n_experts = 8..32`, `d_ff = 128..256`):**
  - Compact Int8 router selects `e* = argmax(router(normed))` (top-1 routing).
  - Executes **only expert `e*`** using unrolled SM83 ternary machine code (`+1` → `ADD`, `-1` → `SUB`, `0` → omitted) + `gelu_approx` 256-byte LUT + Q8.8 row scale!
  - Active ops per decision (`d_model=64, d_ff=128, 1 block`): ~25k–45k ternary ops → **~40k–70k M-cycles** (comfortably inside the 200k-cycle idle `HALT` budget!).
- **Action Head:** `d_model → 8` Int8/ternary projection → `argmax` (or deterministic xorshift top-k if desired; greedy `argmax` for clean bit-exact testing).
- **Hardened Export Format (`haunted_ckpt.v1`):**
  - Directory with `manifest.json` (config, architecture dims, SHA-256 of every tensor) + contiguous little-endian `.bin` files (`int8` ternary weights `{-1, 0, +1}`, `uint16` Q8.8 scales, `int8` embeddings/router/head).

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
