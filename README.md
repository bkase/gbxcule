# GBxCuLE

A GPU-accelerated vectorized Game Boy emulator for reinforcement learning. Emulation cores run fully on the GPU.

Adapting [CuLE: GPU-Accelerated Atari Emulation for Reinforcement Learning](https://arxiv.org/abs/1907.08467) (Dalton et al, NVLabs) for Game Boy instead of Atari.

**24 million FPS. 400,000x realtime. >3x faster than SOTA. On a home GPU.**

The emulator supports Pokémon Red. Built in 5 days with a cybernetic forge (LLM-assisted development with strong automated verification). Read more in [the blog post](https://bkase.dev/posts/cuda-gameboy-emulator).

## Performance

### Original Warp vs. PyBoy Baseline (Tetris, DGX Spark GB10)

On an NVIDIA DGX Spark [20-core ARM, GB10 GPU], initializing from a Tetris savestate:

1. Advances 24 frames per step (frame skip = 24)
2. Extracts the observation tensor
3. Samples a button-press action (random policy)
4. Applies the action

No cheating: the GPU executes divergent instruction streams across warp lanes via distinct joypad inputs.

| Backend           | Best SPS   | Env Count |
| ----------------- | ---------- | --------- |
| **CUDA Warp**     | **17,200** | 16,384    |
| PyBoy + PufferLib | 5,366      | 64        |

### Blood CPU, `sm_121` CUDA & Zero-PyTorch Native PPO (Pokémon Red, DGX Spark GB10)

We subsequently rewrote the emulator core in [Blood](blood/README.md) with a dedicated Blackwell `sm_121` CUDA backend (80 registers, zero spills, VBlank regrouping, event-bounded WRAM loops, PTX-derived `__byte_perm`/`__funnelshift_rc` intrinsics) and a standalone zero-PyTorch Blood+CUDA PPO trainer:

| Workload (Pokémon Red, 24 frames/decision) | Envs | Throughput (SPS) | Emulated FPS | Notes |
| --- | ---: | ---: | ---: | --- |
| **Pure Blood CPU** (vs. Warp CPU 4,288 FPS) | 64 | — | **396,828** | **92.5×** over Warp CPU ([blood/README.md](blood/README.md)) |
| **Blood CUDA Live Emulation** (Fresh) | 32,768 | **147,850** | **3,548,400** | PTX-derived CUDA C++ intrinsics ([blood/CUDA_LIVE.md](blood/CUDA_LIVE.md)) |
| **Blood CUDA Live Emulation** (Diverged 6-map mix) | 32,768 | **90,838** | **2,180,112** | 7,281 lanes in battle; bit-exact parity ([blood/CUDA_LIVE.md](blood/CUDA_LIVE.md)) |
| **Full PPO Training — PyTorch + CUDA Graphs** | 32,768 | **137,290** | **3,294,960** | 16 steps × 4 epochs + GAE + AdamW ([blood/CUDA_LIVE.md](blood/CUDA_LIVE.md)) |
| **Full PPO Training — Native Blood+CUDA** (no PyTorch) | 32,768 | **140,403** | **3,369,667** | **2.69–3.16×** faster isolated PPO; 2.5× lower RSS ([blood/NO_PYTORCH.md](blood/NO_PYTORCH.md)) |

## What We've Achieved

### 1. Haunted Cartridge — Pokémon Red Beaten Natively on the 1989 Game Boy SM83 CPU

We compiled self-playing policies directly into an **8 MiB MBC5 Game Boy ROM with 128 KiB SRAM** (`1B 08 04`). The policy runs natively on the **4.19 MHz Sharp SM83 CPU** with **no external host making decisions**, starting from a **blank battery (`FF` or `00` SRAM)** with no save state.

- **Strict C.1 Screen-Only Inference**: The cartridge policy only sees 138 bytes of `OBS_V2c` (downsampled screen tiles, HUD glyphs, OAM sprites, previous action, and takeover release bit) plus private SRAM bank 4. Blood's active scalar+DMA bus guard verified **zero reads or writes to Pokémon Red's WRAM (`$C000–$DFFF`) or echo RAM** across every verified run (with deliberately invalid negative controls trapped).
- **Live Human Sabotage & `SELECT`-Hold Takeover**: Hold `SELECT` at any time in a Game Boy emulator to pause the ghost and take full manual control (`SELECT` is stripped from `hJoyInput` so Red never reorders items); release `SELECT` and the ghost resumes.

We built and verified **two distinct screen-only SM83 Hall of Fame cartridges**, plus an offline interactive field report:

| Cartridge | On-SM83 Model | Expansion Banks | Peak / Mean M-cycles | Cold-Boot Result | Training Method & Caveats |
| --- | --- | ---: | ---: | --- | --- |
| **Neural Red** ([NEURAL_RL_LAB.md](blood/NEURAL_RL_LAB.md)) | **2,220 ternary neural MLP experts** + **16 persistent learned latches** + **hard Modern Hopfield recall** | 417 / 448 (31 free) | 107,661 peak / 78,163 mean full | **5/5 Hall of Fame** (`$D5A2=1`, Map 118, Lv. 90 Charizard) on PyBoy & Blood SM83 (`FF`/`00` SRAM) under periodic sabotage & `SELECT` takeovers (**608,692/608,692** bit-exact) | Hybrid: millions of live GB10 GPU RL transitions + return-selected combat + supervised demonstrations & replay corrections. Zero hand-authored tile quest rules or ROM BFS. Required 40 PyBoy / 48 Blood League retries. |
| **Threshold-MoE Red** ([HAUNTED_HOF.md](blood/HAUNTED_HOF.md)) | **204 C.1 CART threshold-MoE forests** + 143 visual goal pages | 200 / 448 (248 free) | 39,191 peak / 10,697 mean active | **15/15 Hall of Fame** across PyBoy & Blood SM83 (`00`/`FF` SRAM, clean/fixed/periodic sabotage + 924/924 holds resumed, **1,877,138/1,877,138** bit-exact) | **Zero RL** — supervised segmentation of the Phase 7 trace + base-ROM collision BFS + hand-authored visual transition rules. |

- **Neural Memory & Scaling Research**:
  - [NEURAL_HOPFIELD_LAB.md](blood/NEURAL_HOPFIELD_LAB.md) (510 experiments): Benchmarked hard binary GRU latches (100,001 quiet-step retention, 6,226/6,228 post-Cut screen disambiguation), slow MT4 magnitudes (cutting 91,232-step Kanto alias errors to 43), Modern Hopfield ROM retrieval (binary XNOR-popcount vs. 16-trit sparse), and a live SRAM Bank-4 episodic ring buffer.
  - [NEURAL_COMPACT_ARCH.md](blood/NEURAL_COMPACT_ARCH.md): Proved a compact table-driven SM83 engine packs **512 full neural experts into 44 / 448 banks** at **52.9k–61.3k full M-cycles** (and losslessly repacked our Badge 3 model from 351 to 111 banks).
- **Offline Interactive Studio**: Open [docs/haunted-report/index.html](docs/haunted-report/index.html) directly in any browser (zero server/CDN) for the 36-map native Pokémon Red tile-atlas replay, 512-bank MBC5 explorer, live SM83 `-1/0/+1` trit compiler, 120 `SELECT`-takeover timing traces, and a searchable ledger of **4,947 entries (3,443 tracked JSONL experiments)**.
- **Build the playable Neural Hall of Fame ROM locally** (requires clean US `red.gb`):
  ```sh
  export PATH="$HOME/.blood/bin:$HOME/.local/bin:$PATH"
  export CUDA_VISIBLE_DEVICES="" GBXCULE_SKIP_WARP_WARMUP=1
  uv run --frozen python -m tools.haunted_neural_rl.native release
  # Outputs local target/haunted_neural_red.{gb,bps,ips}
  ```

### 2. Full-Kanto Hall of Fame with Host Blood CUDA RL

A single frozen recurrent policy trained with Blood CUDA RL (2,048-state GPU archive, 262,144-location Dyna world model, battle-aware scout, and recurrent distillation) completed **all of Pokémon Red in one continuous run** from the Oak's Lab save:

- **All 8 Badges + Elite Four (Lorelei, Bruno, Agatha, Lance) + Champion + Hall of Fame (`$D5A2 = 1`)** in **91,232 continuous decisions** (160 battle victories, 387 knockouts, 134 maps visited, zero party blackouts, Lv. 63 Venusaur & Lv. 27 Kangaskhan).
- Independently verified on CPU: all 91,232 greedy actions and final WRAM matched byte for byte with no intermediate saves, scripted inputs, or overrides (deterministic from the post-starter save; generalization to other starts remains untested).
- See [blood/KANTO.md](blood/KANTO.md) for the full milestone timeline, verification proof, and video reproduction guide.

### 3. Oak's Parcel from Reinforcement Learning

A Blood CUDA PPO + Dyna policy trained from the post-starter save delivered Oak's Parcel in **256/256 sampled episodes** and **256/256 greedy repeats** of the same deterministic start (median 509 sampled / 518 greedy decisions, zero demonstrations or overrides). See [blood/PPO.md](blood/PPO.md) for the full recipe and verification commands:

```sh
export PATH="$HOME/.blood/bin:$HOME/.local/bin:/usr/local/cuda/bin:$PATH"
blood/build_rl.sh
flock /tmp/t3-gb10-gpu.lock uv run --no-sync python tools/eval_blood_parcel.py --episodes 256
flock /tmp/t3-gb10-gpu.lock uv run --no-sync python tools/render_blood_parcel_video.py --argmax --stride 6
```

## How It Works

The system compiles a Game Boy emulator into a single monolithic [NVIDIA Warp](https://nvidia.github.io/warp/) kernel. Each GPU thread simulates one complete Game Boy. At 16,384 environments, that's 16,384 Game Boys running in parallel on a single GPU.

The architecture follows a **functional core / imperative shell** pattern:

```
src/gbxcule/
├── core/           # Pure logic: ABI layouts, ISA definitions, action codecs
├── kernels/        # Warp GPU/CPU kernels: CPU step, PPU render
│   └── cpu_templates/  # Instruction templates (ALU, loads, jumps, etc.)
├── backends/       # Environment implementations (PyBoy oracle, Warp CPU/CUDA)
└── rl/             # RL algorithms and Pokemon Red environments
```

### The Warp Template System

This is the core innovation that makes the project tractable. Game Boy CPU emulation requires implementing ~500 opcodes. Rather than hand-writing CUDA, we use a **template-based code generation pipeline**:

**1. ISA definitions** (`core/isa_sm83.py`) declare each opcode with a template key and placeholder mappings:

```python
# Opcode 0x3E: LD A,d8
OpcodeSpec(opcode=0x3E, template_key="ld_r8_d8", replacements={"REG_i": "a_i"})

# Opcode 0x06: LD B,d8  -- same template, different register
OpcodeSpec(opcode=0x06, template_key="ld_r8_d8", replacements={"REG_i": "b_i"})
```

**2. Templates** (`kernels/cpu_templates/`) are plain Python functions using Warp primitives. Placeholders like `REG_i` get substituted at build time:

```python
def template_inc_r8(pc_i: int, f_i: int, REG_i: int) -> None:
    old = REG_i
    REG_i = (REG_i + 1) & 0xFF
    z = wp.where(REG_i == 0, 1, 0)
    hflag = wp.where((old & 0x0F) == 0x0F, 1, 0)
    cflag = (f_i >> 4) & 0x1
    f_i = make_flags(z, 0, hflag, cflag)
    pc_i = (pc_i + 1) & 0xFFFF
    cycles = 4
```

Note `wp.where()` instead of `if/else` for branchless GPU-friendly code.

**3. LibCST code generation** (`kernels/cpu_step_builder.py`) performs AST-level transformations:

- Specializes templates by renaming placeholders (e.g. `REG_i` -> `a_i`)
- Builds a two-level bucketed dispatch tree (bucket by high nibble, then linear scan)
- Injects the dispatch tree into the kernel skeleton
- SHA256-hashes the result and caches the generated module

The final output is a single `@wp.kernel` function containing all ~500 opcodes, which Warp JIT-compiles to CUDA PTX. The generated kernel is cached at `~/.cache/gbxcule/warp_kernels/`.

### Micro-ROM Test Harness

Correctness is verified against [PyBoy](https://github.com/Baekalfen/PyBoy) as a trusted oracle. The system generates 23 license-safe micro-ROMs that exercise specific emulator features:

| Category     | ROMs                                               | What they test                    |
| ------------ | -------------------------------------------------- | --------------------------------- |
| CPU/ALU      | ALU_LOOP, ALU_FLAGS, ALU16_SP, CB_BITOPS           | Arithmetic, flags, bit operations |
| Memory       | MEM_RWB, LOADS_BASIC                               | Read/write, load/store variants   |
| Control flow | FLOW_STACK                                         | CALL/RET/JR/JP, PUSH/POP          |
| Interrupts   | TIMER_DIV_BASIC, TIMER_IRQ_HALT, EI_DELAY          | Timer, HALT wake, EI delay        |
| MBC          | MBC1_SWITCH, MBC3_SWITCH, MBC1_RAM, MBC3_RAM       | Bank switching, cartridge RAM     |
| PPU          | BG_STATIC, BG_SCROLL_ANIM, PPU_WINDOW, PPU_SPRITES | Tiles, scrolling, window, sprites |
| Divergence   | JOY_DIVERGE_PERSIST                                | Joypad-driven per-env divergence  |

The verification harness (`bench/harness.py`) runs the oracle and device-under-test (DUT) in lockstep, comparing CPU state at every step. On mismatch, it writes a hermetic **repro bundle** containing the ROM, action trace, both states, a diff, and a one-command `repro.sh` script.

LLM agents used these micro-ROMs during development: Codex one-shotted test ROMs in raw hex, then ran them against both the reference emulator and the DUT to find its own bugs.

### Parallel Environment Management

Each environment gets a slice of flat, strided GPU buffers:

- `mem[env_idx * 65536 .. (env_idx+1) * 65536]` — full 64KB address space per Game Boy
- Per-env CPU registers, PPU state, cartridge state as parallel arrays
- Observations and rewards computed inside the kernel (zero CPU-GPU transfer)

Episode resets use a CuLE-style **snapshot cache**: a golden state is captured once, then a Warp kernel performs masked memcpy to restore only terminated environments. This avoids disk I/O entirely during training.

Torch integration is zero-copy via `wp.to_torch()`, so the RL training loop never leaves the GPU.

## Quick Start

For the Blood CPU and GB10 CUDA backends, see [Building and verifying the Blood emulator](blood/README.md).

Requires [uv](https://docs.astral.sh/uv/) and a Game Boy ROM (not included).

```bash
git clone https://github.com/bkase/gbxcule.git && cd gbxcule
make setup    # Install dependencies
make hooks    # Install pre-commit hooks (runs make check)
make roms     # Generate micro-ROMs
```

### Verify Correctness (CPU)

```bash
make verify        # Step-exact comparison: PyBoy oracle vs Warp CPU
make verify-smoke  # Quick smoke test (frames_per_step=24)
```

### Run Benchmarks

```bash
# CPU baselines
make bench

# Tetris benchmark (requires tetris.gb ROM and CUDA GPU)
make bench-tetris-gpu

# Full scaling sweep (CUDA)
make bench-gpu
```

### GPU Verification

```bash
make verify-gpu    # PyBoy oracle vs Warp CUDA
make check-gpu     # Fast CUDA smoke test
```

### Run All Checks

```bash
make check         # Format, lint, typecheck, build ROMs, compile kernels, test
```

This is what the pre-commit hook runs. The CPU-only gate completes in under 2 minutes.

## RL Infrastructure

The emulator was built to enable GPU-native RL training on Pokemon Red. While I explored several approaches before setting the project aside, the infrastructure is functional and may be useful to others.

### What's Here

**Three RL algorithms**, all wired up to the GPU emulator:

- **PPO** (sync and async) — most developed, scales to 16k parallel environments
- **A2C** — simpler streaming variant
- **DreamerV3** — full world-model implementation (~5k lines) with RSSM, imagination rollouts, and CUDA replay buffers

**Pokemon Red environments** with quest-aware observations:

- `pokered_packed_parcel_env.py` — multi-modal observations (packed pixels + game senses + event flags), hash-based exploration bonuses, quest-specific rewards (parcel pickup/delivery), curiosity reset on key events
- `pokered_packed_goal_env.py` — goal-template matching via L1 pixel distance
- `pokered_pixels_env.py` — basic pixel observations with frame stacking

**Neural network architectures:**

- NatureCNN (Atari-style, 3 conv layers)
- IMPALA ResNet (deeper, residual blocks)
- Dual-lobe model (CNN for pixels + MLP for game senses + MLP for event flags, fused)

**A five-stage curriculum** with pre-computed savestates:

| Stage | Task                   | Max Steps |
| ----- | ---------------------- | --------- |
| 1     | Exit Oak's lab         | 128       |
| 2     | Return home (outside)  | 128       |
| 3     | Enter house            | 96        |
| 4     | Upstairs at video game | 96        |
| 5     | It's time to go        | 64        |

**Training scripts** in `tools/`:

```bash
# Original sync PPO for Oak's Parcel
uv run python tools/rl_train_ppo_parcel.py

# Async PPO variant
uv run python tools/rl_train_async_parcel.py

# DreamerV3
uv run python tools/rl_train_gpu.py
```

### Earlier experiments

We tried PPO, A2C, and DreamerV3 on the Oak's Parcel delivery quest. DreamerV3 could learn a world model but was sample-inefficient for this shaped problem. PPO with exploration bonuses showed promise on short navigation stages but hit walls on the full quest. Pokemon Red RL remains hard due to long credit assignment and sparse rewards.

The later [Blood PPO and Dyna run](blood/PPO.md) solved parcel delivery from the post-starter save, [Host Kanto RL](blood/KANTO.md) completed all eight badges and the Hall of Fame in 91,232 continuous decisions, and the [Haunted Cartridge Neural Lab](blood/NEURAL_RL_LAB.md) compiled a screen-only 2,220-expert neural policy directly onto an 8 MiB Game Boy ROM that reaches the Hall of Fame from blank SRAM under live `SELECT` takeovers.

## Project Structure

```
gbxcule/
├── src/gbxcule/
│   ├── core/               # Pure logic (ABI, ISA, action codec, signatures)
│   ├── kernels/            # Warp kernels + template system
│   │   └── cpu_templates/  # Instruction templates (alu, loads, jumps, stack, bitops)
│   ├── backends/           # PyBoy oracle, Warp CPU/CUDA, PufferLib integrations
│   └── rl/                 # PPO, A2C, DreamerV3, Pokemon Red envs
│       └── dreamer_v3/     # Full DreamerV3 implementation
├── bench/
│   ├── harness.py          # Benchmark + verification harness
│   ├── tetris_bench.py     # Tetris-specific benchmark
│   ├── roms/               # Micro-ROM generator + suite.yaml
│   └── analysis/           # Scaling plots, summary reports
├── tests/                  # 90 test files (CPU instructions, PPU, RL algorithms)
├── tools/                  # Training scripts, profiling, capture utilities
├── states/                 # Savestates for RL stages
├── configs/                # YAML/JSON configurations
├── history/                # Planning documents (PRD, architecture, milestone plans)
├── ARCHITECTURE.md         # Engineering architecture (detailed)
└── CONSTITUTION.md         # Project principles
```

## Documentation

- [docs/haunted-report/index.html](docs/haunted-report/index.html) — offline interactive Haunted Cartridge studio & 4,947-entry experiment explorer
- [blood/NEURAL_RL_LAB.md](blood/NEURAL_RL_LAB.md) — 2,220-expert on-cartridge neural Hall of Fame ROM (5/5 cold boots, Hopfield + learned latches)
- [blood/NEURAL_HOPFIELD_LAB.md](blood/NEURAL_HOPFIELD_LAB.md) — SM83 Hopfield networks, hard latches vs. MT4, and SRAM episodic memory ablations
- [blood/NEURAL_COMPACT_ARCH.md](blood/NEURAL_COMPACT_ARCH.md) — compact table-driven 512-expert SM83 linker (44/448 banks)
- [blood/HAUNTED_HOF.md](blood/HAUNTED_HOF.md) — 204-expert C.1 threshold-MoE Hall of Fame ROM (15/15 cold boots)
- [blood/KANTO.md](blood/KANTO.md) — host Blood CUDA RL full-Kanto Hall of Fame (91,232 continuous decisions)
- [blood/CUDA_LIVE.md](blood/CUDA_LIVE.md) & [blood/NO_PYTORCH.md](blood/NO_PYTORCH.md) — GB10 `sm_121` CUDA/PTX emulation & zero-PyTorch native PPO benchmarks
- [blood/README.md](blood/README.md) & [blood/PPO.md](blood/PPO.md) — pure Blood CPU/CUDA emulator & Oak's Parcel RL
- [ARCHITECTURE.md](ARCHITECTURE.md) — full engineering architecture and tech stack decisions
- [history/prd.md](history/prd.md) — product requirements document
- [history/](history/) — milestone plans, epic breakdowns, development history

## Acknowledgments

- [CuLE](https://arxiv.org/abs/1907.08467) (Dalton et al, NVLabs) — the original GPU-accelerated Atari emulation paper that inspired this project
- [PyBoy](https://github.com/Baekalfen/PyBoy) — trusted reference emulator used as the oracle
- [NVIDIA Warp](https://nvidia.github.io/warp/) — Python framework for JIT-compiling to CUDA kernels
- [Peter Whidden's Pokemon RL](https://www.youtube.com/watch?v=DcYLT37ImBY) and [drubinstein's Pokemon RL Experiment](https://drubinstein.github.io/pokerl/) — inspiration for the Pokemon Red RL goal
- [PufferLib](https://github.com/PufferAI/PufferLib) — vectorized environment framework used for CPU baselines
