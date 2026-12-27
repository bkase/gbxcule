# GBxCuLE

**[Play Haunted Neural Red at ghostcart.bkase.app](https://ghostcart.bkase.app/)**.
Bring your own US Pokémon Red ROM. The patch runs in your browser.
Watch the cartridge play, then hold SELECT to take over.

A high-throughput vectorized Game Boy emulator and reinforcement learning stack built in **Blood + Blackwell `sm_121` CUDA**, paired with a **Sharp SM83 neural compiler** that runs full Pokémon Red policies natively on a 1989 Game Boy cartridge.

- **147,850 SPS / 3.55M emulated FPS** live on Pokémon Red across **32,768 parallel Game Boys** on a single NVIDIA DGX Spark GB10 GPU (**90,838 SPS / 2.18M FPS** on a diverged 6-map battle mix).
- **140,403 SPS / 3.37M FPS** full end-to-end **Zero-PyTorch Native Blood+CUDA PPO** training (2.69–3.16× faster isolated PPO loop, 2.5× lower memory, zero Python/PyTorch runtime dependencies).
- **396,828 FPS** on **pure Blood CPU** (92.5× over the original Warp CPU backend).
- **Pokémon Red beaten through the Hall of Fame (`$D5A2 = 1`) three ways**:
  1. **Natively on the 1989 4.19 MHz Sharp SM83 Game Boy CPU** with a **2,220-expert ternary neural network + 16 persistent learned latches + Modern Hopfield recall** packed into an 8 MiB MBC5 ROM (**5/5 cold boots** from blank `FF`/`00` SRAM under periodic sabotage & live `SELECT` human takeovers, **0 game-WRAM accesses**).
  2. **Natively on the 1989 SM83 CPU** with a **204-expert C.1 threshold-MoE ROM** (**15/15 cold boots**, 924/924 human holds recovered, **0 game-WRAM accesses**).
  3. **On Host GPU** with a single frozen recurrent Blood CUDA RL policy (**91,232 continuous decisions**, 0 blackouts).

Adapts [CuLE: GPU-Accelerated Atari Emulation for Reinforcement Learning](https://arxiv.org/abs/1907.08467) (Dalton et al., NVLabs) for Game Boy. Originally bootstrapped with NVIDIA Warp in 5 days ([blog post](https://bkase.dev/posts/cuda-gameboy-emulator)), then rewritten in Blood and `sm_121` CUDA for maximum throughput and on-cartridge SM83 execution.

## Performance

### Blood CPU, `sm_121` CUDA & Zero-PyTorch Native PPO (Pokémon Red, DGX Spark GB10)

All Pokémon Red benchmarks below run on an NVIDIA DGX Spark (20-core ARM, GB10 `sm_121` GPU, CUDA 13.0) at **24 emulated frames per decision** (8 frames action hold + 16 frames release), with zero-spill 80-register kernels, VBlank regrouping, event-bounded WRAM polling, and PTX-derived `__byte_perm`/`__funnelshift_rc` intrinsics:

| Workload (Pokémon Red, 24 frames/decision) | Envs | Throughput (SPS) | Emulated FPS | Notes |
| --- | ---: | ---: | ---: | --- |
| **Pure Blood CPU** (vs. Warp CPU 4,288 FPS) | 64 | — | **396,828** | **92.5×** over Warp CPU ([blood/README.md](blood/README.md)) |
| **Blood CUDA Live Emulation** (Fresh) | 32,768 | **147,850** | **3,548,400** | PTX-derived CUDA C++ intrinsics ([blood/CUDA_LIVE.md](blood/CUDA_LIVE.md)) |
| **Blood CUDA Live Emulation** (Diverged 6-map mix) | 32,768 | **90,838** | **2,180,112** | 7,281 lanes in battle; bit-exact parity ([blood/CUDA_LIVE.md](blood/CUDA_LIVE.md)) |
| **Full PPO Training — PyTorch + CUDA Graphs** | 32,768 | **137,290** | **3,294,960** | 16 steps × 4 epochs + GAE + AdamW ([blood/CUDA_LIVE.md](blood/CUDA_LIVE.md)) |
| **Full PPO Training — Native Blood+CUDA** (no PyTorch) | 32,768 | **140,403** | **3,369,667** | **2.69–3.16×** faster isolated PPO; 2.5× lower RSS ([blood/NO_PYTORCH.md](blood/NO_PYTORCH.md)) |

### Historical v1 Baseline (Original NVIDIA Warp vs. PyBoy on Tetris)

The original v1 Warp prototype benchmarked Tetris on the same DGX Spark GB10 (24 frames/step, divergent random actions, prior to the Blood + `sm_121` CUDA rewrite):

| Backend           | Best SPS   | Env Count |
| ----------------- | ---------- | --------- |
| **CUDA Warp**     | **17,200** | 16,384    |
| PyBoy + PufferLib | 5,366      | 64        |

## What We've Achieved

### 1. Haunted Cartridge — Pokémon Red Beaten Natively on the 1989 Game Boy SM83 CPU

We compiled self-playing policies directly into an **8 MiB MBC5 Game Boy ROM with 128 KiB SRAM** (`1B 08 04`). The policy runs natively on the **4.19 MHz Sharp SM83 CPU** with **no external host making decisions**, starting from a **blank battery (`FF` or `00` SRAM)** with no save state.

- **Strict C.1 Screen-Only Inference**: The cartridge policy reads only 138 bytes of `OBS_V2c` (9×10 downsampled screen tiles, HUD/dialogue glyphs, OAM sprites, previous action, and takeover release bit) plus private SRAM bank 4. Blood's active scalar+DMA bus guard verified **zero reads or writes to Pokémon Red's WRAM (`$C000–$DFFF`) or echo RAM** across every verified run (with deliberately invalid negative controls trapped).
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

### 2. Full-Kanto Hall of Fame with Host Blood CUDA RL

A single frozen recurrent policy trained with Blood CUDA RL (2,048-state GPU archive, 262,144-location Dyna world model, battle-aware scout, and recurrent distillation) completed **all of Pokémon Red in one continuous run** from the Oak's Lab save:

- **All 8 Badges + Elite Four (Lorelei, Bruno, Agatha, Lance) + Champion + Hall of Fame (`$D5A2 = 1`)** in **91,232 continuous decisions** (160 battle victories, 387 knockouts, 134 maps visited, zero party blackouts, Lv. 63 Venusaur & Lv. 27 Kangaskhan).
- Independently verified on CPU: all 91,232 greedy actions and final WRAM matched byte for byte with no intermediate saves, scripted inputs, or overrides (deterministic from the post-starter save; generalization to other starts remains untested).
- See [blood/KANTO.md](blood/KANTO.md) for the full milestone timeline, verification proof, and video reproduction guide.

### 3. Oak's Parcel from Pure Reinforcement Learning

A Blood CUDA PPO + Dyna policy trained from the post-starter save delivered Oak's Parcel in **256/256 sampled episodes** and **256/256 greedy repeats** of the same deterministic start (median 509 sampled / 518 greedy decisions, zero demonstrations or overrides). See [blood/PPO.md](blood/PPO.md) for the full recipe and verification commands.

## How It Works

GBxCuLE is organized into four tightly verified layers:

### 1. Pure Blood Core & Verification CLI (`blood/gbxcule_core/`, `blood/gbxcule_cli/`)

A zero-allocation vectorized DMG/MBC5 emulator written in Blood with three selectable timing profiles (Warp parity, PyBoy parity, and cycle-accurate SM83 delayed-`EI`), plus an optional hardware bus guard that traps any policy read/write/DMA to Pokémon Red WRAM or echo RAM while an expansion bank is mapped.

### 2. Blackwell `sm_121` CUDA Backend & Zero-PyTorch Native PPO (`blood/gbxcule_cuda/`, `blood/gbxcule_rl_native/`)

Each GPU thread simulates one complete Game Boy across up to **32,768 parallel environments** in flat strided GPU memory:

- **80-register, zero-spill CUDA interpreter** with VBlank regrouping, event-bounded WRAM loop skipping, previous-decision HALT/instruction scheduling, and PTX-derived `__byte_perm` / `__funnelshift_rc` bit ops.
- **Fused C.1 screen extractor (`gbxcule_haunted.cu`)** computing 138-byte `OBS_V2c` directly from GPU VRAM/OAM under stochastic sticky actions, physical sabotage, and `SELECT` takeovers.
- **Zero-PyTorch Native PPO (`gbxcule_ppo_native.cu`)** using cuBLAS + fused CUDA GAE/clip/AdamW kernels driven directly from Blood with zero Python, PyTorch, or ATen runtime dependencies.

### 3. Haunted Cartridge SM83 Neural Compiler (`src/gbxcule/rl/haunted_sm83.py`, `tools/haunted_neural*/`)

Patches a clean 1 MiB US Pokémon Red ROM into an **8 MiB MBC5 + 128 KiB SRAM** cartridge (`1B 08 04`):

- Hooks Pokémon Red's joypad routine in ROM0 so real physical keys always win, `SELECT` pauses the ghost and is stripped from `hJoyInput`, and cold boot resets private SRAM bank 4 across `00`, `FF`, or random battery fills.
- Compiles quantized ternary (`{-1, 0, +1}`) MLPs, persistent binary latches, and packed Modern Hopfield key-value tables into banked SM83 code and ROM tables — verified bit-for-bit against PyTorch, NumPy, PyBoy, and guarded Blood SM83.

### 4. Micro-ROM Differential Harness & Legacy Warp Template Backend (`bench/`, `src/gbxcule/kernels/`)

All emulator backends (PyBoy oracle, Warp CPU/CUDA, Blood CPU, and Blood `sm_121` CUDA) are verified in lockstep against **23 license-safe micro-ROMs** (`ALU_LOOP`, `CB_BITOPS`, `FLOW_STACK`, `TIMER_IRQ_HALT`, `EI_DELAY`, `MBC1/3/5`, `PPU_WINDOW`, `PPU_SPRITES`, `JOY_DIVERGE_PERSIST`, etc.). On mismatch, `bench/harness.py` writes a hermetic repro bundle. The original v1 LibCST-generated NVIDIA Warp backend remains under `src/gbxcule/kernels/` for reference and regression checks.

## Quick Start

Requires [uv](https://docs.astral.sh/uv/), the [Blood](blood/README.md) toolchain (for Blood CPU/CUDA builds), and a local clean US Pokémon Red ROM (`red.gb`, not included).

### Build the Playable Neural Hall of Fame Cartridge

```bash
export PATH="$HOME/.blood/bin:$HOME/.local/bin:$PATH"
export CUDA_VISIBLE_DEVICES="" GBXCULE_SKIP_WARP_WARMUP=1
uv sync --frozen
uv run --frozen python -m tools.haunted_neural_rl.native release
# Writes local target/haunted_neural_red.gb (+ .bps and .ips patches)
# Load in any MBC5 + 128 KiB SRAM emulator with a blank battery; hold SELECT to take over.
```

### Build the Haunted Neural Red homepage

After building the cartridge, run `uv run --no-sync python tools/haunted_site/build.py`
and open `target/haunted-site/index.html`. Drop a clean US `red.gb` to patch it
in the browser. The page works offline. See the [site guide](tools/haunted_site/README.md)
for the optional film, standalone download and browser tests.

### Build & Benchmark Blood CPU, `sm_121` CUDA & Native PPO

```bash
# Pure Blood CPU & GB10 CUDA emulator + tests (see blood/README.md for full options)
blood/build_rl.sh
uv run --no-sync python tools/bench_blood_live.py prepare
uv run --no-sync python tools/bench_blood_live.py fresh --num-envs 32768
uv run --no-sync python tools/bench_blood_live.py ppo

# Oak's Parcel RL evaluation & video (see blood/PPO.md)
uv run --no-sync python tools/eval_blood_parcel.py --episodes 256
```

### Replay a tool-assisted route from cold boot

[AlphaGlitch](tools/alphaglitch/README.md) runs Pokémon Red from frame zero,
preserves battery RAM through power cycles and forks CUDA states for parallel
input search. Supply a local US `red.gb` and use PyBoy 2.6.1 for verification.

```bash
blood/build_tas.sh
CUDA_VISIBLE_DEVICES='' uv run --no-sync python tools/alphaglitch/verify_pyboy.py
flock /tmp/t3-gb10-gpu.lock uv run --no-sync python tools/alphaglitch/test_parity.py --suite parity
flock /tmp/t3-gb10-gpu.lock uv run --no-sync python tools/alphaglitch/test_parity.py --suite benchmark
```

### Open or Rebuild the Offline Interactive Report

Open [docs/haunted-report/index.html](docs/haunted-report/index.html) directly in a browser, or rebuild it offline from the tracked ledgers:

```bash
CUDA_VISIBLE_DEVICES="" uv run --frozen python -m tools.haunted_viz.build_report
```

### Legacy v1 Warp Commands

```bash
make setup           # Install Python dependencies
make roms            # Generate 23 micro-ROMs
make verify-smoke    # Lockstep PyBoy vs Warp CPU check
make verify          # Full CPU verification against PyBoy
make bench           # Benchmark CPU backends on micro-ROMs
make check           # Format, lint, typecheck, build ROMs, test
```

## RL Infrastructure

GBxCuLE includes both the active **Blood CUDA + Haunted SM83 RL stack** and the earlier **Warp RL baselines**:

- **Blood CUDA + Native PPO / Dyna / Kanto Archive** (`blood/gbxcule_rl_native/`, `tools/rl_train_blood_parcel.py`, `tools/kanto*`): Scales to 32,768 parallel environments; solved Oak's Parcel (256/256) and full Kanto Hall of Fame (91,232 continuous decisions).
- **Haunted SM83 Neural RL & Hopfield Labs** (`tools/haunted_neural_rl/`, `tools/haunted_neural/`, `tools/haunted_neural_kanto/`): Screen-only C.1 `OBS_V2c` GPU training, persistent learned latches, Modern Hopfield associative recall, modular consolidation, and bit-exact SM83 compilation through Hall of Fame.
- **Earlier Warp RL Baselines** (`src/gbxcule/rl/`): Sync/async PPO, A2C, and DreamerV3 (~5k lines with RSSM + CUDA replay buffers) wired to the original Warp Pokémon Red environments.

## Project Structure

```
gbxcule/
├── blood/
│   ├── gbxcule_core/       # Pure Blood vectorized DMG/MBC5 emulator core
│   ├── gbxcule_cli/        # Native Blood CLI (roms, bench, verify-trace)
│   ├── gbxcule_cuda/       # Blackwell sm_121 CUDA interpreter, C.1 extractor & native PPO
│   ├── gbxcule_rl_native/  # Zero-PyTorch standalone Blood+CUDA PPO trainer
│   └── *.md                # Lab notebooks (NEURAL_RL_LAB, HAUNTED_HOF, KANTO, CUDA_LIVE, NO_PYTORCH, PPO)
├── docs/
│   └── haunted-report/     # Offline single-file interactive studio (4,947 entries)
├── src/gbxcule/
│   ├── core/               # Pure logic (ABI, ISA, action codecs)
│   ├── kernels/            # Original v1 NVIDIA Warp kernels + LibCST template system
│   ├── backends/           # PyBoy oracle, Blood/Warp CPU & CUDA backends
│   └── rl/                 # Haunted SM83 compiler/verifier, PPO, A2C, DreamerV3, Red envs
├── tools/
│   ├── haunted_neural_rl/  # 2,220-expert Neural Hall of Fame trainer, packed linker & traces
│   ├── haunted_neural/     # Hopfield, hard latches vs. MT4 & SRAM episodic ring lab
│   ├── haunted_neural_kanto/ # Compact 512-expert SM83 engine (44/448 banks)
│   ├── haunted_arch/       # 204-expert Threshold-MoE Hall of Fame cartridge
│   ├── haunted_viz/        # Tile-atlas video renderers & offline report builder
│   └── *.py                # Blood CUDA benchmarks, parcel/Kanto trainers & verifiers
├── bench/                  # Micro-ROM generator, lockstep harness & scaling benchmarks
├── tests/                  # CPU, CUDA, SM83 bit-exact, WRAM bus-guard & report test suites
├── states/                 # Savestates for RL benchmarks
├── ARCHITECTURE.md         # Original engineering architecture overview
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
- [ARCHITECTURE.md](ARCHITECTURE.md) — engineering architecture and tech stack decisions
- [history/prd.md](history/prd.md) — product requirements document

## Acknowledgments

- [CuLE](https://arxiv.org/abs/1907.08467) (Dalton et al., NVLabs) — the original GPU-accelerated Atari emulation paper that inspired this project
- [PyBoy](https://github.com/Baekalfen/PyBoy) — trusted reference emulator used as the oracle
- [NVIDIA Warp](https://nvidia.github.io/warp/) — framework used for the original v1 template-compiled backend
- [Peter Whidden's Pokémon RL](https://www.youtube.com/watch?v=DcYLT37ImBY) and [drubinstein's Pokémon RL Experiment](https://drubinstein.github.io/pokerl/) — inspiration for the Pokémon Red RL goal
- [PufferLib](https://github.com/PufferAI/PufferLib) — vectorized environment framework used for CPU baselines
