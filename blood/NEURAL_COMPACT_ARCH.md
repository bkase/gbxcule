# Compact C.1 neural cartridge

The lossless Badge 3 build frees **240 expansion banks**. Adding 512 compact experts to that image still leaves **294 of 448** free. The new experts are a seeded capacity benchmark. Earning the remaining badges and the Hall of Fame requires trained weights.

| Image | Experts | Banks used | Free | Fine keys per memory expert |
| --- | ---: | ---: | ---: | --- |
| Landed `249d7e7` | 85 | 351 | 97 | 64 × 70 |
| Repacked | 85 | 111 | 337 | 64 × 70 |
| Compact benchmark | 512 | 44 | 404 | 16 × 32 |
| Repacked with all new directories installed | 597 | 154 | 294 | Both layouts |

All four images are 8 MiB. Bank counts measure the expansion span above the 64 original banks. The two formats have different row budgets. The 44-bank result uses 8,192 fine prototypes, 512 individual 24×32×8 ternary MLPs, 32 persistent latches, all four slow MT4 bands and a 32-slot episodic ring.

## Measured outcomes

I ran the original, repack and 597-expert image independently from FF SRAM. For this comparison the 597-expert build leaves the transition into the new directories disabled. Every build produced the same commit digest and the same active and full timing statistics on each schedule. The [measurements](../tools/haunted_neural_kanto/measurements.json) include ROM hashes, counts, frame indices and cycle totals.

| First committed frame | PyBoy hold22 | Blood CPU SM83 hold18 |
| --- | ---: | ---: |
| Brock | 133,804 | 142,280 |
| Misty | 962,405 | 974,153 |
| Cut in lead moves | 1,492,850 | 1,392,955 |
| Lt. Surge | 1,592,708 | 1,623,441 |
| Route 9 | 1,607,742 | 1,651,964 |
| Route 10 | 1,648,172 | — |
| Rock Tunnel | 1,696,488 | — |
| Frame limit | 1,750,000 | 1,830,000 |
| Decisions verified per image | 63,224 | 65,928 |
| SELECT alone / SELECT + Right polls | 19,185 / 19,191 | 20,028 / 20,037 |

**Two requested outcomes remain open.** The landed [Blood trace](../tools/haunted_neural_rl/traces/confirmB_hold18.npz) ends on Route 9. The repack does too. The original and the first timing-equivalent repack also matched at 3,000,000 frames over 108,349 commits. Exploratory Blood continuations from power-on to 12,000,000 frames, one continuing the scheduled takeovers and one releasing all buttons after 1,830,000, stayed at Route 9 (14,15). Those longer diagnostics used the earlier repack before clearing unused bank padding. Only the two recorded frame limits above are release regression tests. The Blood full peak also exceeds the 108,000 target by 5,550 M-cycles. It occurs in the original prefix at frame 157,860 after a late display capture has to retry. Tightening the scanline cutoff changed a later commit frame. The release preserves timing.

| Image / backend | Active mean | Active max | Full mean | Full max |
| --- | ---: | ---: | ---: | ---: |
| All three Badge 3 builds / PyBoy | 68,709.81 | 91,516 | 80,866.96 | 107,661 |
| All three Badge 3 builds / Blood | 68,370.67 | 99,023 | 80,395.09 | 113,550 |
| Active 512 / PyBoy | 38,693.95 | 47,839 | 46,802.80 | 61,260 |
| Active 512 / Blood | 38,004.93 | 42,458 | 46,344.48 | 52,856 |

Both timers use hardware T-cycle counters divided by four. Active sums capture and computation slices through driver leave. Full includes the intervening Joypad and DelayFrame hooks and register restoration. A physical takeover discards the speculative pass. The nominal 24-frame budget is 421,344 M-cycles. These are measured peaks on the listed streams. The cartridge's coarse DIV meter is recorded separately.

The active 512 tests use the same 4,800-frame [challenge](../tools/haunted_arch/bench.py) on both backends. PyBoy made 171 commits through 134 distinct experts, wrote 83 slots and wrapped twice. Blood made 172 commits through 98 experts, wrote 105 slots and wrapped three times. Each saw 32 release observations. The two emulators have different poll schedules. NumPy and batched PyTorch independently matched each emulator's own captures, including logits, expert, sampled action, next RNG, 128 state bytes and ring. A separate injected microbenchmark exercises a real transition gate and every single hybrid ID 85 through 596 on SM83. Injection is confined to tests.

## Reproduce on CPU

Use a local clean US Red image at `red.gb`. The linker checks SHA-256. All ROMs, patch files and binaries stay under `target/haunted_neural_kanto/`. The Blood compiler is needed for the native guard. The temporary workspace contains only the CPU core and the test runner.

```bash
export PATH="$HOME/.blood/bin:$HOME/.local/bin:$PATH"
export CUDA_VISIBLE_DEVICES="" GBXCULE_SKIP_WARP_WARMUP=1
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
uv sync --frozen
uv run --frozen python -m tools.haunted_neural_kanto.repack
uv run --frozen python -m tools.haunted_neural_kanto.scale
uv run --frozen python -m tools.haunted_neural_kanto.torch_model
uv run --frozen pytest -q tests/test_haunted_neural_kanto.py
uv run --frozen ruff check tools/haunted_neural_kanto tests/test_haunted_neural_kanto.py
uv run --frozen pyright tools/haunted_neural_kanto tests/test_haunted_neural_kanto.py
```

The scale command also builds the guarded runner. To build it separately use `uv run --frozen python -m tools.haunted_neural_kanto.guard`. Run the longer regressions with the following commands.

```bash
for backend in pyboy blood; do
    uv run --frozen python -m tools.haunted_neural_kanto.verify "$backend" --original
    uv run --frozen python -m tools.haunted_neural_kanto.verify "$backend"
    uv run --frozen python -m tools.haunted_neural_kanto.verify "$backend" --extended
done
```

The default frame limits check recorded measurements. Pass `--frames 3000000` to extend a schedule. Each profile checks its original input bytes, the landed action, latch, release, expert, DIV and gameplay telemetry, and recomputes the full model and sampler from captured bytes. The commit digest includes the frame, status and counters, both expert bytes, all state, logits, RNG and OBS_V2c. The packer also round-trips both BPS and IPS against the source image. Use `badge3.gb` to play. Its BPS is 1,819,305 bytes and its IPS is 1,822,292 bytes.

## Hardware boundary

The only actor input is the 138-byte OBS_V2c screen capture plus private SRAM in bank 4. The inherited driver installs MBC5 header `1B 08 04`, resets transient state on boot, and holds a sampled action for the existing 24-frame cadence with seed 61 and scale 0.17. Holding SELECT pauses, strips SELECT from hJoyInput and forwards the other buttons. The next autonomous observation sets byte 135. The release never publishes a tentative action, RNG, latch, recency or episode write during a takeover. All-zero, all-FF and seeded random battery fills give equivalent startup behavior. Invalid ring slots are ignored until written.

The [Blood guard](../tools/haunted_neural_kanto/guard.py) disables fast register runs, traps scalar reads and writes in C000–FDFF including the echo, and traps DMA from C0–FD while mapped into the expansion or fixed Joypad trampoline. Both clean ROMs completed with zero guarded traps. Seven fault injections per ROM exercise direct loads/stores, indirect echo reads, indirect writes, CB, WRAM DMA and echo DMA. Each must trap at the expected PC. Scoring reads of map, position, moves and badges occur in the evaluator, outside the emulated policy. The actor has no quest logic, route solver or collision data.

## Two SM83 layouts

[repack.py](../tools/haunted_neural_kanto/repack.py) keeps the trained 14-expert Wave 2 prefix, learned event gates, two hard Hopfield directories and the sparse ternary readouts. The 71 larger experts each retain all 64 keys. Sorting the key columns together with their tokens lets the scan read contiguous observation runs. POP BC streams two ROM tokens in three M-cycles while interrupts are masked. The code restores the private stack before any call, deadline or exit. Each comparison takes six cycles regardless of a match. Row padding reproduces the original 632-cycle similarity, the ten-cycle improvement penalty and both old bank crossing costs. The first matching maximum wins. Three experts share a key bank and three share readout pages at low-byte offsets 0, 64 and 128. Four otherwise empty prefix banks hold key slabs. The total is 65 + 2 + 24 + 24 − 4.

[link.py](../tools/haunted_neural_kanto/link.py) implements the compact path. The low five latches index a directory of 16 experts. Every candidate scores 16 categorical matches plus six times the number of equal latch bits, at most 208. Only the winner loads its slab into private scratch in six restartable 192-byte chunks. Its 16 fine prototypes compete on 32 matches. Both stages use hard top-one modern Hopfield recall with stable ties. There is no scan over all installed directories.

| Offset in the 1,152-byte slab | Bytes | Contents |
| --- | ---: | --- |
| 000 | 256 | 24×32 up weights in groups of three trits |
| 100 | 64 | 32×8 head in groups of four trits |
| 140 | 32 | Feature columns |
| 160 | 32 | Ring write bits stored as bytes and alignment |
| 180 | 512 | Categorical key rows |
| 380 | 128 | Sixteen 24-trit value vectors packed into page numbers |
| 400 | 128 | Per-row AND and OR masks for 32 signed latch commands |

Offsets are hexadecimal. A bank holds 13 slabs plus its copy code. The three shared banks contain memory and fine recall, directory dispatch, and the MLP. The standalone driver adds one more bank. The MLP lookup pages return local three-trit or four-bit dot products. The SM83 sums eight partials for every unit, thresholds at zero and forms all eight signed logits at gain three. Dot magnitudes are bounded by 24 and 32, and final logits are in [−96,96].

The state layout reserves bytes 0–1 for the old gate. Bytes 2–5 contain the new 32 bits in little-endian order. Bytes 6–37 are signed recency. A pulse forces ±127 and HOLD rounds the old magnitude times 128, 224, 248 or 254 over 256, ties away from zero. Omit recency with `recency=False`. Bytes 38–42 publish minimum episode distance, fine row, write, cursor and valid count. The ring at AE00–AEFF stores 32 eight-token observations. Distance is categorical Hamming distance to the closest valid slot before writing, with 9 for empty. The key feature space consists of OBS 0–137, raw two's-complement recency bytes 138–169 and distance 170. The ring and recency can therefore change routing and fine recall. Expert telemetry is a little-endian word at A004.

## Wave B training and extension

1. Collect C.1 captures, prior states and ring images at the frontier. Keep a separate positive and hard-negative archive for transfer. Start with the actual Route 9 and Rock Tunnel failures. Fit column indices and categorical prototypes from replay, including episode distance and recency features where informative. Group experts in multiples of 16 up to 512. Context bits 0–4 encode the physical directory index. Gate entries use −1 RESET, 0 HOLD, +1 SET. Validate all destinations before export.
2. Use [model.py](../tools/haunted_neural_kanto/model.py) for the checkpoint schema and pure transition. The seeded `benchmark(16)` is a shape-compatible initializer. Replace its synthetic weights and columns with fitted ones. For QAT use `CompactPolicy(net).transition(obs, state, ring)`. The inputs have shapes uint8 [B,138], int8 [B,128] and uint8 [B,32,8]. The returned Read provides logits, differentiable bits, commands, write and both score matrices for auxiliary losses. The other two results are committed integer state and ring. Train the discrete gates before packing. Treat the returned bytes as detached rollout state.
3. For fast rollouts use `CompactPolicy(net, frozen=True)` under `torch.inference_mode()`. It gathers only the selected directory and expert, with integer weights and exact small FP32 dots. The single-thread CPU microbenchmark measured 252,488 decisions/s at batch 256 on this host, excluding emulation and I/O. Use `Sampler()(logits, seed)` with one integer seed per lane and advance only on autonomous commits. `BadgePolicy(t, w)` covers the whole original model, including unclipped MT4 deltas before addition. `HybridPolicy(t, w, net)` handles mixed replay and `hybrid_step` is its NumPy oracle.
4. Add whole new directories. For continued training call `candidate.restore_prefix(frozen)` after each optimizer step to undo any change to installed parameters including weight decay. Then call `candidate.export().protect(prior_net)`. This verifies all shared columns, old gates, contexts and projections. The SM83 reserves every entry stub even in a partially occupied bank. The regression compares old bank contents and exact native timings across a 32-to-64 expansion. Fully protected directories retain their old destinations. Reserve a trainable frontier group for transitions into later groups.
5. To activate the first new directory, fit a boolean transfer mask of shape [71,64] over legacy memory expert and fine row. Keep all protected rows false. The compiler rejects changes to the confirmed gate expert. A selected row sets all 16 legacy bits and the **following** decision starts compact directory zero. The transition is one-way. The installed compact state lives in disconnected prefix channels and starts at zero. Validate against prior trajectories to catch early transfers. A successful handoff still requires downstream action training.

```python
from pathlib import Path
import numpy as np
from tools.haunted_neural_kanto.model import Net
from tools.haunted_neural_kanto.repack import compile_cart
from tools.haunted_neural_kanto.torch_model import HybridPolicy

net = Net.load(Path("wave_b.npz"))
transfer = np.load("transfer.npy", allow_pickle=False)
cart = compile_cart(Path("target/wave_b.gb"), extension=net, transfer=transfer)
actor = HybridPolicy(cart.tensors, cart.memory, net)
```

For a patch build use `uv run --frozen python -m tools.haunted_neural_kanto.repack --extension wave_b.npz --transfer transfer.npy --out target/wave_b.gb`. Omitting the mask leaves the old policy intact. Run the protected cold boots first, then verify the trained continuation with the hybrid oracle and fresh schedules. Keep outcome labels, map coordinates and inventory on the evaluation side. No GPU, emulator state injection or physical flash hardware was used in the gameplay proofs.
