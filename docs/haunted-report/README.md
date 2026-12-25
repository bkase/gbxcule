# Haunted Cartridge studio

Open [the interactive report](index.html) directly in a browser. The HTML includes the map, the observation samples, all the replay coordinates, the notebooks’ measurements and four silent film excerpts. It uses no server, CDN or browser storage. The links to source files and full-length films assume the repository layout.

## Explore the recordings

- **Cold boots** compares the same milestone across the 15 [release runs](../../blood/HAUNTED_HOF.md). Choose a CPU, input schedule and blank SRAM fill. Pick a row, scrub the milestones or jump directly to a badge. The takeovers menu shows the first autonomous decision after each hold. The extra Erika, Sabrina and Victory Road windows only ran on Blood with 00 SRAM. These are emulated tests of scripted inputs. Physical hardware remains untested.
- **Play the route** follows the periodic Blood SM83 boot on 00 SRAM. The atlas also contains all 13 [Wave 1](../../blood/HAUNTED_EXPERIMENTS.md) training swarms and three power-on recordings. GPU lanes start from separate archive states. The MT4 student and the Hall of Fame threshold policy have different training histories. Only the latter supplies the 15-run result.
- **LCD archive** shows native-resolution crops of 27 real PyBoy screens, including the induction after the first save. Its clock belongs to the PyBoy periodic 00 boot. The Blood transcript supplies a separate clock for the route, held inputs and release observations.
- **Cartridge** opens at ROM bank $100, where the ninth bank bit matters. The release map reads byte counts and the goal dispatch table directly from the hash-checked image. The [W2 sweep](../../blood/HAUNTED_ARCH_LAB.md) reports allocated bank counts for synthetic MT4 models. The cycle chart separates active work from the full driver cost. The expert selector uses measured routing histograms.
- **Timing** replays the two commits bounding each of the 120 periodic Blood holds and every intercepted poll between them. Compare the physical mask with the forwarded hJoyInput, then inspect OBS_V2c at the next commit. The separate per-frame cycle slicer and illustrated screen sampler use the H4 fixture.
- **Takeover** follows Ghost 07 on Route 1. Human button events pull it three tiles west, ending at frame 16,718. It passes through the original tile again at 16,827. The coordinates are external measurements. The policy cannot read them.
- **Show ghosts** hides or reveals the overlays. **PyBoy grayscale** uses the emulator’s four display levels at native and integer zoom. The initial palette tints the same pixels. Pan with a pointer or arrow keys, zoom with the buttons, or jump directly to an area. **All Kanto** fits all 36 connected outdoor maps.
- **How far each checkpoint played** loads four separate frozen Blood policies. The three earlier runs end at their training horizons. The fourth reaches the Hall of Fame. All four start in Oak’s Lab from the same save. These are archived evaluations of individual trained policies. The H4 cold-boot demonstration ends at Oak’s Parcel.
- Select an experiment, outcome or metric in **Run explorer**. Expand a record for the notebook, line number and original fields. Several observations can come from one experiment. The count of rows is not a trial count. Export saves exactly the filtered records.

### What the tiles represent

[The decoder](../../tools/haunted_viz/kanto.py) checks the US Red SHA-256, follows the cartridge’s map header and bank tables, and places exterior maps using their actual connection offsets. Each map block indexes a 4 × 4 grid of 8 × 8 background tiles. It decodes both bitplanes directly from the tileset. A step on the coordinate grid is 16 pixels. Interior rooms, forest and caves have separate coordinate systems. The overview places interiors at district centers. The follow camera uses the real local coordinate. Trails connect only adjacent movements within a map in the Hall of Fame film. An out-of-bounds coordinate during a warp has no marker. The exact entry remains in the timeline and the film lingers on the next valid sample.

The atlas preserves the static backgrounds. Water and flowers use their ROM frame, and moving NPCs and temporary object edits are absent. The mosaic shows the live display, including those changes. The CPU tests compare 360 visible tile IDs per scene with live VRAM at three stationary camera positions. They also compare the pixel data for the static tiles.

## Reproduce the films

Run from the repository root with the clean local US `red.gb`, the locked uv environment, FFmpeg with libx264, FFprobe and the DejaVu Sans and Mono fonts. The renderers use CPU PyBoy and software video encoding. They neither train a policy nor invoke CUDA. The generated ROM, frame buffers and full films stay under the ignored `target/` directory.

### Eight badges to the Hall of Fame

A normal report rebuild uses the committed recordings and the tracked logs. To **refresh** the release assets, point the commands below to a local [Hall of Fame campaign](../../blood/HAUNTED_HOF.md#reproduce-the-release) directory. The renderer reads `haunted_hof_red.gb` and `evidence/blood-periodic-00.out.zst` (requires the `zstd` command) or its uncompressed original `blood-periodic-00.out`. Refreshing the page also uses the release manifest, the 15 run JSON files, the movie JSON and the milestone PNGs.

```sh
uv sync --frozen
export CUDA_VISIBLE_DEVICES="" SDL_VIDEODRIVER=dummy SDL_AUDIODRIVER=dummy
export HAUNTED_HOF_DIR=target/haunted_hof
uv run python -m tools.haunted_viz.render_hof_atlas --hof "$HAUNTED_HOF_DIR"
uv run python -m tools.haunted_viz.build_report --hof "$HAUNTED_HOF_DIR" --journey
```

The film starts with 13 cuts, one for each recorded training swarm. The left map groups lanes by district. The four local views show the rooms with the most stored samples. The second chapter follows the Blood periodic run, including the League retries. It accelerates stationary play, stops on measured events and slows down at selected takeovers. The input mask and location reflect the current observer sample. The expert and active cost belong to the last completed decision. The full game continues to run between samples.

- The renderer writes `target/haunted_viz/kanto_hof_journey.mp4`, `hof_atlas_full.png` and `hof_swarm_learning.png`. Use `--stills` to render just the two PNGs. The movie’s `.ffprobe.json` records a full decode and its `.json` links source milestones to movie frames. `--output` selects a different directory.
- The reader checks the release hash, flag changes, decision counter across wraps, cycle sums, expert counts, forwarded masks and release bits against the [Hall of Fame ledger](../../tools/haunted_arch/measurements_hof.jsonl). Only records of kind `cold` count toward the release totals. The earlier candidate, partial checkpoints and diagnostic continuations remain searchable.
- `--journey` uses the film and matching sidecar to embed two clips. Pass an explicit MP4 path for a different output directory. `--hof` alone refreshes the atlas and screen exhibits. The raw transcript, game ROM and full movies stay local.

### Earlier H4 films

```sh
uv sync --frozen
export CUDA_VISIBLE_DEVICES="" SDL_VIDEODRIVER=dummy SDL_AUDIODRIVER=dummy
uv run python -m tools.haunted_viz.render_ghost_mosaic
uv run python -m tools.haunted_viz.render_kanto_trails
uv run python -m tools.haunted_viz.build_report --capture
```

The first command after setup builds [the H4 fixture](../../tests/fixtures/haunted_coldboot), runs 16 independent emulators and writes a 4 × 4 mosaic. Each starts at frame zero from an in-memory ROM with FF-filled SRAM and no save or initial state. The sampler uses seed 2, capture frame 20 and scale 0.17. The hard-coded seed list controls only the external interventions. The film features 16 successful schedules chosen after a timing pilot. All won the rival battle and delivered. The independent [32-schedule stress test](../../blood/HAUNTED_COLDBOOT.md) documents failures and timing sensitivity.

Eight bursts per lane are fixed before power-on. They include direction changes, menu presses, SELECT with other buttons and neutral SELECT holds. The verifier checks live input priority, memory and register restoration, and recomputes committed decisions with the integer reference. The scorer reads progress flags only after emulation. The film labels show the latest committed expert and cumulative full driver cost per decision. Aggregate FPS divides all emulated frames shown so far by the longest elapsed wall time since the first worker started, including probe overhead. This rate depends on the machine and process scheduling.

- Use `--jobs` for CPU concurrency and `--reuse` to re-encode an existing capture. The default mosaic samples every eight frames plus each exact terminal frame. The map compresses dialogue and slows at interventions. Both files run at 30 fps and have adjacent `.ffprobe.json` reports from a full decode.
- The default directory is `target/haunted_viz/`. It contains `capture.json`, `laneNN.npz`, raw `laneNN.gray` screens, `lane00.json` observation samples, `ghost_swarm_16_mosaic.mp4`, `kanto_ghost_trails.mp4`, `kanto_atlas.png`, `mosaic_sabotage.png`, `mosaic_delivery.png`, `trails_sabotage.png` and `trails_return.png`.
- The verified ROM at base `4ea6315` has SHA-256 `4a94dcf1f1b2a4d7b74ad6a2807e2dd65efdcbbcb464eaa49c80e4d8937a8349`. A normal report rebuild preserves the embedded footage. Use `--capture` only to refresh the full H4 exhibit after rendering both films at the default timing. Use `--no-clips` for a smaller copy with no embedded video.

### Rebuild the Blood evaluation sequence

The default report preserves the four archived replays. Regeneration from the original files is optional. The [Kanto notebook](../../blood/KANTO.md) documents each checkpoint. The importer checks the checkpoint digests against that notebook and the full Hall of Fame trace against its published SHA-256. Only positions, event steps and provenance are retained in the report.

```sh
archive=target/kanto
uv run python -m tools.haunted_viz.build_report \
  --kanto "$archive"/finalrun/kanto_eval.trace.json \
  --history "$archive"/cascade/kanto_eval.trace.json \
            "$archive"/thunder/kanto_eval.trace.json \
            "$archive"/celadon/kanto_eval.trace.json
uv run python -m tools.haunted_viz.render_kanto_trails --stride 96 \
  --trace "$archive"/cascade/kanto_eval.trace.json \
          "$archive"/thunder/kanto_eval.trace.json \
          "$archive"/celadon/kanto_eval.trace.json \
          "$archive"/finalrun/kanto_eval.trace.json
```

This produces `training_generations.mp4`. Each Blood chapter names the archive node that supplied its training history. The encoder includes every badge step even when the stride would have skipped it.

## Bring in new runs

### Notebook and JSONL records

```sh
uv run python -m tools.haunted_viz.build_report
```

The builder imports all 151 [Wave 1](../../tools/haunted_wave1/experiments.jsonl), 131 [Wave 2](../../tools/haunted_wave2/experiments.jsonl), 554 [architecture](../../tools/haunted_arch/measurements.jsonl), 110 [Hall of Fame](../../tools/haunted_arch/measurements_hof.jsonl), 510 [Neural Hopfield Arch](../../tools/haunted_neural/experiments.jsonl) and 1,987 [Neural RL Hall of Fame](../../tools/haunted_neural_rl/experiments.jsonl) objects (3,443 tracked JSONL records total). Each tracked row retains its full source object under `values`, including arrays. The builder also reads Markdown tables and identified findings in `blood/*.md` and optional live records in `target/haunted_experiments/*.jsonl`. Rerun as the trainer appends lines, then reopen or reload the report. A partial final line produces a warning. A malformed complete line reports the path and line number.

Use one JSON object per line. Fields such as `wave`, `name` or `experiment`, `generation`, `seed`, `status`, `success`, and numeric metrics are recognized. Nested numeric fields retain their dotted paths. Unscored rows stay **Measured**. Use an explicit `status` or boolean `success` when judging a particular badge or other goal. Per-seed parcel records from [the evaluation tool](../../tools/eval_haunted_rom.py) can use a delivery frame or null. Use `--experiments PATH` to choose a different log directory and `--output PATH` for a separate copy. The HTML itself is the source template. The builder replaces only its JSON data block and escapes markup in imported text.

Throughput comparisons retain the workload and start state. The fresh 32K results are 3,471,363 FPS for [emulation](../../blood/CUDA_LIVE.md) and 140,403 SPS for [native PPO](../../blood/NO_PYTORCH.md). The PyBoy baseline is a separate Tetris benchmark. The notebooks lack comparable PokeRL, cloud LLM and power measurements.

### Trajectories

```sh
uv run python -m tools.haunted_viz.build_report \
  --trace target/haunted_experiments/*.npz --output target/haunted_viz/live.html
uv run python -m tools.haunted_viz.render_kanto_trails \
  --trace target/haunted_experiments/*.npz --out target/haunted_viz/live
```

- Supply time-major NPZ arrays or JSON columns `map_id`, `x`, `y` with shape `[time]` or `[time, lane]`. Use Red movement coordinates and `-1` for the pre-map boot interval. Optional `frame` or `step`, `generation`, `sabotage` and `paused` or `select` can be scalars, time vectors or matching arrays. The timestamp must increase within each lane and generation. NPZ loading disables pickle.
- JSON can instead contain a list of rows, a `trace` or `rows` array grouped by `lane` or `env_id`, or a `traces` list of column objects. Kanto’s `mask` is a badge bitset. The importer never treats it as controller input. The studio’s own NPZ captures carry a distinct JOYP schema.
- Generations play in numeric order. The interactive map keeps the reference runs and adds a selection for each new group. Use `--focus` with a one-based lane index and `--stride` in source ticks. The report already contains the visited interior tilesets. New rooms and the video renderer require the local source ROM.

### Later cartridges

Use a fresh output directory for a new compatible checkpoint. Supply its compiler settings via `--policy-seed`, `--capture-frame` and `--sampling-scale` (zero for greedy). The optional `--rom` must match the binary reproduced from that checkpoint so the read-only instrumentation can use the correct symbols. Set `--goal` to 0 for the parcel, 1–8 for a badge count or 9 for the Hall of Fame. Set `--frames` to a suitable limit. A time limit stays visible as such. These goals are stopping conditions, not evidence that a given checkpoint can reach them.

```sh
uv run python -m tools.haunted_viz.render_ghost_mosaic --out target/next_viz \
  --checkpoint "$CHECKPOINT" --rom "$ROM" --goal 1 --frames "$FRAME_LIMIT"
uv run python -m tools.haunted_viz.render_kanto_trails --out target/next_viz
uv run python -m tools.haunted_viz.build_report \
  --trace target/next_viz --output target/next_viz/report.html
```

The H4 capture verifier assumes the existing 24-poll ABI and a 16-bit monotonic decision counter. For longer histories or a new ABI, use exported position traces. Storage for the raw screens grows with the number of frames divided by the sampling stride.

## Check the studio

Set `HAUNTED_HOF_DIR` as above to exercise the staged transcript and renderer too. The offline release tests run without an installed ROM.

```sh
GBXCULE_SKIP_WARP_WARMUP=1 uv run python -m pytest -q tests/test_haunted_viz.py
uv run ruff check tools/haunted_viz tests/test_haunted_viz.py
uv run pyright tools/haunted_viz tests/test_haunted_viz.py
```
