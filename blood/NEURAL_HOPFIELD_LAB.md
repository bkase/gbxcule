# Learned latches and Hopfield memory on the SM83

**Use the 64-expert `transfer` build to start joint training and keep the 32-expert `lean` build as the PP regression control.** Both run from an FF-filled cartridge. Both choose Down on all 863 empty-PP observations across the two Wave 2 development traces. The smaller model also attacks on all 12 nonzero tens-digit controls. The larger model matches more held-out Kanto screens and 26 of 29 Center departure actions.

The most useful result for long runs is that a few exact bits and a graded sense of recency solve different problems. The 32 hard cells leave 5,244 unavoidable next-screen errors on the archived trajectory. Preserving the **magnitudes** of 32 slow MT4 cells driven by the same pulses leaves just 43. The hard cells hold a strong post-Cut signal over thousands of identical screens where a high-threshold MT4 readout goes quiet. Keep both kinds of information in the next experiment.

The short native runs test execution, interruption and cost. Progress and phase measurements below are offline replays of **other policies'** trajectories. No badge, successful cabin exit, autonomous healing or full-Kanto completion is claimed for a new model. The [ledger](../tools/haunted_neural/experiments.jsonl) contains the exact counts, sums, hashes, confusion matrices and failed ablations. All fitting and emulation used CPU only.

## What the cartridge executes

[Integer model](../tools/haunted_neural/model.py) · [trainer](../tools/haunted_neural/train.py) · [linker](../tools/haunted_neural/link.py) · [verifier](../tools/haunted_neural/verify.py)

1. The original C.1 capture produces 138 unsigned `OBS_V2c` bytes. These encode 90 tile samples, 20 HUD samples, 24 visible sprite bytes, the previous action, takeover release and two display features. A sparse one-hot neural layer adds up to eight signed ternary table entries per neuron and compares with a learned threshold. Its outputs are a bipolar address **h**, two binary gates per memory bit and a write decision. Each learned address bit is shared by the ROM, SRAM and expert paths.
2. The recurrent layer is a hard-gated GRU. For each cell, `z = set OR reset`, `candidate = 2*set - 1` and `m' = z*candidate + (1-z)*m`. Set wins ties. Hold is a bit copy. Cold memory is all minus ones. There are 2 or 4 packed recurrent bytes. Separate scratch and diagnostic copies are included in the footprint below.
3. ROM retrieval ranks learned keys by dot product with **h**, with the lowest slot winning ties. Binary rows use the XNOR count via `H - 2*popcount(query XOR key)`. Each work bank starts with a 256-byte popcount page. Keys are packed low bit first and compiled into XOR immediates. Sparse rows subtract the signed dot from the constant support of 16, yielding twice the mismatch count. Zero weights emit no instructions. The selected eight signed values are residual action logits.
4. Top-1 is hard attention. Top-2 keeps two indices and approximates a two-way softmax at beta = ln(2)/2. For score gaps 0, 2, 4 and at least 6 the second weight is 2/4, 1/4, 1/4 and 0. The signed sum rounds down by arithmetic shift. Both raw vectors, the mixture and both indices are observable at commit.
5. Private SRAM holds the last 32 or 64 accepted embeddings in a ring. A read computes the minimum Hamming distance and the distances to the last two writes. Invalid addresses read as distance H+1. A learned additive classifier on these three one-hot distances emits one of four contexts. The learned write gate determines whether this query is saved. The read always precedes its own write. Cursor arithmetic, limits and invalid-slot masking implement storage. There is no hash table or equality-triggered gameplay action.
6. Concatenate **h**, **m'** and four bipolar context indicators. The router scores each expert with 24 nonzero trits. A banked pointer dispatches only the highest-scoring expert. Each of its eight outputs has 32 nonzero trits, an integer bias and the ROM residual. The calibrated variants add a learned shared projection of positive latch bits. The largest logit selects the action with stable first-index ties. The linker bounds every accumulator and sign-extends the eight logits for verification.

The actor reads no coordinates, quest state, move IDs or game WRAM. No tile rule, quest script, path search, collision graph, stored action sequence or externally selected expert is linked. The generic operations above are fixed. The screen coordinates, token weights, gates, address vectors, class readouts, routing and action weights are fitted tensors. [Offline supervision](../tools/haunted_neural/data.py) uses map, HP, PP, battle and move metadata for labels and scoring. The Wave 2 visual PP metric uses specific menu and digit positions to label the training examples and score controls. Those label predicates are absent from the model and compiler.

## Training and evaluation split

* **H3 Kanto** supplies 91,232 pre-action screens reconstructed from the archived PPU plus previous action. The archive has no physical takeovers. Its eight counterfactual next-screen matches per decision permit equivalent alternatives to a single demonstrated button. Every fifth contiguous 1,024-step block is reserved, leaving 73,728 fit and 17,504 held-out decisions. Memory advances causally through the entire demonstration, including the observed previous button. These are within-run blocks, with correlated screens across splits.
* **Wave 2** supplies aligned screen logs. The loader checks frames, actions, map and release against the tracked trace files. PyBoy hold22 has 73,111 rows. Its 54,079 pre-Cut rows supplement generic training. Its full sequence supplies gate events. Blood hold18 (59,210 rows) and PyBoy shift 18 (74,066 rows) were used for development comparisons. Neither supplied fitted weights. Model selection saw their results, so they are not blind tests.
* The address layer uses stagewise sign-projected gradients of balanced exponential loss on categorical features. One row in five predicts a demonstrated action. Other rows predict the sign of a dense random teacher projection from a sparse subset of its view. The teacher stays offline. Training stops adding sites when it has a perfect separator. Upper and lower score quantiles from additional fitted rows teach hysteretic set and reset events for the remaining 13 or 29 cells.
* Three cells use sparse event labels. A projected hard-negative hinge fit searches the delay within each 16-step restoration, 1-step depletion or 14-step Cut window. Battle observations teach reset after healing. Visible nonempty menus teach reset after depletion. No loss of Cut was observed in the training trace, producing a constant inactive reset. These gates use discrete projected fitting. Straight-through gradients are used for the experts. This experiment has no end-to-end recurrent backpropagation.
* The primary books and routers see a 32,768-row sample after adding 48 extra copies of each rare depleted-menu example with its demonstrated action. Seven rounds alternate assignment and projection of cluster sums to constant-support ternary keys. Values fit centered action frequencies by least squares with one sample of shrinkage, scaled by 12 and rounded. A ridge initialization and 36 straight-through quantized imitation steps fit each expert. Unused experts receive the pooled fit.
* For `lean` and `transfer`, switch to Top-2 and fit one shared latch readout on pre-Cut hold22. Each active cell competes on its mean conditional cross-entropy improvement over 16 sign-gradient steps. Both fits selected the cell with six active training rows, all demonstrating Down. The learned readout is consequently strong and based on very few independent examples. No button or cell is singled out in the compiler.

## Native timing and memory

The build uses the existing SM83 screen capture, deadline checks, Joypad override and 24-poll schedule. Cold boot resets validity before any stale SRAM can participate. The 8 MiB MBC5 image has header bytes `1B 08 04`. On a physical poll the game receives the real mask with SELECT stripped from `hJoyInput`. Pending work is abandoned. Only a completed Joypad publication updates the latches, ring, previous action and decision counter. The next observation carries the release bit.

Each row below is a **4,800-frame FF cold boot per backend**. Each timing triple gives **commits / peak active M-cycles / peak full M-cycles**. H, L, E and S count address bits, latches, experts and ring slots. B denotes binary keys and T denotes ternary keys with 16 live trits. Banks count 16 KiB expansion banks out of 448 and include the driver.

| Model | H/L/E/S | Keys · top | Banks | SRAM bytes | PyBoy | Blood SM83 |
| --- | --- | --- | ---: | ---: | ---: | ---: |
| small | 64/16/32/32 | 256 B · 1 | 20 | 681 | 170 / 58,478 / 71,190 | 172 / 58,504 / 71,446 |
| sparse | 64/16/32/32 | 256 T · 1 | 19 | 681 | 169 / 55,236 / 67,534 | 172 / 55,299 / 65,926 |
| large | 128/32/64/64 | 512 B · 1 | 41 | 1,585 | 163 / 159,140 / 172,382 | 163 / 161,244 / 173,884 |
| wide | 128/32/64/64 | 512 T · 1 | 38 | 1,585 | 164 / 101,650 / 114,608 | 165 / 101,738 / 114,708 |
| compact | 128/32/64/32 | 256 T · 1 | 36 | 1,073 | 166 / 72,317 / 85,251 | 167 / 81,862 / 90,465 |
| **lean** | 64/16/32/32 | 256 B · 2 | 21 | 716 | 169 / 62,072 / 74,551 | 172 / 60,192 / 73,056 |
| **transfer** | 128/32/64/32 | 256 T · 2 | 37 | 1,108 | 166 / 73,685 / 86,443 | 172 / 75,438 / 86,783 |

The second start uses the lab save at `states/rl_oak_parcel/start.state` and the same challenge. The two backends can see different screens and commit at different times. Parity is against the integer specification on each backend's **own** sequence of captured observations.

| Lab start | PyBoy commits / active peak / full peak | Blood commits / active peak / full peak |
| --- | ---: | ---: |
| small | 174 / 58,446 / 70,069 | 174 / 57,487 / 70,072 |
| sparse | 168 / 48,877 / 61,300 | 168 / 48,846 / 61,300 |
| large | 166 / 159,120 / 171,416 | 166 / 155,422 / 167,740 |
| wide | 168 / 98,139 / 109,990 | 168 / 101,620 / 114,524 |
| compact | 168 / 72,595 / 81,626 | 168 / 72,571 / 81,387 |
| lean | 174 / 60,557 / 71,992 | 173 / 60,430 / 72,053 |
| transfer | 168 / 74,164 / 83,042 | 168 / 74,164 / 83,042 |

**Timing convention.** Exact emulated T-cycle deltas are divided by four. Active adds capture and work slices through the driver leave PC. Full adds all hook execution since the previous commit or physical interruption, including scheduling, retries, publication and the stock 20/25 M-cycle Joypad/idle adjustment. Original game execution between slices is excluded. PyBoy also integrates the ROM attention interval across slices. Blood snapshots at each restore PC because a frame can contain two polls. The ledger reports minima, maxima, integer totals and means. Peaks are observed values on the tested inputs. They do not bound arbitrary unseen screens. A decision spans multiple frames.

**Memory accounting.** The SRAM byte count sums disjoint allocated spans in private bank 4, including alignment within the driver's initialized state, telemetry, 138 captured bytes, working vectors, pending state, scheduler and 12 bytes of peak stack. It excludes holes between pages. For `transfer` the ring occupies 512 bytes at `$A800..$A9FF`, working pages begin at `$A200`, and the stack grows down from `$BFFE`. The total is 1,108 of 8,192 bytes with 411 expansion banks still free. `large` and `wide` use 1,024-byte rings. The key issue at 512 and 1,024 rows is scan time.

### Verification coverage

The deterministic input schedule repeats SELECT, SELECT + Right, SELECT, Start, B and Left every 600 frames. The verifier compares the action, physical mask, release bit, previous action, expert, eight signed logits, all latch bits, retrieval indices and values, three episodic distances, context, write decision, cursor, validity and last two stored embeddings. On physical polls it checks that published memory and the decision counter remain frozen. The PyBoy audit tests additionally compare every valid ring slot with the reference and check the whole ring for speculative changes at every non-commit return. They check register, WRAM, VRAM and OAM preservation and compare screen capture against the independent decoder.

Blood builds a temporary CPU-only copy with a trap on reads and writes of WRAM including the echo region while an expansion bank is mapped. Injected read and echo-write negative controls each trigger that trap. All 92 measured runs completed with **zero mismatched decisions out of 9,907 and zero guarded WRAM violations**. The sweep includes all 32 combinations of H, key type, K and attention width on both backends. Each sweep run starts cold for 2,400 frames. Writes and wraps count committed data, and the two SELECT columns count polls.

| Series | Backend | Runs | Decisions | Writes | Wraps | Releases | SELECT | SELECT + Right |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Main | PyBoy | 14 | 2,353 | 2,028 | 49 | 448 | 5,782 | 1,568 |
| Main | Blood | 14 | 2,368 | 2,164 | 54 | 448 | 5,929 | 1,568 |
| Sweep | PyBoy | 32 | 2,569 | 2,179 | 38 | 512 | 6,080 | 1,792 |
| Sweep | Blood | 32 | 2,617 | 2,352 | 44 | 512 | 6,784 | 1,792 |

The cold `transfer` runs reached 8 experts and 9 winning keys on PyBoy, 11 experts and 14 keys on Blood. Verification covers executed paths. Full-archive inference uses 61 experts and 204 keys. The short cold runs cannot establish parity for every possible game state.

## Hard latches versus MT4

For a controlled comparison both updates consume the same trained pulses in {−1, 0, +1}. MT4 uses `clip(round_away(q * rate / 256) + 254 * pulse, -127, 127)`, with the longest band assigned to the three supervised channels. Clipping makes a pulse force the appropriate extreme. This isolates retention from the quality of the detector. It is a matched MT4 ablation, separate from a replay of the original Wave 2 weights.

| Rates, longest first | Value after 100,001 quiet updates following one Set | First quiet step at or below 64 |
| --- | --- | --- |
| Hard gate | +1 at full scale in every cell | No decay |
| Standard 240, 224, 192, 128 | 8, 4, 2, 1 | 11, 6, 3, 1 |
| Slow 254, 248, 224, 128 | 64, 16, 4, 1 | 63, 22, 6, 1 |

The quantized decay has nonzero fixed points. **Reading MT4 at q > 0 reproduces every hard bit** on the Kanto archive and the same event scores on the other traces. A read at q > 64 tests whether a strong signal survives. The hard gate makes full strength independent of elapsed time. Neither mechanism repairs a missed write or an erroneous reset.

Isolated Blood kernels ran 4,096 archived updates per row with zero mismatches. Inputs are the old unpacked state and decoded pulses. This excludes projection, packing, scheduling and policy costs. MT4 code bytes include lookup pages and alignment. A separate 100,003-invocation test checks Set, 100,001 Holds and Reset against the SM83 update.

| Channels | Update | Code bytes | M-cycle range | Total M-cycles |
| ---: | --- | ---: | ---: | ---: |
| 16 | Hard | 144 | 131–161 | 595,280 |
| 16 | Standard | 5,120 | 342–362 | 1,439,968 |
| 32 | Hard | 288 | 262–319 | 1,178,629 |
| 32 | Standard | 5,120 | 680–718 | 2,855,598 |

### What remained distinguishable

A restoration requires higher HP and total PP at constant maximum HP, a full heal, no battle and the same Center. Exit samples are the last row of that visit. The Cut label comes from the lead's move list. The last column restricts post-Cut cabin rows to **exact 138-byte observations also seen before Cut in the same cabin on that trace**. The table measures a high cell, independent of the next button. The 16- and 32-cell nets share the three supervised gate pairs. MT4 rows use q > 64.

| Trace | State | At exit | Post-heal | Empty PP | False on nonempty | Post-Cut cabin | Same-screen post-Cut |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Kanto | Hard | 29/29 | 2,523/2,523 | 148/148 | 0/1,316 | 55/56 | 9/9 |
| Kanto | Standard | 0/29 | 658/2,523 | 148/148 | 0/1,316 | 15/56 | 1/9 |
| Kanto | Slow | 12/29 | 1,945/2,523 | 148/148 | 0/1,316 | 55/56 | 9/9 |
| PyBoy hold22 | Hard | 4/4 | 192/192 | 6/6 | 0/492 | 19,030/19,032 | 15,567/15,568 |
| PyBoy hold22 | Standard | 0/4 | 73/192 | 6/6 | 0/492 | 15/19,032 | 9/15,568 |
| PyBoy hold22 | Slow | 4/4 | 192/192 | 6/6 | 0/492 | 67/19,032 | 24/15,568 |
| Blood hold18 | Hard | 2/2 | 96/96 | 5/5 | 0/485 | 9,047/9,049 | 6,226/6,228 |
| Blood hold18 | Standard | 0/2 | 39/96 | 5/5 | 0/485 | 1,727/9,049 | 969/6,228 |
| Blood hold18 | Slow | 2/2 | 96/96 | 5/5 | 0/485 | 2,156/9,049 | 1,207/6,228 |
| PyBoy shift 18 | Hard | 2/2 | 88/88 | 858/858 | 0/1,355 | 3,632/3,634 | 2,229/2,230 |
| PyBoy shift 18 | Standard | 0/2 | 36/88 | 858/858 | 0/1,355 | 15/3,634 | 10/2,230 |
| PyBoy shift 18 | Slow | 2/2 | 88/88 | 858/858 | 0/1,355 | 67/3,634 | 25/2,230 |

There were zero premature Cut highs on the four traces. The healing bit was already high two steps before 2 of 29 Kanto restorations. Repeat Center visits at full health lack a verifiable restoration label. Long post-Cut loops give many correlated rows from a single teaching event per run.

**Failed fits.** Hold22-only exponential loss missed all four hold22 restorations, all five Blood depleted rows and the Blood teaching window. The subsequent two-trace fit still missed all 9,049 Blood post-Cut rows when every unseen token had negative weight. At variable positive coordinates, retaining negative weights only for observed hard negatives and assigning unseen values zero restored 9,047. The remaining two errors come from the delay between acquisition and visible evidence. These comparisons are recorded as `initial_gate` and `phase` with model `closed`.

### Full-trajectory aliasing

For every exact key (current OBS plus the indicated memory), the oracle chooses one of eight buttons. Label errors sum the minority demonstrated actions per key. Screen errors sum the number of rows outside the largest counterfactual next-screen coverage per key. Lower is better. A near-unique state can be excellent at separating this one history while generalizing poorly. This table is an empirical alias bound, independent of whether the trained policy can decode that state.

The H3 controls use eight projected grid samples and four Q8.8 EMA bands with shifts (1,2,3,4) or (1,3,5,7). They are offline reference features only. The matched MT4 rows expose all signed bytes. Ring rows append the learned four-way context. Empty here means a battle with at least one depleted known move, a broader population than the visible selected-PP metric above. The last four columns report screen errors in overlapping subsets.

| Memory | Unique keys | Label errors | Screen errors / 91,232 | Empty / 12,675 | Centers / 6,024 | Cabin / 702 | Ship / 1,981 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| No memory | 46,428 | 15,197 | 7,240 | 479 | 809 | 108 | 161 |
| H3 standard | 79,658 | 3,152 | 819 | 252 | 69 | 2 | 18 |
| H3 slow | 87,282 | 1,007 | 248 | 142 | 8 | 0 | 10 |
| 16 standard | 87,226 | 1,321 | 414 | 27 | 48 | 3 | 9 |
| 16 slow | 89,264 | 691 | 204 | 14 | 19 | 0 | 3 |
| 16 hard | 53,111 | 12,566 | 5,795 | 429 | 579 | 88 | 135 |
| 16 hard + ring | 59,067 | 10,547 | 4,725 | 366 | 505 | 66 | 103 |
| 32 standard | 89,780 | 471 | 98 | 7 | 13 | 0 | 2 |
| 32 slow | 90,490 | 249 | **43** | 4 | 3 | 0 | 1 |
| 32 hard | 56,339 | 11,490 | 5,244 | 370 | 523 | 87 | 131 |
| 32 hard + ring | 62,025 | 9,648 | 4,309 | 313 | 464 | 66 | 101 |
| 32 hard + H3 slow | 87,402 | 975 | 240 | 135 | 8 | 0 | 10 |

Thresholding the 32 standard and slow channels at 64 leaves 4,470 and 4,485 screen errors respectively. Much of the advantage comes from exposing multilevel values. A 32-byte state also has eight times the storage of 32 packed bits.

## Did the network use the memories?

The first two columns count exact imitation and equivalent next screens out of 17,504 held-out H3 rows. Routes and winning keys count the entire 91,232-row replay. The last columns count **Down** on visibly depleted PP, including repeated screens. Up also changes the selection. The split is fixed across models.

| Model | Exact | Equivalent | Routes | Keys | H3 / 148 | Blood / 5 | PyBoy shift / 858 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| small | 7,400 | 11,500 | 32 | 254 | 9 | 0 | 513 |
| sparse | 7,431 | 11,847 | 32 | 248 | 16 | 1 | 846 |
| large | 8,279 | 12,142 | 61 | 476 | 12 | 3 | 393 |
| wide | 8,289 | 12,061 | 61 | 351 | 10 | 0 | 293 |
| compact | 8,294 | 12,023 | 61 | 204 | 8 | 1 | 286 |
| lean | 7,395 | 11,535 | 32 | 254 | 148 | 5 | 858 |
| transfer | 8,262 | 12,076 | 61 | 204 | 147 | 5 | 858 |

On the four archived North2 stalled menus, `lean` and `transfer` both chose Down 4/4 times from cold memory. Changing just the tens glyph to show 10, 20 or 30 PP turned off the learned depletion gate 12/12 times in both. **Lean attacked 12/12, transfer attacked only 3/12.** Transfer still chose Down nine times. The readout can get a button wrong even with correct memory. Transfer chose Up once in the H3 depletion set, giving 148/148 selection changes. The historical shifts contain many duplicates and do not establish successful recovery if every attack is exhausted.

The next experiment intervenes on the same trained policy without refitting it. `no_latch` and `no_ring` zero their input channels. `leaky` uses the standard MT4 high-threshold read. `no_rom` zeros the eight retrieved logits. Top-1 keeps the calibrated shared projection. Departure counts use the last in-Center action at each actual exit after restoration. The three event columns count next-screen matches on the whole demonstration, including fit rows.

| Actor | Intervention | Held exact | Held equivalent | Post-heal / 2,523 | Departure / 29 | Post-Cut cabin / 56 |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| lean | Full | 7,395 | 11,535 | 2,029 | 11 | 40 |
| lean | No latch | 7,099 | 11,459 | 1,504 | 0 | 30 |
| lean | Leaky | 6,986 | 10,914 | 1,267 | 0 | 28 |
| lean | No ring | 7,032 | 11,534 | 2,088 | 27 | 37 |
| lean | No ROM | 6,650 | 11,570 | 1,891 | 26 | 35 |
| lean | Top-1 | 7,359 | 11,468 | 2,021 | 11 | 40 |
| transfer | Full | 8,262 | 12,076 | 1,797 | 26 | 30 |
| transfer | No latch | 6,758 | 11,235 | 1,860 | 8 | 28 |
| transfer | Leaky | 7,593 | 11,416 | 1,863 | 26 | 25 |
| transfer | No ring | 7,171 | 11,454 | 1,918 | 26 | 20 |
| transfer | No ROM | 8,176 | **12,286** | 2,174 | 25 | 30 |
| transfer | Top-1 | 8,247 | 11,984 | 1,973 | 26 | 20 |

For `transfer`, clamping just the corresponding trained bit low changed 78 actions on 2,797 Center rows with the healing bit high, 142 on 148 depleted rows and 18 on 56 post-Cut cabin rows. On the long Blood and PyBoy post-Cut loops it changed only 284/9,049 and 177/3,634 actions respectively. A persistent signal is insufficient to teach the route home. The 64-expert fit has 173 nonzero latch-to-router and 3,094 latch-to-expert weights, plus 51 and 397 from the ring context. Removing the ROM term improves held screen coverage by 210 while losing 86 exact buttons. A learned confidence gate on the value residual is worth testing.

## ROM retrieval and tile sabotage

The controlled sweep fits every book on the same 16,384 H3 training rows. It measures **retrieved values alone** against 4,096 held-out decisions. For timings it replaces the book in the frozen `small` or `large` network and runs the complete cartridge. These books differ from those of the main fits. For each noisy query, select exactly 11, 22 or 33 distinct sites of the 110 grid and HUD bytes, zero alternate selected sites and replace the others with random bytes. Sprites, previous action and display features remain intact. A random replacement can equal the original. This is a controlled corruption test, separate from an actual human takeover.

H is the address width. S is the number of nonzero weights per key, with S = H for binary. Attention means are PyBoy M-cycles rounded to one decimal. The full peaks and banks in this table are for Top-1. The ledger gives both top widths on both CPUs with integer cycle totals. Exact counts compare clean retrieved actions to the teacher. Retention counts measure whether the **winning index** stayed the same at 10%, 20% and 30% corruption, each out of 4,096.

| H | S | K | Banks | Mean Top-1 | Mean Top-2 | Full PyBoy | Full Blood | Exact 1 / 2 | Retained at 10 / 20 / 30% |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 64 | 16 | 64 | 18 | 5,289.8 | 6,090.1 | 51,117 | 53,134 | 1,338 / 1,367 | 2,600 / 1,938 / 1,524 |
| 64 | 64 | 64 | 18 | 6,670.1 | 7,632.1 | 51,845 | 55,134 | 1,466 / 1,461 | 2,751 / 2,131 / 1,769 |
| 64 | 16 | 256 | 19 | 20,696.4 | 21,882.4 | 66,206 | 66,088 | 1,463 / 1,432 | 2,143 / 1,403 / 1,044 |
| 64 | 64 | 256 | 20 | 26,053.1 | 27,550.0 | 77,724 | 71,436 | 1,545 / 1,542 | 2,400 / 1,763 / 1,306 |
| 64 | 16 | 512 | 21 | 41,157.7 | 42,819.9 | 86,425 | 86,633 | 1,413 / 1,459 | 1,987 / 1,270 / 846 |
| 64 | 64 | 512 | 22 | 51,948.8 | 54,308.9 | 99,299 | 97,227 | 1,500 / 1,507 | 2,292 / 1,526 / 1,088 |
| 64 | 16 | 1024 | 25 | 82,019.2 | 84,388.2 | 127,332 | 127,664 | 1,472 / 1,504 | 1,796 / 998 / 641 |
| 64 | 64 | 1024 | 26 | 103,489.4 | 107,174.8 | 148,673 | 148,899 | 1,595 / 1,624 | 2,131 / 1,356 / 916 |
| 128 | 16 | 64 | 35 | 5,220.7 | 6,000.2 | 77,552 | 79,786 | 1,342 / 1,349 | 2,757 / 2,053 / 1,583 |
| 128 | 128 | 64 | 35 | 12,497.6 | 13,452.8 | 85,686 | 82,759 | 1,469 / 1,478 | 3,003 / 2,477 / 2,123 |
| 128 | 16 | 256 | 36 | 20,605.4 | 21,783.3 | 87,510 | 93,854 | 1,467 / 1,392 | 2,452 / 1,722 / 1,347 |
| 128 | 128 | 256 | 38 | 49,400.3 | 50,930.2 | 121,736 | 121,687 | 1,547 / 1,554 | 2,814 / 2,300 / 1,813 |
| 128 | 16 | 512 | 38 | 41,131.0 | 42,706.8 | 113,568 | 114,401 | 1,471 / 1,427 | 2,188 / 1,482 / 1,103 |
| 128 | 128 | 512 | 41 | 98,693.0 | 101,439.3 | 171,289 | 171,130 | 1,580 / 1,572 | 2,603 / 1,971 / 1,535 |
| 128 | 16 | 1024 | 41 | 82,019.4 | 84,380.1 | 154,556 | 155,317 | 1,489 / 1,510 | 1,870 / 1,119 / 743 |
| 128 | 128 | 1024 | 47 | 196,965.8 | 200,991.0 | 261,328 | 270,394 | 1,658 / 1,682 | 2,549 / 1,827 / 1,342 |

At K = 1,024 the amortized Top-1 costs were 80.10 M-cycles per 16-trit key, 101.06 per 64-bit binary key and 192.35 per 128-bit binary key. The popcount table is cheap, but every byte still needs a query load, XOR, lookup and accumulation. The 128-bit binary book at K = 256 retained 1,813 winners under 30% noise against 1,347 for the sparse alternative, at 49,400.3 versus 20,605.4 mean retrieval cycles. Top-2 changed clean accuracy in both directions. The most accurate stand-alone read, 1,682/4,096, used 128-bit binary Top-2 at K = 1,024 and spent 200,991.0 M-cycles just reading memory. Only 703 of its 1,024 distinct keys won on these clean queries.

### Classical attractors

The same learned address prefixes feed both methods. Fit K clean bipolar centroids, then train a symmetric zero-diagonal classical network with projected Hebbian correlation `sign(PᵀP)`. Update neurons sequentially, retaining the previous sign on zero field, for four sweeps. Assign the relaxed state or the raw modern query to its closest key. Each pair gives **classical / modern** agreement with the clean nearest-centroid label on 4,096 held-out screens. This target favors modern retrieval on clean inputs. The last column measures **one** isolated SM83 sweep in Blood across 256 queries, with zero parity errors. It excludes the encoder and nearest-key readout.

| N | K | Clean | 10% | 20% | 30% | One sweep M-cycles |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 16 | 3 | 3,598 / 4,096 | 3,466 / 3,698 | 3,374 / 3,465 | **3,333** / 3,274 | 1,138 |
| 16 | 8 | 2,357 / 4,096 | 2,060 / 3,294 | 1,936 / 2,867 | 1,821 / 2,569 | 924–938 |
| 32 | 3 | 3,730 / 4,096 | 3,609 / 3,794 | 3,556 / 3,640 | 3,477 / 3,495 | 4,322 |
| 32 | 8 | 2,106 / 4,096 | 2,099 / 3,397 | 2,087 / 3,010 | 2,074 / 2,749 | 3,492–3,506 |

The single classical win was 59 extra correct assignments at N = 16, K = 3 and 30% corruption. Even there relaxation changed 18,024 bits relative to the clean inputs versus 11,145 before relaxation. Better cluster recovery can coincide with worse reconstruction. The 8-pattern runs show substantial interference.

## Live episodic memory

A learned write neuron predicts whether the next screen changes fewer or as many visible bytes as the training median, with a write threshold fit at the 15th score percentile. On the Blood and shifted PyBoy trajectories it accepted 57,019/59,210 and 71,091/74,066 queries. Live cartridge runs include rejected writes, wrapping and physical interruption.

For contrastive read training, make four possible endings of a real prefix. Keep the natural sequence, repeat the final observation six times, alternate two adjacent observations three times, or replace the last observation by a shuffled query. Each class uses 4,096 training prefixes and 2,048 held-out prefixes. The read logits are summed quantized log counts with a Laplace prior. The augmented ablation fits on all four corruption levels and scales logits by 3 instead of 4 to limit clipping. Only the final query is corrupted. The first four score columns count correct classifications out of 8,192. The last four give clean true positives out of 2,048 per class.

| Address / slots | Fit | Clean | 10% | 20% | 30% | Natural | Repeat | Alternate | Displaced |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 64 / 32 | Clean | 6,620 | 3,830 | 3,643 | 3,353 | 1,455 | 1,972 | 1,283 | 1,910 |
| 128 / 64 | Clean | 6,705 | 3,817 | 3,675 | 3,336 | 1,507 | 1,972 | 1,304 | 1,922 |
| 128 / 32 | Clean | **6,765** | 3,830 | 3,684 | 3,367 | 1,515 | 1,972 | 1,339 | 1,939 |
| 128 / 32 | Augmented | 5,165 | 5,176 | 5,172 | **4,336** | 759 | 1,975 | 632 | 1,799 |

On actual releases, score displacement by any change of map or position since the previous archived decision. This proxy can count ordinary motion and miss a human action that returns to the same position. The 128-bit, 32-slot read caught 43/70 moved Blood releases with 18/87 false alarms and 3/5 moved PyBoy releases with 1/3 false alarms. Augmentation reduced those counts to 32/70 with 12/87 and 1/5 with 1/3. Repeated or alternating screens are candidate loop symptoms. Legitimate menus and transitions can produce the same pattern. The classifier feeds the MoE and has no hardwired escape behavior.

## Recommended next training run

1. Start with `transfer`, 32 ring slots and a 256-row sparse book. Keep `lean` as a smaller reference for the PP counterfactual. For a full-Kanto actor, add a small bank of slow signed recency channels alongside the packed event gates. Expose their magnitudes to the router. The 43-error result is an oracle bound on a trace and requires validation under policy drift.
2. Train the value contribution with a learned gate and include a separately retrained no-ROM control. Only increase K after a learned coarse router can reduce the rows scanned per query. Reserve binary retrieval for a smaller candidate set if key stability under corruption matters.
3. Jointly optimize the hard cells, write gate and actor on long causal rollouts with imitation and RL. Mix clean, corrupted, sticky and actual physical-release trajectories. Count false alarms on ordinary menus. Include positive and negative PP digit pairs and successful post-Cut departures from fresh trajectories. Measure real returns, progression and recovery from identical initial machines across independent schedules.
4. Keep the C.1 deployment boundary and use privileged data only in the offline scorer or training critic. Re-run native parity and timing after re-quantization. The work here did not use the shared GPU.

## Reproduction

The native tests and verifier need the clean US `red.gb`, the repository fixtures and the Blood compiler. The base is `e355056`. Recorded versions are Python 3.11.14, NumPy 1.23.3, PyBoy 2.6.1 and Blood 0.0.21 (584b0f4c). The compiler checks the clean ROM's SHA-256. Only the seven [trained checkpoints](../tools/haunted_neural/checkpoints/) are distributed with this code. A second single-threaded CPU fit reproduced all seven NPZs byte for byte.

```bash
export PATH="$HOME/.blood/bin:$HOME/.local/bin:$PATH"
export CUDA_VISIBLE_DEVICES="" GBXCULE_SKIP_WARP_WARMUP=1
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
uv sync --frozen
uv run --no-sync python -m tools.haunted_neural.verify
uv run --no-sync python -m tools.haunted_neural.verify tools/haunted_neural/checkpoints/lean.npz --lab
uv run --no-sync python -m tools.haunted_neural.lab native
uv run --no-sync pytest -q tests/test_haunted_neural.py tests/test_haunted_arch.py tests/test_haunted_wave2.py
uv run --no-sync ruff check tools/haunted_neural tools/haunted_arch/blood.py tests/test_haunted_neural.py
uv run --no-sync ruff format --check tools/haunted_neural tools/haunted_arch/blood.py tests/test_haunted_neural.py
uv run --no-sync pyright tools/haunted_neural tools/haunted_arch/blood.py tests/test_haunted_neural.py
```

The default verifier generates `target/haunted_neural/transfer.gb` with SHA-256 `062fe9f9a493679c40a4704d8ba2768250082e08068c249be225804ad95f34a6`. The tests round-trip both IPS and BPS against the source image. Native timings use Blood's instrumented SM83 CPU. Isolated kernels use the existing H3 host harness built by g++ with the CUDA runtime header removed.

Training and offline experiments additionally require two local caches. `H3` contains `ram.npy`, `actions.npy` and `matches.npy` from [the scaling study](HAUNTED_SCALING.md). `W2` contains the uncompressed `cutP_hold22.npy`, `cutB_hold18.npy` and `cutP_18.npy` logs from [Wave 2](HAUNTED_WAVE2.md). The tracked Wave 2 trace summaries alone lack the full screen history. The ledger's first row fingerprints the reconstructed inputs. The lab loads fitted NPZs in the output directory first, falling back to the versioned files. Run the commands sequentially because native and sweep share a temporary runner path.

```bash
export H3=target/haunted_h3 W2=target/haunted_wave2_work
uv run --no-sync python -m tools.haunted_neural.train
uv run --no-sync python -m tools.haunted_neural.lab offline
uv run --no-sync python -m tools.haunted_neural.lab native
uv run --no-sync python -m tools.haunted_neural.lab sweep
cat target/haunted_neural/{offline,native,sweep}.jsonl > target/haunted_neural/experiments.jsonl
cmp target/haunted_neural/experiments.jsonl tools/haunted_neural/experiments.jsonl
```

The 510 JSONL entries comprise 290 offline records, 28 main native records and 192 sweep records. Filter by `kind`, then `model` and `trace` for policy diagnostics, or `bits`, `support`, `k`, `top` and `backend` for the timing sweep. The `cost` and `native` records include the generated ROM digest. Use `total / commits` for unrounded per-decision mean costs.
