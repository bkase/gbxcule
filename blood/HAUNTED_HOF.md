# Haunted Cartridge · Hall of Fame

**One 8 MiB Red cartridge reached the Hall of Fame in all 15 cold boots.**
The 12 primary runs cover two CPU emulators, two blank SRAM fills and three
input schedules. Three additional Blood runs each added a takeover at a
specific gym or cave. Every run began at frame zero without a battery file
or a save state. A successful run required all eight badges, the final
League victories, map 118 and the first Hall of Fame team at `$D5A2 = 1`.

The cartridge contains SM83 machine code and runs without an attached
computer making decisions. All measurements here were made in Blood's
SM83 profile and PyBoy. A physical cartridge and console remain untested.
The input schedules are deterministic stress tests. They give no guarantee
for arbitrary human play, discarded key items, a new game after the credits
or a previously populated save.

## Release results

The zero-based frame is the first completed emulator tick with the flag set.
In each row both `00` and `ff` fills gave the same frames, decisions, timing
statistics, routes and intervention counts.

| CPU | Pad | Brock | Misty | Surge | Erika | Koga | Sabrina | Blaine | Giovanni | First team |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| PyBoy | Clean | 153073 | 390611 | 669424 | 850777 | 1092931 | 1555360 | 1695856 | 1736225 | 3068052 |
| PyBoy | Fixed | 163112 | 433900 | 731404 | 941943 | 1178811 | 1698836 | 1871648 | 1916965 | 3339672 |
| PyBoy | Periodic | 166866 | 374395 | 629084 | 818604 | 1026636 | 1458623 | 1581844 | 1618816 | 2644738 |
| Blood | Clean | 182525 | 578965 | 901553 | 1066774 | 1266193 | 1576880 | 1710703 | 1751616 | 3277233 |
| Blood | Fixed | 144750 | 360259 | 679092 | 843437 | 1086714 | 1368581 | 1510175 | 1552826 | 3195813 |
| Blood | Periodic | 144518 | 406195 | 660870 | 832214 | 1040443 | 1292280 | 1468728 | 1508210 | 2806054 |

The final League victories below are sampled at the first **decision**
showing each defeat flag (`$D863` through `$D867`, bit 1) on the winning
attempt. Entering Lorelei's room starts a new attempt. Earlier partial
victories do not carry over in the observer.

| CPU | Pad | Lorelei | Bruno | Agatha | Lance | Champion | Attempts | Lead level |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| PyBoy | Clean | 3008391 | 3017097 | 3030220 | 3044684 | 3064065 | 28 | 96 |
| PyBoy | Fixed | 3285481 | 3294187 | 3306946 | 3317738 | 3335685 | 24 | 99 |
| PyBoy | Periodic | 2584441 | 2593146 | 2608038 | 2623686 | 2640751 | 19 | 89 |
| Blood | Clean | 3218835 | 3228310 | 3240014 | 3252822 | 3273246 | 25 | 100 |
| Blood | Fixed | 3140493 | 3149201 | 3161829 | 3173797 | 3191826 | 35 | 100 |
| Blood | Periodic | 2751408 | 2760617 | 2773884 | 2786260 | 2802067 | 27 | 95 |

Active M-cycles count observation and inference slices. The full measurement
also includes driver entry, bank restoration and polls between decisions.
Each human intervention ends at the next autonomous decision. SELECT alone
pauses the ghost. Physical chords pass through with SELECT removed. The
observer checked the forwarded buttons, committed state and release bit.

| CPU | Pad | Decisions | Active mean | Active max | Full mean | Holds resumed | SELECT polls | SELECT + Right polls |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| PyBoy | Clean | 127291 | 10687.51 | 26815 | 21103.49 | 0 | 0 | 0 |
| PyBoy | Fixed | 138488 | 10706.43 | 26707 | 21110.02 | 64 | 795 | 210 |
| PyBoy | Periodic | 109621 | 10672.65 | 26207 | 21119.54 | 112 | 1431 | 378 |
| Blood | Clean | 135991 | 10734.71 | 26649 | 21155.22 | 0 | 0 | 0 |
| Blood | Fixed | 132622 | 10692.55 | 26834 | 21068.07 | 64 | 795 | 210 |
| Blood | Periodic | 116385 | 10704.94 | 39191 | 21094.89 | 120 | 1534 | 406 |

The 15 release runs total 1,877,138 autonomous decisions and 924 resumed
holds. The mean weighted by decisions is **10,696.55 active M-cycles**.
The largest active count is 39,191. On each independent trace the Python
reference recomputed all logits, expert IDs, actions and private state after
execution. The 16-bit cartridge decision counter wraps on every run. The
observer counts completed decisions across wraps.

## What the cartridge sees

The cartridge runs visual classifiers on the SM83. Training uses the supplied
91,232-decision demonstration, including its map layouts and the collision
tables in the local base ROM. A reverse flood over walkable terrain labels
translated 9×10 crops. Demonstrated turns resolve one-way conveyor belts and
raised paths. The linker emits threshold trees, screen predicates and private
goal transitions. Neither game coordinates nor the training memory snapshots
are linked as inputs. The model can only address 138 observation bytes and
12 private bytes. The Blood CPU instrumentation additionally traps data bus
reads and writes to WRAM and its echo while an expansion bank is mapped.

## Development through Koga

Build r used 117 experts and 60 expansion banks. All three input streams
started at frame zero with zero-filled SRAM in each emulator. Frame numbers
are zero-based. The two emulators have different timing and encounter RNG.

| CPU | Input | Brock | Misty | Surge | Erika | Koga | Mean active M through Koga |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| PyBoy | clean | 153073 | 390611 | 669424 | 850777 | 1092931 | |
| PyBoy | fixed | 163112 | 433900 | 736265 | 920908 | 1128748 | |
| PyBoy | periodic | 166866 | 374395 | 629084 | 818604 | 1026636 | |
| Blood | clean | 182525 | 578965 | 901553 | 1066774 | 1266193 | 10764.7 |
| Blood | fixed | 144750 | 360259 | 685451 | 869088 | 1084683 | 10699.9 |
| Blood | periodic | 144518 | 406195 | 660870 | 832214 | 1040443 | 10729.8 |

The early interventions use the W2 cold inputs. The periodic stream adds
another 600-frame intervention every 100,000 frames beginning at 95,000.
Two failures in W2 came from alternating empty moves on Route 3 and trying
to navigate a gym after returning to the Center. Learning Razor Leaf in
place of Growl, keeping that slot through Cut, tracking depleted slots,
recognizing respawn screens and avoiding the wandering gym guide enabled
these runs. Later failures included a blocked item corridor, a conveyor,
the trainer name shifting item receipt text and a blackout in the Tower.

The [experiment ledger](../tools/haunted_arch/measurements_hof.jsonl)
distinguishes development probes from uninterrupted campaigns. A diagnostic
may resume a previous ROM's PyBoy state. Its first sample is the first logged
frame after that start. Only the cold runs count as end-to-end results.
The Safari probes acquired Gold Teeth, traded them at the Warden's house,
and collected HM03 and HM04. The screen policy threw balls only at the
Kangaskhan name in the eastern grass. The first successful probe needed six
admissions after the HM trip. Encounter and catch times vary.

## Saffron through Indigo

The final switch on Victory Road makes a useful test of screen-only control.
A trainer and a wall are both present in the usual place when the 3F
boulder lands on 2F. Walking directly left from the landing tile leaves the
boulder behind. Stage 172 takes the path around its southern side. The
next expert pushes west until the end of the wall is visible. Earlier
stages use the same pattern of pushing in a straight line to a visible
turn, then approaching from a new direction.

The Silph and gym probes found three other ambiguous screens. A door may
look almost unchanged after opening, the Kanto gym assistant can step into
a narrow corridor, and a dialogue over water must take priority over
steering. The policy checks the changed door tile, revisits Viridian Gym
to restore the trainer positions and hands the sea trainer text to the
battle rules. The 3F Silph rival can knock out Venusaur. The party screen
then selects Kangaskhan and its attacks until healing or a blackout.

Build an reached Sabrina in all three Blood cold runs. Clean, fixed and
periodic earned Marsh on frames 1,576,880, 1,407,956 and 1,292,280
respectively. Mean active M-cycles were 10,705, 10,644 and 10,668.
Those runs still stalled on water or in the Cinnabar gym. Subsequent
continuation tests reached eight badges, cleared Victory Road and healed
at Indigo. The ledger retains the earlier failures separately.

## Winning the League

The Indigo shop policy sells TM34 to make bag space and buys a Full Restore.
The League policy uses the automatic heal after a blackout and recognizes
the Center entrance to restart at Lorelei. It keeps the levels gained in
each unsuccessful attempt. The first development run reached the Hall at
level 97. Learning to handle the fifth Cinnabar door uncovered another
problem in an earlier room. When an interaction is interrupted and the
door remains locked, the visible door tile now routes back to the trainer.

The release uses 204 experts, 143 goal pages and 200 of the available 448
expansion banks. It crosses MBC5 bank 255. A clean CPU training run reproduced
the diagnostic ROM byte for byte. Blood recorded the first team at frame
3,277,233 with clean input, 3,195,813 with fixed input and 2,806,054 with
periodic input on zero-filled SRAM. The final decision before each counter
change was in map 118 with all eight badges.

## Recovery trials

The clean stream contains only zeroes. Both stress streams start with
the W2 intro events and the challenge at frame 22,200. Each challenge
holds SELECT for 48 frames, adds Right for 14 and keeps SELECT down for
five more. It also presses Start, B and Left separately. The periodic
stream repeats that challenge every 100,000 frames starting at 95,000.
The fixed stream adds 14 windows from 635,000 to 2,750,000. The exact
raw input is generated before the emulator starts by
[`hof_campaign.pad`](../tools/haunted_arch/hof_campaign.py). The ledger
includes a SHA-256 for each 4,400,000-frame input budget. Both emulators
stop scoring when the first team is recorded.

Timings differ across the CPUs. In PyBoy the fixed interventions included
Saffron Gym, Cinnabar Gym, Viridian Gym, Victory Road, Lorelei and the
Champion. On Blood the periodic run included Silph Co., Cinnabar Gym,
Victory Road and the Champion. The three additional Blood trials each
added one 600-frame window to the fixed stream with zero-filled SRAM.

| Additional window | Map on release | First team | Active mean | Holds resumed |
| --- | ---: | ---: | ---: | ---: |
| Erika, 830000 | 134 | 2856670 | 10697.09 | 68 |
| Sabrina, 1350000 | 178 | 2959910 | 10674.14 | 68 |
| Victory Road, 1641000 | 194 | 2772632 | 10663.77 | 68 |

Candidate az passed the primary matrix but failed two of these extra tests.
The Erika intervention changed subsequent encounter timing. A scrolling
crop at the Route 2 gate skipped a stationary landmark and the policy
kept walking south past the intended exit. The Victory Road intervention
led to a wild Onix interrupting the Strength menu. Release ba recognizes
the moving entrance tile and routes battle dialogue to the shared battle
page before retrying Strength. It passed all three extra tests. The
negative controls in [the CPU tests](../tests/test_haunted_hof.py) also
check that the Blood bus guard accepts private SRAM and traps both a
game WRAM load and a write through its echo.

## Capacity and milestone costs

Each release run uses the same 200 expansion banks at every badge. The
table distinguishes the size of the development build from the cumulative
active cost in the final clean run. Individual development builds include
unfinished work beyond their furthest badge.

| Milestone | Development build | Expansion banks | PyBoy mean M | Blood mean M |
| --- | --- | ---: | ---: | ---: |
| Brock | W2 | 16 | 11041.43 | 11131.30 |
| Misty | W2 | 16 | 11105.43 | 11095.42 |
| Surge | W2 | 16 | 10760.02 | 10880.23 |
| Erika | W2 | 16 | 10760.65 | 10865.11 |
| Koga | r | 60 | 10677.39 | 10764.72 |
| Sabrina | ah | 104 | 10639.23 | 10705.01 |
| Blaine | al | 142 | 10622.59 | 10682.06 |
| Giovanni | an | 147 | 10606.44 | 10664.19 |
| Indigo Center | av | 192 | | |
| First team | ba | 200 | 10687.51 | 10734.71 |

On the clean PyBoy run the observer first saw Lift Key at 874277,
Silph Scope at 895766, Poké Flute at 971627, Gold Teeth at 1110455,
HM03 at 1111757, HM04 at 1118455, Kangaskhan at 1386511 and both field
moves on Kangaskhan at 1388036. Card Key appeared at 1445563 and Secret
Key at 1602292. Victory Road began at 1945063. The Indigo Center and
Full Restore were observed at 1982516 and 1985019. All 15 runs show all
these milestones. The observer only reads game memory for scoring.

## Reproduce the release

Use the local US Red image, the verified 91,232-decision trace and the
repository's CPU toolchain. The first two commands prepare the offline
training data. They can be skipped when the complete H3 replay and
intro examples 0 through 31 are already installed.

```sh
export PATH="$HOME/.blood/bin:$HOME/.local/bin:$PATH"
export CUDA_VISIBLE_DEVICES="" OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
uv run python -m tools.haunted_scaling.replay /path/to/kanto_eval.trace.json
uv run python -m tools.haunted_coldboot.collect --episodes 32
uv run python -m tools.haunted_arch.hof_campaign --jobs 4
uv run python -m tools.haunted_arch.hof_campaign --backend blood --fill 00 \
    --mode erika --mode sabrina --mode road --jobs 3
uv run python -m tools.haunted_arch.hof_movie
```

The build-only option is `--backend build`. All release artifacts go under
`target/haunted_hof/`. Only code and measurement records are tracked.
The 8 MiB image uses MBC5 with 128 KiB battery-backed SRAM. Header bytes
`1b 08 04`, header checksum `14` and global checksum `6fed` were verified.
Both patches applied to the clean input reproduce the ROM byte for byte.

| Artifact | SHA-256 |
| --- | --- |
| Base Red | `5ca7ba01642a3b27b0cc0b5349b52792795b62d3ed977e98a09390659af96b7b` |
| `haunted_hof_red.gb` | `070a67740a6ed10451b0772cdd598bc196838fc529e213574c9ea2733981adf4` |
| `haunted_hof_red.bps` | `4373ae99c55f4903b4b37812ad78dc3f1ca93c559b75156862ed090fa46aeeb5` |
| `haunted_hof_red.ips` | `00cc198bd00c8b102028a17a8b6d2da0983e0df95831a3e9f960372cba75065f` |
| `haunted_hof_coldboot.mp4` | `3b8d3b41abe7b6bdd25c53c069a8721a8687e2058c6cd4c55f6ad155adc90bfa` |

## Video and experiment records

The silent film follows the periodic PyBoy run on zero-filled SRAM. Its
22,747 H.264 frames run for 12 minutes 38 seconds at 30 fps in 640×800
yuv420p. The HUD shows the input mode, most recent completed expert and
active M-cycles, badges and source frame number. The video normally samples
one frame in 180, slows for interventions, victories and induction and
holds milestone stills. No gameplay was skipped in emulation. The measured
run ends on frame 2644738. The recording continues into the induction of
level 89 Venusaur and level 33 Kangaskhan.

The first SELECT example is at 00:36, Koga at 04:29, Giovanni at 06:57,
Victory Road at 07:48, the winning Lorelei fight's end at 11:37, the
Champion's defeat at 12:01 and the first Hall of Fame save at 12:17.
The white fade on the save frame is followed by the induction card at
12:23. The movie's JSON sidecar maps all 27 PNGs in `milestones/` to
source and encoded frame numbers. The streams were checked with ffprobe.

The [JSONL ledger](../tools/haunted_arch/measurements_hof.jsonl) contains
development probes (`diagnostic`), partial measurements (`checkpoint`),
the earlier binary and its runs (`candidate`, `candidate_run`), the
final manifest (`release`), the 15 release runs (`cold`) and the film
(`video`). Filter by kind and ROM hash before aggregating. `hit` and
`rep` in early diagnostics mean fixed and periodic. The `holds` array in
each final row records the first autonomous decision following each hold.
