# Haunted Cartridge campaign

The cartridge runs visual classifiers on the SM83. Training uses the supplied
91,232-decision demonstration, including its map layouts and the collision
tables in the local base ROM. A reverse flood over walkable terrain labels
translated 9×10 crops. Demonstrated turns resolve one-way conveyor belts and
raised paths. The linker emits threshold trees, screen predicates and private
goal transitions. Neither game coordinates nor the training memory snapshots
are linked as inputs. The model can only address 138 observation bytes and
12 private bytes. The Blood CPU instrumentation additionally traps data bus
reads and writes to WRAM and its echo while an expansion bank is mapped.

## Five badges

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
