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
