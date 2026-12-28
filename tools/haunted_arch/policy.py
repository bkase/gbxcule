"""C.1-only policy, private visual memory and supervised training."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .forest import Expert, Leaf, fit, predict
from .gym import PANELS, specialists
from .terrain import DOWN, LEFT, RIGHT, STAGES, UP, A, B, cue, examples, intro_examples

# Offsets in obs || *committed* private SRAM. All transient state is double
# buffered so release from a mid-inference takeover cannot publish stale cues.
PHASE, HASH, REPEATS, SALT, SEEDED, EMPTY, LAST, LANDMARK = range(138, 146)
TRAINER = 147
SIZE = 12
SECOND_BANK = 18
THIRD_BANK = 28
Test = tuple[int, int]
Updates = tuple[Test, ...]


@dataclass
class Rule:
    tests: list[Test]
    name: str
    updates: Updates


@dataclass
class Policy:
    experts: dict[str, Expert] = field(default_factory=dict)
    rules: list[Rule] = field(default_factory=list)
    secondary: list[Rule] = field(default_factory=list)
    east: list[Rule] = field(default_factory=list)
    # Balanced, learned top-level tile split within a terrain goal.
    gates: dict[int, tuple[int, int]] = field(default_factory=dict)
    four_screen_memory: bool = False
    east_start: int = THIRD_BANK
    precheck: bool = False

    # An optional fourth stage dispatches by private goal to independent
    # pages. A page may tail-call a shared specialist, e.g. the battle gate.
    pages: dict[int, list[Rule]] = field(default_factory=dict)
    prelude: list[Rule] = field(default_factory=list)
    early_only: list[Rule] = field(default_factory=list)

    def route(self, tests: list[Test], name: str, *updates: Test) -> None:
        self.rules.append(Rule(tests, name, updates))

    def forward(self, obs: bytes, state: bytes) -> tuple[np.ndarray, int, bytes]:
        if len(obs) != 138 or len(state) != SIZE:
            raise ValueError("expected a compact screen and private memory")
        z = obs + state
        h = 0
        for tile in obs[:90]:
            h ^= tile
            h = (h * 2 & 255) | (h >> 7)
        pending = bytearray(state)
        # Two delayed fingerprints also catch a two-screen oscillation.
        # The full-period byte generator only breaks ties when stuck.
        pending[1] = h
        pending[2] = (state[2] + 1) & 255 if h in (state[1], state[8]) else 0
        pending[8] = state[1]
        if self.four_screen_memory and state[0] >= self.east_start:
            # Four-corner loops in the tunnel can defeat a two-screen check.
            pending[10:12] = bytes([state[8], state[10]])
            if h == state[11]:
                pending[2] = (state[2] + 1) & 255
        elif self.secondary:
            pending[10:12] = bytes(2)
        pending[3] = (state[3] * 5 + 1) & 255
        pending[6] = obs[90]
        pending[7] = state[7] or 1
        if obs[60] != 124:
            pending[9] = 0
        if obs[90] != state[6]:
            pending[4] = pending[5] = 0
        rules = (
            self.secondary if self.secondary and state[0] >= SECOND_BANK else self.rules
        )
        if self.east and state[0] >= self.east_start:
            rules = self.east
        if state[0] in self.pages:
            rules = self.pages[state[0]]
        elif self.prelude:
            if rules is self.rules:
                rules = self.early_only + rules
            rules = self.prelude + rules
        return self._classify(rules, z, pending)

    def _classify(self, rules: list[Rule], z: bytes, pending: bytearray):
        for rule in rules:
            if all(z[i] == v for i, v in rule.tests):
                name = rule.name
                if name.startswith("@"):
                    return self._classify(self.pages[int(name[1:])], z, pending)
                for i, v in rule.updates:
                    pending[i - 138] = v
                break
        else:
            col, cut = self.gates[z[PHASE]]
            name = f"field-{z[PHASE]}-{int(z[col] >= cut)}"
        return (
            predict(self.experts[name], z),
            list(self.experts).index(name),
            bytes(pending),
        )


# Ordered ablations. Each additional route needs every previous segment.
VARIANTS = (
    "direct",
    "bridge",
    "bill",
    "ship",
    "surge",
    "erika",
    "rescue",
    "relay",
    "stable",
    "tunnel",
    "cave",
    "cursor",
)
RELEASE = "cursor"


def train(variant: str = RELEASE, radius: int = 1) -> Policy:
    """Fit field, intro and cursor votes. Calibrate the hard gate on glyphs."""
    stages = VARIANTS[: VARIANTS.index(variant) + 1]
    grind = "bridge" in stages
    bill = "bill" in stages
    ship = "ship" in stages
    surge = "surge" in stages
    erika = "erika" in stages
    rescue = "rescue" in stages
    relay = variant == "relay"
    stable = "stable" in stages
    tunnel = "tunnel" in stages
    blank_mark = 0 if tunnel else 2
    policy = Policy(
        four_screen_memory=rescue,
        east_start=27 if relay else THIRD_BANK,
        precheck=stable,
    )
    experts = policy.experts

    # Derive a balanced binary gate over raw tiles for each visual goal.
    last = 19 if ship else 16 if bill else 12
    for phase in [
        *range(len(STAGES)),
        *range(10, last),
        *([22, 25] if surge else []),
        *(range(28, 38) if erika else []),
    ]:
        terrain, acts = examples(
            phase, radius, bill, surge, tunnel, reject_fades="cave" in stages
        )
        if phase == 2:
            home = intro_examples()[2]
            _, idx = np.unique(home[:, :90], axis=0, return_index=True)
            terrain = np.vstack([home[idx, :90], terrain])
            acts = np.concatenate([home[idx, 138], acts])
        medians = np.median(terrain, axis=0)
        ratio = (terrain < medians).mean(0)
        col = int(ratio.argmax())
        cut = int(np.ceil(medians[col]))
        policy.gates[phase] = (col, cut)
        for index, mask in enumerate([terrain[:, col] < cut, terrain[:, col] >= cut]):
            experts[f"field-{phase}-{index}"] = fit(
                terrain[mask],
                acts[mask],
                seed=88 + phase,
                max_depth=80 if phase >= THIRD_BANK else 26,
            )
    # Train cursor specialists from counterfactual placements of the
    # selection arrow, including slots never picked by the demonstration.
    for name, offset, labels in [
        ("fight", 101, [A, LEFT, UP, LEFT]),
        ("run", 101, [RIGHT, DOWN, RIGHT, A]),
        *[
            (
                f"move-{slot}",
                95,
                [A if i == slot else DOWN if i < slot else UP for i in range(4)],
            )
            for slot in range(4)
        ],
    ]:
        rows = np.full((4, 138), 127, np.uint8)
        rows[np.arange(4), np.arange(offset, offset + 4)] = 237
        experts[name] = fit(rows, np.array(labels))
    for name, action in (
        ("advance", A),
        ("escape", B),
        ("face-up", UP),
        ("face-right", RIGHT),
        ("back", LEFT),
        ("wait", 0),
        ("exit", DOWN),
    ):
        experts[name] = (Leaf(action),)
    noise = np.zeros((256, 138 + SIZE), np.uint8)
    noise[:, SALT] = np.arange(256)
    experts["unstick"] = fit(
        noise, np.random.default_rng(9001).integers(4, 8, 256), trees=1
    )

    _intro(policy)
    _battle(policy, blank_mark=blank_mark)
    _landmarks(policy, grind, bill, ship)
    if surge:
        policy.experts["start"] = (Leaf(3),)
        late = Policy(
            experts=policy.experts, rules=policy.secondary, gates=policy.gates
        )
        if stable:
            # The M of the TM reward appears in this column only at the
            # leader's award in H3 between the captain and the gym exit.
            late.route(
                [(108, 140), (107, 147), (109, 147), (60, 124), (PHASE, 27)],
                "escape",
                (PHASE, 28),
            )
        _vermilion(
            late, erika and not (relay or stable), rescue and not (relay or stable)
        )
        if erika:
            _east(
                Policy(experts=policy.experts, rules=policy.east, gates=policy.gates),
                rescue,
                relay,
                4 if "cursor" in stages else blank_mark,
            )
        if relay or stable:
            # Preserve expert order and bank crossings through the second
            # router. New terrain follows all of the Vermilion experts.
            for phase in range(THIRD_BANK, 38):
                for part in (0, 1):
                    name = f"field-{phase}-{part}"
                    experts[name] = experts.pop(name)
    return policy


def _intro(policy: Policy) -> None:
    route = policy.route
    experts = policy.experts
    # Escape dead ends and two-cell cycles in the intro as well.
    for i in (4, 7, 10, 13, 16, 19):
        route([(PHASE, 8), (110, 9), (REPEATS, i)], "unstick")
    # Top left of the ground-floor table is visible from the aisle.
    for col in range(10):
        for row in (4, 5, 6):
            route(
                [
                    (PHASE, 8),
                    (110, 9),
                    (10 * row + col, 54),
                    (10 * row + col + 1, 56),
                    (44, 1),
                ],
                "face-right",
            )
    route([(0, 16), (43, 20), (44, 20), (54, 16), (14, 54), (15, 56)], "exit")
    for name, rows in zip(["intro", "starter"], intro_examples()[:2], strict=True):
        experts[name] = fit(rows[:, :138], rows[:, 138], trees=5)
    route([(LANDMARK, 0), (110, 0), (10, 127), (60, 127)], "advance", (PHASE, 8))
    route([(21, 128), (22, 129), (23, 130), (24, 131), (15, 119)], "advance")
    route([(PHASE, 8), (0, 102), (10, 102), (20, 102)], "advance", (PHASE, 9))
    # Walk along the visible starter table to the rightmost ball.
    route([(PHASE, 8), (45, 78), (46, 57), (47, 57), (60, 17)], "exit")
    for i in (35, 34, 33, 32):
        desk = [(i, 78), (i + 1, 57), (i + 2, 57), (60, 17 if i == 32 else 13)]
        if i == 32:
            route([(PHASE, 8), *desk, (112, 4)], "advance")
        route([(PHASE, 8), *desk], "face-up" if i == 32 else "face-right")
        route([(PHASE, 9), *desk], "exit")
        route(
            [
                (PHASE, 9),
                (i - 10, 78),
                (i - 9, 57),
                (i - 8, 57),
                (60, 17 if i == 32 else 29),
            ],
            "exit" if i == 35 else "back",
        )
    route([(PHASE, 8)], "intro")
    for anchor in (6, 7, 8):
        route([(PHASE, 9), *cue(anchor, range(90))], "exit", (PHASE, 0))
    route([(PHASE, 9)], "starter")
    route([(5, 124), (15, 124), (25, 124), (35, 124)], "escape")
    route([(1, 132), (2, 147), (3, 146), (4, 132)], "escape")


def _battle(policy: Policy, *, blank_mark: int = 2) -> None:
    route = policy.route
    # Battle controls, with an attempted Leech Seed latch and a last
    # visibly depleted slot. Never infer a move, PP or enemy from WRAM.
    main = [(105, 133), (106, 136)]
    # A fresh controller encountering an existing battle, before any field
    # landmark, fights with the visible loadout.
    route([(LANDMARK, 0), (10, 127), (11, 118), (60, 124)], "advance", (PHASE, 7))
    route([(60, 124), (107, 128), (108, 161)], "advance")
    for phase in (0, 1):
        route([*main, (PHASE, phase)], "run")
    route([(60, 124), (107, 141), (108, 174)], "escape", (TRAINER, 1))
    route([*main, (TRAINER, 1)], "fight")
    route([*main, (PHASE, 5)], "run")
    route([*main, (EMPTY, 1)], "run")
    route(main, "fight")
    # The HUD exposes only the first glyph of each move. EMPTY codes 1,
    # 3 and 4 mark an unavailable attack. Codes 2 and 5 request Growl and
    # Leech Seed after both damaging moves run dry. Compare PP only at
    # the current cursor (blank means disabled, blank + 0 means empty).
    for slot in range(4):
        move = [(62, 124), (72, 124), (95 + slot, 237)]
        if slot:
            # A blank Growl counter also occurs while scrolling. Code 2
            # would request Growl again, oscillating with the first slot.
            # The final variant marks the inaccessible fourth slot. This
            # prevents the ambiguous EO cue from retrying Vine Whip when
            # scrolling through Growl failed, while leaving Cut available.
            mark = blank_mark if slot == 1 else slot + 1
            route([*move, (94, 127), (53, 127)], "move-0", (EMPTY, mark))
        else:
            route([*move, (94, 127), (53, 127)], "move-2", (EMPTY, 1))
        if slot == 1:
            route([*move, (EMPTY, 2), (94, 127), (53, 246)], "move-2", (EMPTY, 5))
        if slot == 2:
            route([*move, (EMPTY, 5), (94, 127), (53, 246)], "move-1", (EMPTY, 2))
        route([*move, (EMPTY, 5)], "move-2")
        route([*move, (EMPTY, 2)], "move-1")
        route([*move, (EMPTY, 1), (73, 130)], "move-2")
        route([*move, (EMPTY, 1), (100, 149), (95, 237)], "move-3")
        route([*move, (EMPTY, 1), (73, 149), (95, 237)], "move-2")
        route([*move, (PHASE, 10), (73, 149)], "move-0", (PHASE, 2), (LANDMARK, 2))
        route([*move, (PHASE, 10), (100, 149)], "move-0", (PHASE, 2), (LANDMARK, 2))
        route([*move, (PHASE, 10), (95, 237), (94, 127)], "move-0", (PHASE, 2))
        route([*move, (PHASE, 10)], "move-0")
        empty = [*move, (94, 127), (53, 246)]
        route([*empty, (73, 149), (95, 237)], "move-2", (EMPTY, 1))
        route([*empty, (100, 149), (95, 237)], "move-3", (EMPTY, 1))
        route([*empty, (95, 237), (73, 139)], "move-2", (EMPTY, 1))
        route([*empty, (95, 237)], "move-1", (EMPTY, 2))
        if slot == 3:
            route([*empty, (EMPTY, 1), (73, 139)], "move-2", (EMPTY, 5))
        if slot >= 2:
            route([*empty, (EMPTY, 1)], "move-1", (EMPTY, 2))
        route(empty, "move-0", (EMPTY, slot + 1))

        # Prefer Vine Whip for selected enemies, including Onix and Staryu.
        for prefix in ("AT", "EO", "NI", "TA", "LT", "ON", "IG", "AN"):
            letter, pair = [ord(c) + 63 for c in prefix]
            for col, name in ((73, "move-2"), (100, "move-3")):
                route([*move, (90, letter), (91, pair), (col, 149), (EMPTY, 0)], name)
        for pair in ((132, 147), (128, 138)):
            route(
                [
                    *move,
                    (90, pair[0]),
                    (91, pair[1]),
                    (73, 139),
                    (SEEDED, 0),
                    (EMPTY, 0),
                ],
                "move-2",
                *([(SEEDED, 1)] if slot == 2 else []),
            )
        route(
            [*move, (63, 147), (73, 139), (SEEDED, 0), (EMPTY, 0), (100, 227)],
            "move-2",
            *([(SEEDED, 1)] if slot == 2 else []),
        )
        route([*move, (63, 129), (73, 130)], "move-2")
        route([*move, (63, 129), (100, 149)], "move-3")
        route([*move, (EMPTY, 1), (73, 149)], "move-2")
        route([*move, (EMPTY, 1), (100, 149)], "move-3")
        route([*move, (EMPTY, 1), (73, 139)], "move-2")
        route(move, "move-0")


def _landmarks(policy: Policy, grind: bool, bill: bool, ship: bool) -> None:
    route = policy.route
    # Both the fossil sprite and the question change after collecting it.
    route(
        [(PHASE, 5), (LANDMARK, 3), (123, 7), (124, 16), *cue(11824, range(90))],
        "face-right",
        (LANDMARK, 4),
    )
    route([(PHASE, 5), (LANDMARK, 3), *cue(11824, range(90))], "advance")
    route(
        [(PHASE, 5), (LANDMARK, 3), (60, 124), *cue(11827, range(95, 110), 5)],
        "advance",
    )
    route([(PHASE, 5), *cue(12085, range(90))], "face-right", (LANDMARK, 4))
    route(
        [(PHASE, 6), (60, 124), (99, 179), (101, 162), (107, 147), (108, 140)],
        "escape",
        (PHASE, 7),
    )
    if bill:
        # Help Bill, operate his PC, then wait for the ticket dialogue.
        # These visible lines have no player-name glyphs.
        for phase, anchors in [
            (11, (21147, 21150, 21156)),
            (12, (21217, 21222)),
            (13, (21333, 21337, 21353)),
            (14, (2438, 2450, 2455)),
        ]:
            for anchor in anchors:
                route(
                    [(PHASE, phase), (60, 124), *cue(anchor, range(95, 110), 5)],
                    "advance",
                    (PHASE, phase + 1),
                )
        for phase in (11, 12, 13):
            route([(PHASE, phase), (60, 124), (110, 9)], "advance")
        for phase, anchor, facing in [
            (11, 21115, 0),
            (12, 21206, 4),
            (13, 21290, 0),
            (14, 2419, 4),
            (15, 2419, 4),
        ]:
            pose = [(PHASE, phase), *cue(anchor, range(90))]
            route([*pose, (112, facing)], "exit" if phase == 15 else "advance")
            route(pose, "face-up" if facing and phase != 15 else "exit")
        if ship:
            route([(PHASE, 15), *cue(24260, range(90))], "face-up", (PHASE, 16))
            for t in (2438, 2450, 2455):
                route(
                    [(PHASE, 16), (60, 124), *cue(t, range(95, 110), 5)],
                    "escape",
                    (PHASE, 17),
                )
            route([(PHASE, 16), (60, 124)], "advance")
            route([(PHASE, 16), *cue(2419, range(90)), (112, 4)], "advance")
            route([(PHASE, 16), *cue(2419, range(90))], "face-up")
            captain = [(PHASE, 17), *cue(25820, range(90))]
            route([*captain, (111, 10)], "advance")
            route(captain, "face-right")
            route(
                [(PHASE, 17), (60, 124), *cue(25894, range(95, 110), 5)],
                "escape",
                (PHASE, 18),
            )
        route([(PHASE, 14), (60, 124), (110, 9), (112, 4)], "advance")
    # Learn transition detectors from positive dialogue screens, with the
    # rest of the replay supplying negatives. All indices are offline only.
    for phase, anchors in [
        (1, [431, 432, 434, 438, 446, 452]),
        (2, [2438, 2450, 2455]),
        (3, [5629, 5636, 5648, 5669, 5676]),
        (4, [2438, 2450, 2455]),
        (5, [2438, 2450, 2455]),
        (6, [13230, 13255]),
        (7, [2438, 2450, 2455]),
    ]:
        for anchor in anchors:
            if phase == 7:
                route(
                    [(PHASE, phase), (60, 124), *cue(anchor, range(95, 110), 5)],
                    "escape",
                    (PHASE, 11),
                )
                continue
            if phase == 2 and grind:
                route(
                    [
                        (PHASE, phase),
                        (60, 124),
                        (LANDMARK, 1),
                        *cue(anchor, range(95, 110), 5),
                    ],
                    "escape",
                    (PHASE, 10),
                )
            if phase == 5:
                route(
                    [
                        (PHASE, phase),
                        (60, 124),
                        (LANDMARK, 4),
                        *cue(anchor, range(95, 110), 5),
                    ],
                    "escape",
                    (PHASE, 6),
                )
                continue
            route(
                [(PHASE, phase), (60, 124), *cue(anchor, range(95, 110), 5)],
                "escape",
                (PHASE, phase + 1),
            )
    for anchor in range(2507, 2512):
        route([(PHASE, 5), (LANDMARK, 3), *cue(anchor, range(90))], "exit")
        route(
            [(PHASE, 5), (LANDMARK, 2), *cue(anchor, range(90))],
            "exit",
            (LANDMARK, 3 if anchor == 2511 else 2),
        )
    route([(PHASE, 0), *cue(138, range(90))], "exit", (PHASE, 1))
    # Visual nurse gates have the same counter and desk in every Center.
    route([(PHASE, 5), (LANDMARK, 2), (60, 124)], "escape")
    route([(PHASE, 5), (LANDMARK, 2), *cue(2419, range(90))], "exit")
    for phase in (2, 4, 5, 7):
        route([(60, 124), (PHASE, phase), (110, 9), (112, 4)], "advance")
    route([(60, 124)], "escape")
    route([(110, 0)], "escape")
    route([(0, 237)], "escape")
    route([(10, 237)], "escape")
    route([(PHASE, 5), (LANDMARK, 3), *cue(2419, range(90))], "exit")
    for phase, anchor, facing in [
        (1, 301, RIGHT),
        (2, 2419, UP),
        (3, 4514, RIGHT),
        (4, 2419, UP),
        (5, 2419, UP),
        (6, 12951, LEFT),
        (7, 2419, UP),
    ]:
        pose = [(PHASE, phase), *cue(anchor, range(90))]
        orient = {RIGHT: [(111, 10)], LEFT: [(111, 9), (112, 8)], UP: [(112, 4)]}
        route([*pose, *orient[facing]], "advance")
        route(pose, {RIGHT: "face-right", LEFT: "back", UP: "face-up"}[facing])
    for i in [3, 4, 6, 9, 12, 13, 15, 18, 21, 24, 27, 30, 33, 36]:
        route([(REPEATS, i)], "unstick")
    for parity in (1, 2, 3):
        route([(137, parity)], "wait")


def _vermilion(policy: Policy, erika: bool, rescue: bool) -> None:
    # The item list hides the cursor between sampled columns. HM01 is
    # the last non-quantity entry, directly below the single TM from
    # Cerulean. Stop scrolling when those quantity marks come into view.
    route = policy.route
    main = [(5, 124), (15, 124), (25, 124), (35, 124)]
    bag = [(5, 124), (15, 127), (110, 0), (94, 127)]
    for mark in (1, 2):
        route([(PHASE, 19), (LANDMARK, mark), *main], "exit", (LANDMARK, mark + 1))
    route([(PHASE, 19), *main], "advance")
    route(
        [(PHASE, 19), *bag, (27, 127), (37, 241), (47, 127), (57, 127)],
        "advance",
        (PHASE, 20),
    )
    route([(PHASE, 19), *bag], "exit")
    route([(PHASE, 19)], "escape", (PHASE, 18), (LANDMARK, 4))
    route([(PHASE, 20), (110, 2)], "advance", (PHASE, 21))
    route([(PHASE, 20)], "advance")
    route([(PHASE, 21), *bag], "escape", (PHASE, 18), (LANDMARK, 5))
    route([(PHASE, 21)], "advance")

    # After returning from the ship, heal before approaching the tree.
    route(
        [(PHASE, 18), (LANDMARK, 4), *cue(25820, range(90))],
        "start",
        (PHASE, 19),
        (LANDMARK, 1),
    )
    for i in (2438, 2450, 2455):
        route(
            [(PHASE, 18), (60, 124), *cue(i, range(95, 110), 5)], "escape", (PHASE, 22)
        )
    route([(PHASE, 18), (60, 124), (110, 9), (112, 4)], "advance")
    route([(PHASE, 18), *cue(2419, range(90)), (112, 4)], "advance")
    route([(PHASE, 18), *cue(2419, range(90))], "face-up")

    tree = [(PHASE, 22), *cue(27057, range(90))]
    route([*tree, (111, 10)], "start", (PHASE, 23))
    route(tree, "face-right")
    route([(PHASE, 23), *main], "face-up", (PHASE, 24))
    route([(PHASE, 23)], "escape", (PHASE, 22))
    route([(PHASE, 24), *main], "advance")
    route([(PHASE, 24), (110, 2)], "advance")
    route([(PHASE, 24), (110, 9), (45, 44)], "face-right", (PHASE, 25))
    route([(PHASE, 24)], "advance")

    # Switches in the gym are randomized. Advance on the dialogue
    # border once per interaction. Only the visible second-lock message
    # opens the route to the leader.
    policy.experts.update(specialists())
    route(
        [(PHASE, 25), *cue(27406, range(90))], "face-right", (PHASE, 26), (LANDMARK, 1)
    )
    route(
        [(PHASE, 26), (110, 9), (60, 124), (96, 248), (107, 147), (108, 167)],
        "escape",
        (PHASE, 27),
    )
    for i in range(len(PANELS)):
        route(
            [(PHASE, 26), (110, 9), (60, 124), (TRAINER, 0), (LANDMARK, i + 1)],
            "escape",
            (LANDMARK, 1 + (i + 1) % len(PANELS)),
            (TRAINER, 1),
        )

    if erika:
        route(
            [(PHASE, 27), (60, 124), (107, 147), (108, 140), (109, 147)],
            "escape",
            (PHASE, 28),
        )
    route([*main], "escape")
    _battle(policy)
    route([(60, 124)], "escape")
    route([(110, 0)], "escape")
    for i in (3, 4, 6, 9, 12, 13, 15, 18, 21, 24, 27, 30):
        route([(REPEATS, i)], "unstick")
    for parity in (1, 2, 3):
        route([(137, parity)], "wait")
    if rescue:
        # Recognize the Center desk after losing to a trainer or Surge.
        # Resume at the tree, which grows back on each visit.
        for phase in (25, 26, 27):
            for i in (2507, 2508, 2509, 2510, 2511, 26854):
                route([(PHASE, phase), *cue(i, range(90))], "exit", (PHASE, 22))
    for i in range(len(PANELS)):
        route([(PHASE, 26), (LANDMARK, i + 1)], f"panel-{i}")
    route([(PHASE, 27)], "leader")


def _east(policy: Policy, rescue: bool, relay: bool, blank_mark: int) -> None:
    route = policy.route
    # The party panel retains its cursor after the first field use of Cut.
    # A visible stump is the acknowledgement, regardless of animation time.
    main = [(5, 124), (15, 124), (25, 124), (35, 124)]
    route(
        [(PHASE, 100), (1, 142), (2, 147), (3, 141), (4, 146)], "escape", (PHASE, 101)
    )
    route([(PHASE, 101), *main], "exit", (PHASE, 100))
    route([(PHASE, 101)], "escape")
    route([(PHASE, 100), *main], "advance")
    route([(PHASE, 100), (110, 2)], "advance")
    facing = {UP: [(112, 4)], RIGHT: [(111, 10)], DOWN: [(112, 0)]}
    turn = {UP: "face-up", RIGHT: "face-right", DOWN: "exit"}
    for phase, anchor, direction in [
        (28, 29168, UP),
        (30, 29426, UP),
        (31, 29725, RIGHT),
        (34, 36784, RIGHT),
        (35, 37120, DOWN),
        (36, 38592, RIGHT),
    ]:
        col = {UP: 34, RIGHT: 45, DOWN: 54}[direction]
        pose = [(PHASE, phase), *cue(anchor, range(90))]
        route([*pose, *facing[direction]], "start", (PHASE, 100), (LANDMARK, phase))
        route(pose, turn[direction])
        route(
            [
                (PHASE, 100),
                (LANDMARK, phase),
                (110, 9),
                (col, 43 if phase == 36 else 44),
            ],
            turn[direction],
            (PHASE, phase + 1),
        )
    route([(PHASE, 100)], "advance")
    route(main, "escape")
    if relay:
        # Start this router at the second-lock acknowledgement. Leave the
        # program for finding and opening both locks untouched.
        route(
            [(PHASE, 27), (60, 124), (107, 147), (108, 140), (109, 147)],
            "escape",
            (PHASE, 28),
        )
        route([(PHASE, 27), (105, 133), (106, 136)], "fight")
        for i in (2507, 2508, 2509, 2510, 2511, 26854):
            route([(PHASE, 27), *cue(i, range(90))], "exit", (PHASE, 22))
    route([(105, 133), (106, 136), (TRAINER, 0)], "run")
    _battle(policy, blank_mark=blank_mark)
    # Both ends of the Underground Path use the same tiles. The
    # opposite direction becomes valid once we see the tunnel floor.
    for i in (29289, 29291, 29292, 29293):
        route(
            [(PHASE, 30), (LANDMARK, 28), *cue(i, range(90))],
            "face-right" if i == 29293 else "face-up",
        )
    route([(PHASE, 30), *cue(29296, range(90))], "face-up", (LANDMARK, 29))
    for i in (36525, 36527, 36528, 36531):
        route(
            [(PHASE, 34), (LANDMARK, 32), *cue(i, range(90))],
            "face-right" if i == 36528 else "face-up",
        )
    route([(PHASE, 34), *cue(36534, range(90))], "face-up", (LANDMARK, 33))
    # Blackouts in Route 9 return to the Vermilion Center.
    for phase in (31, 32):
        route([(PHASE, phase), *cue(26854, range(90))], "exit", (PHASE, 30))
    if rescue:
        # An identical nurse interaction follows a blackout. Disambiguate
        # the two Centers once the exterior becomes visible.
        for i in (31626, 31627, 31628):
            route(
                [(PHASE, 34), *cue(i, range(90))], "exit", (PHASE, 33), (LANDMARK, 32)
            )
        for phase in (35, 36, 37):
            for i in (2507, 2508, 2509, 2510, 2511):
                route(
                    [(PHASE, phase), *cue(i, range(90))],
                    "exit",
                    (PHASE, 34),
                    (LANDMARK, 32),
                )
    # The Route 10 and Lavender nurses share the same dialogue.
    route([(PHASE, 33), (LANDMARK, 31), (60, 124)], "escape")
    for i in range(2507, 2512):
        route(
            [(PHASE, 33), (LANDMARK, 31), *cue(i, range(90))],
            "exit",
            (LANDMARK, 32 if i == 2511 else 31),
        )
    for phase in (29, 32, 33):
        for i in (2438, 2450, 2455):
            route(
                [(PHASE, phase), (60, 124), *cue(i, range(95, 110), 5)],
                "escape",
                (PHASE, phase + 1),
            )
        route([(PHASE, phase), (60, 124), (110, 9), (112, 4)], "advance")
        route([(PHASE, phase), *cue(2419, range(90)), (112, 4)], "advance")
        route([(PHASE, phase), *cue(2419, range(90))], "face-up")
    route([(60, 124)], "escape")
    route([(110, 0)], "escape")
    erika = [(PHASE, 37), *cue(39813, range(90))]
    route([*erika, (112, 4)], "advance")
    route(erika, "face-up")
    for i in (3, 4, 6, 9, 12, 13, 15, 18, 21, 24, 27, 30, 33, 36, 40, 41):
        route([(REPEATS, i)], "unstick")
    for parity in (1, 2, 3):
        route([(137, parity)], "wait")
    if relay:
        route([(PHASE, 27)], "leader")
