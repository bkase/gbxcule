"""Extend the four-badge visual policy through the Hall of Fame."""

from __future__ import annotations

from .atlas import signature, terrain
from .gym import PANELS, approach, floor
from .policy import EMPTY, LANDMARK, PHASE, REPEATS, SEEDED, TRAINER, Policy, Rule
from .terrain import DOWN as D
from .terrain import LEFT as L
from .terrain import RIGHT as R
from .terrain import UP as U
from .terrain import A, B, cue


def upgrade(p: Policy) -> Policy:
    # Accept the R...A / R glyphs in the "make room for ..." line.
    # The teaching list does not expose its cursor. Latch a single down
    # press once the move panel has actually appeared over the prompt.
    question = [(107, 150), (108, 167), (109, 161), (60, 124)]
    p.prelude = [
        Rule(
            [(103, 145), (98, 145), (100, 128), (107, 172), (108, 174)], "advance", ()
        ),
        Rule([*question, (PHASE, 21)], "advance", ()),
        Rule([*question, (32, 121), (SEEDED, 99)], "advance", ()),
        Rule([*question, (32, 121)], "exit", ((SEEDED, 99),)),
        Rule(question, "advance", ()),
    ]
    for rules in (p.rules, p.secondary, p.east):
        # The transient blank Growl counter can otherwise cause the
        # depleted Tackle cursor to bounce forever on Route 3.
        k = next(
            i
            for i, r in enumerate(rules)
            if r.tests[:5] == [(62, 124), (72, 124), (96, 237), (94, 127), (53, 127)]
        )
        rules.insert(k, Rule(rules[k].tests + [(EMPTY, 1)], "move-1", ((EMPTY, 2),)))
    for rules in (p.secondary, p.east):
        rules[:0] = [
            Rule([(109, 168), (107, 150), (108, 167), (110, 0)], "advance", ())
        ]
    p.early_only = [
        Rule(
            [(PHASE, 17), (109, 168), (107, 150), (108, 167), (110, 0)],
            "advance",
            (),
        ),
        Rule([(PHASE, 17), (99, 145), (62, 124), (72, 124), (EMPTY, 0)], "move-1", ()),
    ]
    # A blackout may return to Vermilion with the locks still open.
    for stage in (25, 26, 27):
        for i in range(2507, 2512):
            p.secondary.insert(
                -16,
                Rule(
                    [(PHASE, stage), *cue(i, range(90))],
                    "exit",
                    ((PHASE, 22), (LANDMARK, 22)),
                ),
            )
    k = next(i for i, r in enumerate(p.secondary) if r.tests[0] == (PHASE, 23))
    p.secondary.insert(
        k,
        Rule(
            [(PHASE, 23), (LANDMARK, 22), (5, 124), (15, 124)],
            "advance",
            ((PHASE, 24),),
        ),
    )

    for i in range(5):
        p.experts[f"panel-{i}"] = approach(floor(True), PANELS[i], 710 + i, west=True)
    p.east.insert(
        0,
        Rule(
            [(PHASE, 37), (60, 124), (107, 147), (108, 140), (109, 140)],
            "escape",
            ((PHASE, 38),),
        ),
    )
    rocket(p)
    return p


N, S = 0, 3
BUTTON = ("wait", "advance", "escape", "start", "face-up", "exit", "back", "face-right")
FACE = {U: [(112, 4)], D: [(112, 0)], L: [(111, 9), (112, 8)], R: [(111, 10)]}
MAIN = [(5, 124), (15, 124), (25, 124), (35, 124)]
DESK = (2419, 3, 3, U)
LEAVE = (2419, 3, 7, D)
CEL = (40623, 41, 9, U)
DIALOG = [(60, 124)]
BATTLE = 255


class Page:
    def __init__(self, p: Policy, key: int):
        self.p = p
        self.key = key
        self.rules = []
        p.pages[key] = self.rules

    def rule(self, tests, button, next_key=0, *updates):
        if next_key:
            updates = ((PHASE, next_key), *updates)
        self.rules.append(
            Rule(tests, BUTTON[button] if isinstance(button, int) else button, updates)
        )

    def screen(self, i, u, v, act, button=A, next_key=0, *updates):
        pos = [(110, 9), *signature(i, u, v)]
        if not hasattr(self, "markers"):
            self.markers = []
        self.markers.append(pos)
        if act:
            self.rule([*pos, *FACE[act]], button, next_key, *updates)
            self.rule(pos, act)
        else:
            self.rule(pos, button, next_key, *updates)

    def text(self, i, next_key, btn=B):
        self.rule([*DIALOG, *cue(i, range(95, 110), 6)], btn, next_key)

    def heal(self, next_key):
        for i in (2438, 2450, 2455):
            self.text(i, next_key)
        self.rule([*DIALOG, (110, 9), (112, 4)], A)
        self.screen(*DESK)

    def walk(
        self,
        *goals,
        trails=(),
        blocked=(),
        clear=(),
        swim=False,
        unstick=True,
        rollover=(),
    ):
        terrain_rules = [
            r
            for r in self.rules
            if any(r.tests[: len(m)] == m for m in getattr(self, "markers", ()))
        ]
        self.rules[:] = [r for r in self.rules if r not in terrain_rules]
        if self.key >= 79:
            self.rules[:0] = [
                Rule([(110, 2), (107, 129), (108, 177), (0, 237)], "exit", ()),
                Rule([(110, 2), (107, 129), (108, 177)], "advance", ()),
                *[
                    Rule(
                        [
                            (62, 124),
                            (72, 124),
                            (73, 146),
                            (95 + slot, 237),
                            (94, 127),
                            (53, 246),
                        ],
                        f"move-{move}",
                        ((EMPTY, move + 10),),
                    )
                    for slot, move in ((2, 3), (3, 0), (0, 1), (1, 0))
                ],
                *[
                    Rule(
                        [(62, 124), (72, 124), (73, 146), (EMPTY, move + 10)],
                        f"move-{move}",
                        (),
                    )
                    for move in (3, 0, 1)
                ],
                Rule([(62, 124), (72, 124), (73, 146)], "move-2", ()),
            ]
        self.rule(MAIN, B)
        self.rule(DIALOG, f"@{BATTLE}")
        self.rule([(110, 0)], B)
        # A map transfer can straddle an observation. On the first
        # moving crop of the new map the arrival tile is still scrolling.
        if rollover:
            self.rule([(137, 1), *rollover], N, self.key + 1)
        for j in (1, 2, 3):
            self.rule([(137, j)], N)
        self.rules.extend(terrain_rules)
        if unstick:
            for j in (
                4,
                7,
                10,
                13,
                16,
                17,
                20,
                21,
                24,
                25,
                26,
                30,
                31,
                32,
                33,
                36,
                40,
                41,
                42,
                48,
                49,
                52,
                55,
            ):
                self.rule([(REPEATS, j)], "unstick")
        name = f"trail-{self.key}"
        self.p.experts[name] = terrain(goals, trails, blocked, clear, swim)
        self.rule([], name)


def battle(p):
    q = Page(p, BATTLE)
    q.rule([(107, 150), (108, 167), (109, 168), (110, 0)], A)
    q.rule([(107, 128), (108, 161)], A)
    q.rule([(107, 141), (108, 174)], B, 0, (TRAINER, 1))
    q.rule([(105, 133), (106, 136), (TRAINER, 0)], "run")
    q.rule([(105, 133), (106, 136)], "fight")
    moves = [(62, 124), (72, 124)]
    # Razor Leaf is in slot two. Switch to Cut, then Vine Whip on
    # depletion. A greyed-out move may have no digits while scrolling.
    for slot in range(4):
        at = [*moves, (95 + slot, 237)]
        if slot in (0, 1):
            for val, idx in ((2, 3), (3, 2)):
                q.rule([*at, (EMPTY, val)], f"move-{idx}")
        for digit in (246, 127):
            q.rule(
                [*at, (94, 127), (53, digit)],
                ("move-3", "move-0", "move-3", "move-2")[slot],
                0,
                (EMPTY, (2, 1, 2, 3)[slot]),
            )
        for val, idx in ((1, 0), (2, 3), (3, 2)):
            q.rule([*at, (EMPTY, val)], f"move-{idx}")
        q.rule([*at, (99, 145)], "move-1")
        q.rule(at, "move-0")
    q.rule([], B)


def rocket(p):
    battle(p)
    q = Page(p, 38)
    q.rule([(43, 80), (44, 43), (112, 8), (111, 9), (110, 9)], S, 54)
    q.screen(40609, 35, 33, U, S, 39)
    q.walk((40532, 5, 17, D), (40609, 35, 33, U))
    q = Page(p, 39)
    q.rule([(110, 9), (45, 44), (34, 44)], U, 40)
    q.rule([], A)
    q = Page(p, 54)
    q.rule([(1, 142), (2, 147), (3, 141), (4, 146)], B, 55)
    q.rule([(110, 9), (43, 43), (44, 43), (5, 16)], L, 38)
    q.rule([], A)
    q = Page(p, 55)
    q.rule(MAIN, D, 54)
    q.rule([], B)
    q = Page(p, 40)
    q.heal(41)
    q.walk(CEL, DESK)
    # Speak to the guard, then search the poster when he moves.
    q = Page(p, 41)
    q.screen(41142, 10, 5, L, A, 42)
    q.walk(LEAVE, (40623, 28, 19, U), (41120, 10, 5, L))
    q = Page(p, 42)
    q.text(41338, 43)
    q.text(41342, 43)
    q.screen(41329, 9, 5, U)
    q.walk((41329, 9, 5, U), clear=((41329, 9, 5),))
    # The lower floors have moving pads. Retain observed turning
    # directions on both sides of each one-way conveyor.
    q = Page(p, 43)
    q.screen(41631, 14, 13, 0, L)
    q.screen(41631, 13, 13, 0, L)
    q.screen(41631, 12, 13, 0, D)
    q.screen(41977, 12, 2, L)
    q.text(42112, 44)
    q.walk(
        (41365, 17, 4, U),
        (41371, 23, 2, D),
        (41381, 21, 8, U),
        (41631, 19, 18, U),
        (41967, 12, 2, L),
        trails=(
            (41349, 41368, U),
            (41371, 41375, D),
            (41379, 41415, U),
            (41615, 41958, U),
        ),
        clear=((41365, 15, 5),),
    )
    q = Page(p, 44)
    q.screen(42313, 10, 3, U)
    q.rule([(60, 124), (96, 180), (99, 173), (109, 139)], B, 45)
    q.walk((42313, 10, 3, U))
    q = Page(p, 45)
    q.screen(43036, 1, 2, U, A, 46)
    q.walk(
        (42313, 19, 10, U),
        (41631, 25, 6, D),
        (41381, 25, 19, D),
        (43036, 1, 2, U),
        trails=((42427, 42484, D), (42488, 42708, D)),
    )
    for key, count in ((46, 2), (51, 0)):
        q = Page(p, key)
        for j in range(count):
            q.rule(
                [(12, 124), (110, 0), (LANDMARK, 36 if j == 0 else j)],
                D,
                0,
                (LANDMARK, j + 1),
            )
        q.rule([(12, 124), (110, 0)], A, key + 1)
        q.rule([], A)
    q = Page(p, 47)
    q.screen(43067, 25, 14, 0, U, 48)
    q.screen(43067, 24, 14, 0, U, 48)
    q.walk((43036, 2, 1, U), (43067, 25, 14, U))
    q = Page(p, 48)
    q.screen(43070, 23, 13, U)
    q.rule([(105, 133), (106, 136)], "fight", 56, (TRAINER, 1))
    q.walk((43070, 23, 13, U))
    q = Page(p, 56)
    q.screen(43243, 25, 12, R, A, 57)
    q.walk((43243, 25, 12, R))
    q = Page(p, 57)
    q.screen(43489, 24, 3, R, A, 49)
    q.walk(
        (43067, 25, 12, U),
        (43474, 24, 3, R),
        trails=((43065, 43240, U), (43474, 43489, R)),
    )
    q = Page(p, 49)
    q.screen(43706, 24, 2, R)
    q.rule([(60, 124), (96, 180), (99, 173), (109, 146)], B, 50)
    q.walk((43706, 24, 2, R))
    q = Page(p, 50)
    q.screen(43841, 1, 2, U, A, 51)
    q.walk((43706, 25, 15, D), (43841, 1, 2, U))
    q = Page(p, 52)
    q.heal(53)
    q.walk(
        (43841, 2, 1, U),
        (43995, 21, 2, U),
        (44161, 16, 17, D),
        CEL,
        DESK,
        trails=((43864, 44156, U),),
    )
    tower(p)


def tower(p):
    q = Page(p, 53)
    q.screen(44566, 2, 5, 0, R, 58)
    q.walk(
        LEAVE,
        (40623, 49, 10, R),
        (44514, 5, 13, U),
        (44545, 4, 4, U),
        (44566, 47, 2, U),
    )
    q = Page(p, 58)
    q.heal(59)
    q.walk(
        (44566, 47, 2, U), (44610, 4, 7, D), (44631, 59, 8, R), (44740, 3, 5, U), DESK
    )
    q = Page(p, 59)
    q.text(46191, 60)
    q.screen(46181, 11, 9, 0, D, 60)
    q.walk(
        LEAVE,
        (44740, 14, 5, U),
        (44762, 18, 9, R),
        (44780, 3, 9, L),
        (45312, 18, 9, R),
        (45601, 3, 9, L),
        (46181, 11, 9, L),
    )
    q = Page(p, 60)
    q.screen(44740, 3, 6, 0, R, 59)
    q.screen(46232, 6, 7, D, A, 63)
    q.walk((46181, 18, 9, R), (46232, 6, 7, D))
    q = Page(p, 63)
    q.screen(44740, 3, 6, 0, R, 59)
    q.rule(
        [(90, 128), (91, 145), (92, 142), (93, 150), (105, 133), (106, 136)], "fight"
    )
    q.screen(47851, 11, 3, L)
    q.screen(47942, 2, 1, R)
    q.text(47981, 61)
    resist(q)
    q.walk(
        (46232, 9, 16, D), (47851, 11, 3, L), (47942, 2, 1, R), clear=((46232, 6, 8),)
    )
    q = Page(p, 61)
    q.heal(62)
    q.walk((47942, 2, 7, D), (44740, 3, 5, U), DESK)
    fuchsia(p)


def fuchsia(p):
    q = Page(p, 62)
    q.screen(48291, 5, 0, 0, D, 64)
    q.screen(48291, 4, 0, 0, D, 64)
    q.walk(LEAVE, (44740, 9, 17, D), (48344, 11, 15, D), (48291, 5, 7, D))
    q = Page(p, 64)
    q.rule([(LANDMARK, 23), (110, 9), *signature(48344, 10, 61)], D, 67)
    q.screen(48344, 10, 61, D, S, 65)
    q.walk((48291, 5, 7, D), (48344, 10, 61, D))
    q = Page(p, 65)
    q.rule([(12, 124), (22, 124), (32, 124)], N, 66, (LANDMARK, 1))
    q.rule([(1, 142), (2, 147), (3, 141), (4, 146)], B, 65, (LANDMARK, 3))
    q.rule([(0, 237), (91, 128)], B, 65, (LANDMARK, 4))
    q.rule([*MAIN, (LANDMARK, 3)], D, 0, (LANDMARK, 4))
    q.rule([*MAIN, (LANDMARK, 4)], D, 0, (LANDMARK, 5))
    q.rule(MAIN, A)
    q.rule([(110, 9)], S)
    q.rule([], B)
    q = Page(p, 66)
    for j, btn in enumerate([D] * 20 + [U, A], 1):
        q.rule([(12, 124), (22, 124), (LANDMARK, j)], btn, 0, (LANDMARK, j + 1))
    q.rule([(57, 237), (58, 146)], A, 67)
    q.rule([], A)
    q = Page(p, 67)
    q.screen(44740, 3, 6, 0, D, 62)
    resist(q)
    q.screen(52101, 7, 4, 0, L, 68)
    q.screen(52101, 7, 5, 0, L, 68)
    q.walk(
        (48344, 11, 107, D),
        (50352, 0, 8, L),
        (51180, 0, 44, L),
        (52055, 14, 8, L),
        (52101, 0, 4, L),
        clear=((48344, 10, 62),),
        trails=(
            (49920, 50346, D),
            (50347, 51167, L),
            (51170, 52032, L),
            (52033, 52095, L),
        ),
    )
    q = Page(p, 68)
    q.heal(69)
    q.walk((52101, 0, 4, L), (52055, 0, 9, L), (52154, 19, 27, U), DESK)
    q = Page(p, 69)
    resist(q)
    q.screen(54778, 3, 10, R)
    q.text(54762, 70)
    q.text(54765, 70)
    q.walk(LEAVE, (52154, 5, 27, U), (52639, 3, 10, R))
    q = Page(p, 70)
    q.heal(71)
    q.walk((54778, 4, 17, D), (52154, 19, 27, U), DESK)
    safari(p)


def resist(q):
    q.rule([(62, 124), (72, 124), (53, 246), (94, 127)], "@255")
    for mon in ("UBAT", "OLBA", "OFFI", "EEZI", "RIME", "UK  ", "RBOK", "KANS"):
        q.rule(
            [
                (62, 124),
                (72, 124),
                (EMPTY, 0),
                *(
                    (90 + j, ord(ch) + 63 if ch != " " else 127)
                    for j, ch in enumerate(mon)
                ),
            ],
            "move-0",
        )


PARK = (52154, 18, 3, U)
GATE = (56009, 4, 0, U)
EAST = (56086, 29, 10, R)


def ball(q, catch=0):
    menu = [(60, 124), (99, 241), (100, 150)]
    if catch:
        q.rule([*menu, (90, 128), (91, 141), (92, 134), (93, 128)], A)
        q.text(57664, catch)
    q.rule([*menu, (107, 237)], R)
    q.rule([*menu, (134, R)], D)
    q.rule(menu, A)


def entry(q):
    q.rule([(110, 9), (60, 124), (44, 56)], A)
    q.rule([(110, 9), (60, 124), (44, 55)], A)
    q.rule([(110, 9), (60, 124), (44, 1)], A)


def safari(p):
    q = Page(p, 71)
    entry(q)
    ball(q)
    q.screen(56695, 19, 6, D)
    q.rule([(60, 124), (96, 180), (99, 173), (109, 134)], B, 72)
    q.walk(
        LEAVE,
        PARK,
        GATE,
        EAST,
        (56139, 0, 5, L),
        (56392, 2, 35, D),
        (56695, 19, 6, D),
        trails=(
            (56078, 56125, R),
            (56129, 56373, L),
            (56375, 56459, U),
            (56472, 56685, D),
        ),
    )
    q = Page(p, 72)
    ball(q)
    q.screen(56739, 2, 3, R)
    q.rule([(60, 124), (109, 135), (96, 162), (99, 164)], B, 73)
    q.walk((56695, 3, 3, U), (56739, 2, 3, R))
    q = Page(p, 73)
    q.screen(56695, 3, 5, 0, R)
    q.screen(56695, 4, 5, 0, L)
    q.screen(57047, 1, 3, R)
    q.rule([(60, 124), (109, 135), (96, 162), (99, 164), (15, 34)], B, 74)
    q.walk(
        (56739, 2, 7, D),
        (56695, 3, 5, D),
        (56009, 4, 5, D),
        (52154, 27, 27, U),
        (57047, 1, 3, R),
    )
    q = Page(p, 74)
    ball(q, 75)
    entry(q)
    q.screen(56139, 16, 24, 0, L)
    q.screen(56139, 15, 24, 0, R)
    q.walk((57047, 4, 7, D), PARK, GATE, EAST, (56139, 16, 24, L))
    q = Page(p, 75)
    for u in (15, 16):
        q.rule([(110, 9), *signature(56139, u, 24)], S, 76, (LANDMARK, 1))
    q.rule([], B)
    for key, moves in ((76, [D] * 19 + [U, A]), (77, [D] * 5 + [U, U, A])):
        q = Page(p, key)
        q.rule(
            [
                (LANDMARK, 3 + len(moves)),
                (60, 124),
                (107, 138),
                (108, 128),
                (96, 128),
                (99, 146),
            ],
            B,
            key + 1,
            (LANDMARK, 3),
        )
        q.rule([(0, 237), (6, 141)], D)
        q.rule([(10, 237), (6, 141)], A)
        q.rule([(60, 124), (110, 2)], A)
        for j, btn in enumerate(moves, 3):
            q.rule([(12, 124), (22, 124), (LANDMARK, j)], btn, 0, (LANDMARK, j + 1))
        q.rule([(12, 124), (22, 124)], A)
        q.rule([*MAIN, (LANDMARK, 1)], D, 0, (LANDMARK, 2))
        q.rule([*MAIN, (LANDMARK, 2)], D, 0, (LANDMARK, 3))
        q.rule(MAIN, A)
        q.rule([(110, 9)], S)
        q.rule([], A)
    q = Page(p, 78)
    entry(q)
    ball(q)
    q.heal(79)
    q.walk(
        (56139, 0, 22, L),
        (56086, 15, 25, D),
        (56009, 4, 5, D),
        (52154, 19, 27, U),
        DESK,
    )
    saffron(p)


def saffron(p):
    q = Page(p, 79)
    for y in (4, 5):
        q.screen(52101, 0, y, 0, R, 80)
    q.walk(LEAVE, (52154, 39, 16, R), (52055, 7, 9, R), (52101, 7, 5, R))
    q = Page(p, 80)
    for y in (4, 5):
        q.screen(52101, 7, y, 0, R, 81)
    q.walk((52101, 7, 5, R), (52055, 59, 8, R), trails=((59455, 59515, R),))
    q = Page(p, 81)
    for y in (0, 1, 3, 5, 6):
        for x in (4, 5):
            q.screen(48291, x, y, 0, U, 82)
    for x in (8, 9, 10, 11):
        q.screen(44740, x, 17, 0, U, 82)
    q.screen(48291, 5, 7, 0, U, 82)
    q.screen(48291, 4, 7, 0, U, 82)
    q.walk(
        (52055, 59, 8, R),
        (51180, 19, 8, R),
        (50352, 51, 0, U),
        (48344, 10, 21, U),
        (48291, 5, 0, U),
        clear=((48344, 10, 62),),
        trails=(
            (59455, 59515, R),
            (59516, 59623, R),
            (59624, 59787, U),
            (59788, 60047, U),
        ),
    )
    q = Page(p, 82)
    q.heal(83)
    q.walk((48291, 5, 0, U), (48344, 9, 0, U), (44740, 3, 5, U), DESK)
    q = Page(p, 83)
    q.screen(44566, 47, 2, 0, L, 84)
    q.walk(
        LEAVE,
        (44740, 0, 8, L),
        (44631, 13, 3, U),
        (44610, 4, 4, U),
        (44566, 2, 5, D),
        blocked=((44631, 27, 6),),
        trails=((44731, 44614, U),),
    )
    q = Page(p, 84)
    q.screen(62283, 2, 7, 0, U, 85)
    q.screen(62283, 3, 7, 0, U, 85)
    q.walk(
        (44566, 2, 5, D),
        (44545, 4, 7, D),
        (44514, 0, 3, L),
        (40623, 8, 13, U),
        (62283, 12, 1, U),
    )
    q = Page(p, 85)
    q.screen(62486, 9, 1, R, A, 86)
    q.walk(
        (62283, 12, 1, U),
        (62703, 16, 1, U),
        (62692, 12, 1, U),
        (62682, 16, 1, U),
        (62448, 12, 1, U),
        (62486, 9, 1, R),
    )
    q = Page(p, 86)
    q.text(62513, 87)
    q.rule([], A)
    q = Page(p, 87)
    q.screen(62968, 0, 4, 0, R, 88)
    q.screen(62968, 0, 3, 0, R, 88)
    q.walk(
        (62486, 15, 2, U),
        (62448, 16, 1, U),
        (62682, 12, 1, U),
        (62692, 16, 1, U),
        (62703, 12, 1, U),
        (62283, 17, 7, D),
        (40623, 49, 11, R),
        (44514, 11, 10, R),
        (62968, 5, 3, R),
    )
    q = Page(p, 88)
    q.heal(89)
    q.walk((62968, 5, 3, R), (44514, 19, 10, R), (63049, 9, 29, U), DESK)
    silph(p)


def silph(p):
    q = Page(p, 89)
    resist(q)
    q.screen(64435, 17, 15, 0, D, 90)
    q.walk(
        LEAVE,
        (63049, 18, 21, U),
        (63361, 26, 0, U),
        (68132, 26, 0, U),
        (68150, 24, 0, U),
        (63727, 26, 0, U),
        (63749, 9, 15, D),
        (64435, 17, 15, D),
        clear=((63049, 18, 22),),
    )
    q = Page(p, 90)
    resist(q)
    q.screen(63749, 9, 15, 0, D, 91)
    q.walk((64435, 17, 15, U), (63749, 20, 16, R))
    q = Page(p, 91)
    resist(q)
    q.screen(63749, 20, 16, R)
    q.rule([(60, 124), (96, 180), (99, 173), (109, 130)], B, 92)
    q.walk((63749, 20, 16, R))
    q = Page(p, 92)
    q.screen(64435, 17, 15, 0, D, 93)
    q.walk((63749, 9, 15, U), (64435, 17, 15, D))
    q = Page(p, 93)
    q.screen(63749, 9, 15, 0, U, 94)
    q.walk((64435, 17, 15, U), (63749, 26, 0, U))
    q = Page(p, 94)
    resist(q)
    q.screen(67001, 18, 9, L, A, 95)
    q.walk((63749, 26, 0, U), (63727, 24, 0, U), (67001, 18, 9, L))
    q = Page(p, 95)
    q.rule([(110, 9), (43, 1), *signature(68150, 18, 9)], L)
    q.screen(67001, 18, 9, L)
    resist(q)
    q.screen(68941, 7, 14, 0, U)
    q.screen(68941, 7, 13, 0, U)
    q.screen(68209, 7, 14, U)
    q.text(68835, 96)
    q.text(68840, 96)
    q.walk(
        LEAVE,
        (63049, 18, 21, U),
        (63361, 26, 0, U),
        (68132, 26, 0, U),
        (68150, 11, 11, L),
        (68190, 5, 7, R),
        (68209, 7, 14, U),
        blocked=((68209, 3, 13), (68209, 3, 14)),
        clear=((63049, 18, 22), (68190, 3, 7), (68190, 3, 4)),
    )
    q = Page(p, 96)
    q.heal(97)
    q.walk(
        (68941, 3, 2, U),
        (68190, 5, 3, R),
        (68150, 26, 0, U),
        (68132, 24, 0, U),
        (63361, 10, 17, D),
        (63049, 9, 29, U),
        DESK,
    )
    q = Page(p, 97)
    q.screen(69340, 10, 8, L)
    q.rule([(60, 124), (107, 147), (108, 140)], B, 98)
    q.walk(
        LEAVE,
        (63049, 34, 3, U),
        (69340, 11, 15, R),
        (69340, 19, 15, U),
        (69340, 15, 9, L),
        (69340, 15, 5, D),
        (69340, 1, 5, D),
        (69340, 10, 8, L),
        clear=((63049, 34, 4),),
    )
    q = Page(p, 98)
    q.heal(99)
    q.walk(
        (69340, 11, 11, D),
        (69340, 1, 3, U),
        (69340, 15, 3, U),
        (69340, 19, 9, R),
        (69340, 19, 17, D),
        (69340, 8, 17, D),
        (63049, 9, 29, U),
        DESK,
        clear=((63049, 34, 4),),
    )
    crossing(p)


def field_move(q, kind, next_key):
    q.rule([(1, 142), (2, 147), (3, 141), (4, 146)], B, 0, (LANDMARK, 2))
    q.rule([*MAIN, (LANDMARK, 2)], D, 0, (LANDMARK, 3))
    q.rule(MAIN, A)
    if kind == "surf":
        q.rule([(110, 2), (0, 237)], D)
        q.rule([(110, 2), (10, 236), (LANDMARK, 4)], A)
        q.rule([(110, 2), (10, 236)], D, 0, (LANDMARK, 4))
        q.rule([(110, 9), (44, 20)], U if next_key == 135 else D, next_key)
    elif kind == "strength":
        q.rule([(110, 2), (0, 237)], D)
    else:
        q.rule([(110, 2), (10, 237)], U)
        idx = 54 if kind == "down" else 43
        q.rule([(110, 9), (idx, 44)], D if kind == "down" else L, next_key)
    q.rule([(110, 2)], A)
    if kind == "strength":
        # A wild encounter may win the race with START at a floor change.
        # Resolve the fight first, then reopen the party menu.
        q.rule([*DIALOG, (110, 0)], "@255")
    q.rule(DIALOG, B)
    q.rule([(110, 9)], S)
    q.rule([], A)


def crossing(p):
    q = Page(p, 99)
    q.screen(71205, 3, 0, 0, D, 102)
    q.screen(71205, 4, 0, 0, D, 102)
    q.walk(LEAVE, (63049, 20, 35, D), (71286, 10, 1, D), (71205, 3, 5, D))
    q = Page(p, 102)
    q.screen(71452, 37, 31, 0, D, 103)
    q.walk(
        (71205, 3, 5, D),
        (71286, 8, 35, D),
        (71349, 39, 14, R),
        (71393, 4, 5, U),
        (71410, 4, 4, U),
        (71452, 5, 5, U),
        trails=((71212, 71319, D), (71320, 71379, R)),
    )
    q = Page(p, 103)
    q.screen(71553, 15, 21, D, S, 104, (LANDMARK, 1))
    q.walk(
        (71452, 5, 5, U),
        (71520, 3, 7, D),
        (71553, 15, 21, D),
        trails=((71419, 71515, U),),
    )
    q = Page(p, 104)
    field_move(q, "down", 105)
    q = Page(p, 105)
    for x in (4, 5):
        q.screen(72207, x, 0, 0, D, 106)
    q.walk(
        (72183, 16, 35, D),
        (72207, 5, 7, D),
        clear=((72207, 5, 4),),
        rollover=((44, 17), (0, 16), (3, 16), (6, 16), (110, 9)),
    )
    q = Page(p, 106)
    q.screen(72333, 13, 68, L, S, 107, (LANDMARK, 1))
    q.walk((72207, 5, 7, D), (72333, 13, 68, L), clear=((72207, 5, 4),))
    q = Page(p, 107)
    field_move(q, "left", 108)
    q = Page(p, 108)
    q.screen(72703, 7, 13, D, S, 109, (LANDMARK, 1))
    q.walk(
        (72439, 8, 71, D),
        (72536, 20, 35, D),
        (72594, 10, 35, D),
        (72703, 7, 13, D),
        trails=((72445, 72576, D), (72577, 72634, D)),
    )
    q = Page(p, 109)
    field_move(q, "surf", 110)
    q = Page(p, 110)
    q.rule([(60, 124), (44, 20)], "@255")
    for j in (
        6,
        14,
        23,
        31,
        43,
        55,
        68,
        76,
        81,
        91,
        101,
        111,
        121,
        131,
        141,
        151,
        161,
        171,
        181,
        191,
        201,
        211,
        221,
        231,
        241,
        251,
    ):
        q.rule([(44, 20), (110, 9), (REPEATS, j)], R)
    q.rule([(44, 20), (54, 20), (110, 9)], D)
    q.heal(111)
    q.walk(
        (72703, 6, 17, D),
        (72887, 11, 89, D),
        (72964, 11, 11, U),
        DESK,
        swim=True,
        trails=((72809, 72954, D),),
    )
    mansion(p)


def toggle(q, n):
    q.rule([(60, 124), (107, 150), (108, 167), (96, 182), (110, 9)], B, n)
    q.rule([(60, 124), (110, 9), (112, 4)], A)


def mansion(p):
    q = Page(p, 111)
    toggle(q, 112)
    q.screen(73167, 10, 6, U)
    q.walk(
        LEAVE, (72964, 6, 3, U), (72990, 5, 10, U), (73013, 6, 1, U), (73167, 10, 6, U)
    )
    q = Page(p, 112)
    q.screen(73335, 16, 14, 0, D, 113)
    q.walk((73317, 17, 13, D), (73335, 21, 23, L), trails=((73298, 73318, D),))
    q = Page(p, 113)
    toggle(q, 114)
    q.screen(73494, 18, 26, U)
    q.walk((73335, 21, 23, L), (73494, 18, 26, U))
    q = Page(p, 114)
    toggle(q, 115)
    q.screen(73670, 20, 4, U)
    q.walk((73670, 20, 4, U))
    q = Page(p, 115)
    q.screen(74003, 5, 12, D)
    q.rule([(60, 124), (96, 180), (99, 173), (109, 146)], B, 116)
    q.walk((74003, 5, 12, D))
    q = Page(p, 116)
    toggle(q, 117)
    q.screen(74003, 20, 4, U)
    q.walk((74003, 20, 4, U))
    q = Page(p, 117)
    toggle(q, 118)
    q.screen(73670, 18, 26, U)
    q.walk((73670, 18, 26, U))
    q = Page(p, 118)
    q.heal(119)
    q.walk((73494, 23, 22, D), (75017, 27, 27, D), (72964, 11, 11, U), DESK)
    volcano(p)


def volcano(p):
    for key, (i, u, v, d) in enumerate(
        (
            (75296, 16, 8, R),
            (75527, 10, 4, R),
            (75803, 11, 9, U),
            (75903, 12, 14, L),
            (76045, 3, 13, D),
            (76651, 2, 8, R),
        ),
        119,
    ):
        q = Page(p, key)
        # A takeover can interrupt the interaction before the trainer
        # actually sees us. An intact gate calls for the previous trainer.
        if key == 122:
            q.rule([(110, 9), (54, 24), *signature(75803, 12, 11)], U, 121)
        if key == 124:
            for x in (3, 4, 5):
                q.rule(
                    [(110, 9), (38 - x, 24), *signature(76045, x, 13)],
                    L if x > 3 else D,
                    123,
                )
        if key == 123:
            for row in (16, 17):
                q.rule([(110, 9), (43, 36), *signature(75903, 8, row)], R, 122)
        q.screen(i, u, v, d, A, key + 1)
        q.walk(LEAVE, (72964, 18, 3, U), (i, u, v, d), clear=((72964, 11, 5),))
    q = Page(p, 125)
    for u in (4, 5):
        q.rule([(110, 9), (34, 24), *signature(76651, u, 7)], L, 124)
    q.screen(77045, 3, 2, D)
    q.rule([(60, 124), (107, 147), (108, 140)], B, 126)
    q.walk(LEAVE, (72964, 18, 3, U), (77045, 3, 2, D))
    q = Page(p, 126)
    q.heal(127)
    q.walk((77045, 17, 17, D), (72964, 11, 11, U), DESK)
    q = Page(p, 127)
    q.screen(72964, 11, 13, D, S, 128, (LANDMARK, 1))
    q.walk(LEAVE, (72964, 11, 13, D))
    q = Page(p, 128)
    field_move(q, "surf", 129)
    q = Page(p, 129)
    q.screen(72964, 4, 11, L, S, 128, (LANDMARK, 1))
    q.rule([(110, 9), (44, 20), (34, 57), (43, 20)], L)
    q.rule([(60, 124), (44, 20)], "@255")
    q.rule([(44, 20), (34, 20), (110, 9)], U)
    q.heal(130)
    q.walk(
        (72964, 1, 0, U),
        (72887, 5, 0, U),
        (72703, 10, 0, U),
        (72594, 11, 0, U),
        (72536, 23, 25, U),
        DESK,
        swim=True,
        trails=((77608, 77647, U), (77648, 77810, U), (77848, 77943, U)),
    )
    earth(p)


def earth(p):
    q = Page(p, 130)
    q.rule([(REPEATS, 3), (110, 9), *signature(78606, 10, 4)], D, 133)
    q.screen(78606, 1, 1, R)
    q.text(80702, 131)
    q.text(80704, 131)
    q.text(80712, 131)
    q.walk(
        LEAVE,
        (72536, 32, 7, U),
        (78606, 1, 1, R),
        blocked=((78606, 16, 10), (78606, 5, 13), (78606, 11, 2), (78606, 4, 6)),
    )
    q = Page(p, 131)
    q.heal(132)
    q.walk((80112, 17, 17, D), (72536, 23, 25, U), DESK, trails=((80713, 80779, D),))
    q = Page(p, 133)
    q.heal(130)
    q.walk((78606, 17, 17, D), (72536, 23, 25, U), DESK)
    league(p)


def league(p):
    q = Page(p, 132)
    q.rule([(110, 9), (LANDMARK, 4), *signature(82665, 4, 7)], D, 139, (LANDMARK, 60))
    q.screen(82812, 15, 104, U, S, 134, (LANDMARK, 1))
    q.walk(
        LEAVE,
        (72536, 0, 14, L),
        (82322, 8, 5, U),
        (82665, 4, 0, U),
        (82812, 15, 104, U),
        trails=((82683, 82852, U),),
        clear=((82322, 25, 5),),
    )
    q = Page(p, 134)
    field_move(q, "surf", 135)
    q = Page(p, 135)
    q.screen(83134, 8, 17, 0, U, 136)
    q.screen(83134, 9, 17, 0, U, 136)
    q.walk((82812, 4, 31, U), (83134, 5, 14, D), swim=True, trails=((82931, 83126, U),))
    q = Page(p, 136)
    q.rule([(110, 9)], S, 137, (LANDMARK, 1))
    q.rule([], B)
    q = Page(p, 137)
    q.rule([(96, 128), (99, 146), (107, 138), (108, 128)], B, 138)
    field_move(q, "strength", 138)
    q = Page(p, 139)
    q.heal(132)
    q.walk(
        (82665, 4, 7, D),
        (82322, 39, 7, R),
        (72536, 23, 25, U),
        DESK,
        clear=((82322, 25, 5),),
    )
    road(p)


def shove(p, key, i, x, y, d, n, reset=(), finish=None):
    dx, dy = {U: (0, -1), D: (0, 1), L: (-1, 0), R: (1, 0)}[d]
    q = Page(p, key)
    if key == 142:
        q.screen(i, 8, 16, 0, D)
        q.screen(i, 8, 17, 0, R)
        q.screen(i, 9, 17, 0, U)
    q.screen(finish or i, x + (n - 1) * dx, y + (n - 1) * dy, 0, N, key + 1)
    for j in range(n - 1):
        q.screen(i, x + j * dx, y + j * dy, 0, d)
    q.walk(
        (i, x - dx, y - dy, d),
        clear=tuple((i, a, b) for a, b in reset if (a, b) != (x, y)),
        blocked=((i, x, y),),
        unstick=False,
    )


def road(p):
    for key, (x, y, d, n) in enumerate(
        (
            (5, 15, D, 1),
            (5, 16, R, 4),
            (9, 16, U, 2),
            (9, 14, R, 7),
            (16, 14, U, 2),
            (16, 12, R, 1),
            (17, 12, D, 1),
        ),
        140,
    ):
        shove(p, key, 83134, x, y, d, n, ((5, 15),), 83376 if key == 146 else None)
    q = Page(p, 138)
    q.rule([], N, 140)
    q = Page(p, 147)
    q.screen(83642, 0, 8, 0, D, 148)
    q.walk((83376, 1, 1, U), (83642, 4, 13, D), trails=((83376, 83634, U),))
    q = Page(p, 148)
    q.rule([(110, 9)], S, 149, (LANDMARK, 1))
    q.rule([], B)
    q = Page(p, 149)
    q.rule([(96, 128), (99, 146), (107, 138), (108, 128)], B, 150)
    field_move(q, "strength", 150)
    for key, (x, y, d, n) in enumerate(
        ((4, 14, D, 1), (4, 15, L, 1), (3, 15, D, 1), (3, 16, L, 2)), 150
    ):
        shove(p, key, 83642, x, y, d, n, ((4, 14),), 83825 if key == 153 else None)
    q = Page(p, 154)
    q.screen(84197, 23, 7, 0, D, 155)
    q.walk((83825, 23, 7, U), (84197, 23, 3, L), trails=((83822, 84185, U),))
    for key in (155, 166):
        q = Page(p, key)
        q.rule([(110, 9)], S, key + 1, (LANDMARK, 1))
        q.rule([], B)
        q = Page(p, key + 1)
        q.rule(
            [(96, 128), (99, 146), (107, 138), (108, 128)],
            B,
            172 if key == 166 else key + 2,
        )
        field_move(q, "strength", key + 2)
    for key, (x, y, d, n) in enumerate(
        (
            (22, 3, L, 2),
            (20, 3, U, 2),
            (20, 1, L, 14),
            (6, 1, D, 1),
            (6, 2, L, 4),
            (2, 2, D, 3),
            (2, 5, R, 1),
        ),
        157,
    ):
        shove(p, key, 84197, x, y, d, n, ((22, 3),), 84534 if key == 163 else None)
    q = Page(p, 164)
    q.screen(84534, 21, 15, 0, R, 165)
    q.walk((84534, 21, 15, R), trails=((84546, 85116, R),))
    q = Page(p, 165)
    q.screen(85163, 22, 16, 0, L, 166)
    q.screen(84534, 21, 15, 0, R)
    q.screen(84534, 22, 15, 0, R)
    q.walk((84534, 23, 15, R), (85163, 24, 16, L), clear=((84534, 22, 15),))
    q = Page(p, 172)
    q.screen(85163, 24, 16, 0, L, 168)
    q.walk((85163, 24, 16, L), unstick=False)
    shove(p, 168, 85163, 23, 16, L, 14, (), 85371)
    q = Page(p, 169)
    q.screen(85456, 27, 15, 0, L, 170)
    q.walk((85371, 25, 14, R), (85456, 26, 8, D), trails=((85371, 85453, R),))
    q = Page(p, 170)
    q.screen(85587, 7, 7, U)
    for i in (2438, 2450, 2455):
        q.text(i, 171)
    q.rule([(60, 124), (110, 9), (112, 4)], A)
    q.walk(
        (85456, 26, 8, D),
        (85475, 29, 7, R),
        (82812, 9, 0, U),
        (85568, 9, 5, U),
        (85587, 7, 7, U),
        trails=((85456, 85471, D), (85480, 85562, U)),
    )
    q = Page(p, 171)
    q.screen(85587, 0, 7, U, A, 173)
    q.walk((85587, 0, 7, U))
    shop(p)
    elite(p)


def shop(p):
    q = Page(p, 173)
    q.rule([(1, 129), (11, 146), (107, 135), (108, 168)], D, 174, (LANDMARK, 1))
    q.rule([], N)
    q = Page(p, 174)
    bag = [(12, 124), (22, 124)]
    for j in range(1, 26):
        q.rule([*bag, (LANDMARK, j)], U, 0, (LANDMARK, j + 1))
    q.rule([*bag, (107, 136), (96, 173)], A, 175)
    q.rule([], A)
    q = Page(p, 175)
    q.rule([*bag, (107, 150), (108, 167)], B, 176, (LANDMARK, 1))
    q.rule([], A)
    q = Page(p, 176)
    for j, btn in enumerate((N, N, D, D), 1):
        q.rule([*bag, (107, 147), (108, 160), (LANDMARK, j)], btn, 0, (LANDMARK, j + 1))
    q.text(86264, 177)
    q.rule([], A)


def elite(p):
    for key, room, x, y, face, walk in (
        (177, 86425, 4, 2, R, ((85568, 9, 5, U), (85587, 8, 0, U))),
        (178, 86978, 6, 2, L, ((86954, 4, 0, U),)),
        (179, 87360, 5, 3, U, ((87273, 5, 0, U),)),
        (180, 88525, 6, 2, U, ((88481, 4, 0, U),)),
    ):
        q = Page(p, key)
        q.screen(85568, 9, 6, 0, U, 177)
        q.screen(85587, 7, 11, 0, U, 177)
        q.screen(room, x, y, face, A, key + 1)
        q.walk(*walk, (room, x, y, face))
    q = Page(p, 181)
    q.screen(85568, 9, 6, 0, U, 177)
    q.screen(85587, 7, 11, 0, U, 177)
    q.walk((89511, 5, 0, U), (89600, 4, 3, U), (91190, 4, 2, U))
