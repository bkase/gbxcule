"""Edit decisions for the frozen Kanto tape. All times are source frames."""

from bisect import bisect_right
from dataclasses import dataclass
from itertools import pairwise

from tools.haunted_live import kanto_runner as runner
from tools.haunted_live.evidence_capture import FRAMES

FPS = 60
GYMS = ("Brock", "Misty", "Lt. Surge", "Erika", "Koga", "Sabrina", "Blaine", "Giovanni")
BADGES = (
    "Boulder",
    "Cascade",
    "Thunder",
    "Rainbow",
    "Soul",
    "Marsh",
    "Volcano",
    "Earth",
)
LEAGUE = (*runner.LEAGUE.values(), "hall_of_fame")
# The text acknowledging the win is visible before Red updates the flags.
GYM_TEXT = (172840, 453380, 535852, 840160, 1226324, 1348296, 1529680, 1595572)
WIN_TEXT = (1722288, 1741364, 1757856, 1798208, 1833648)


@dataclass(frozen=True)
class Tick:
    frame: int
    speed: int


def timeline(events: dict[str, int]) -> list[Tick]:
    """Each tick names the last frame of a contiguous interval of length speed."""
    positions = [0]

    def until(end: int, speed: int) -> None:
        pos = positions[-1]
        if end <= pos:
            raise ValueError(f"overlapping edit at {pos}")
        while pos < end:
            # Resolve the tail in decreasing powers of two. All long stretches
            # start and end on the four-frame sampling grid.
            while speed > end - pos:
                speed //= 2
            pos += speed
            positions.append(pos)

    def detail(start: int, end: int, speed: int, approach: int = 256) -> None:
        until(start, approach)
        until(end, speed)

    until(208, 1)  # Open ITEM, USE, enter 8F, start the byte stream.
    until(400, 4)
    detail(7656, 7824, 1, 64)
    detail(9064, 9480, 4, 16)
    until(9896, 2)  # Withdraw the genuine starter.
    until(14216, 4)  # Five deposits, 8F into the PC, Parcel out.
    detail(14536, 14776, 2, 8)
    until(14872, 1)  # All eight SELECT+START samples and the first payload.
    until(15128, 4)
    detail(18776, 19064, 2, 32)
    detail(21916, 22048, 1, 64)
    detail(events["parcel"] - 36, events["parcel"] + 84, 2, 64)
    for name, text in zip(runner.BADGES, GYM_TEXT, strict=True):
        if name == "surge":
            detail(499232, 499384, 2)
        if name == "koga":
            detail(1018560, 1022784, 64)  # Mid-game swap into section 080.
        detail(text - 48, text + 48, 1)
        flag = events[name]
        detail(flag - 32, (flag + 83) // 4 * 4, 2, 64)
    detail(1636668, 1636844, 2)
    for name, text in zip(runner.LEAGUE.values(), WIN_TEXT, strict=True):
        if name == "champion":
            detail(1833000, 1833264, 2)
        detail(text - 56, text + 56, 1)
        flag = events[name]
        detail(flag - 32, (flag + 83) // 4 * 4, 2, 32)
    detail(1837248, 1838544, 3, 64)  # Oak's walk and speech
    until(1838840, 4)  # Red fades the panel while building the Hall record.
    # Full-rate portraits. Let Red's solid colour fades run at 4×.
    for start in (1839060, 1839580, 1840100):
        until(start, 2)
        until(start + 120, 1)
        until(start + 240, 4)
    until(1840360, 2)
    until(FRAMES, 1)
    # Split the occasional interval that straddles a recorded event. The
    # exact event gets a frame, and both speed labels still report the delta.
    points = sorted({*positions, *events.values(), 18915, 1022721})
    return [Tick(b, b - a) for a, b in pairwise(points)]


class Chapters:
    """Persistent captions on the underlying game, independent of upload mode."""

    def __init__(self, events: dict[str, int]) -> None:
        captions = {
            1: ("Viridian Mart", "Prepared start state   /   Bag > 8F > USE"),
            125: (
                "8F activated",
                "The controller sends the loader, then the first section.",
            ),
            7748: ("Section 000 online", "Boot CRC-16 passed. The game resumes."),
            7798: (
                "Viridian Pokémon Center",
                "The setup party travels to the PC before any battle.",
            ),
            8860: ("Retrieve the starter", "Box 1   /   Charmander Lv.5"),
            9574: (
                "Charmander withdrawn",
                "The original starter joins the five setup Pokémon.",
            ),
            9960: ("Deposit the setup party", "Move all five helpers to Box 1."),
            12202: (
                "Charmander alone",
                "Five helpers boxed. No helper entered a battle.",
            ),
            13032: ("Store 8F in the PC", "Move the bootstrap item out of the Bag."),
            13552: (
                "Withdraw Oak’s Parcel",
                "The Parcel is the only item needed at release.",
            ),
            14216: (
                "Leave the Pokémon Center",
                "One starter   /   One Parcel   /   No helper battles",
            ),
            14669: (
                "Control released",
                "From here, only neutral input and weight transfers.",
            ),
            14809: (
                "First live swap",
                "SELECT + START for 8 polls   /   4,096 bytes   /   CRC-16",
            ),
            18915: (
                "Section 001 accepted",
                "CRC-16 OK   /   The SM83 resumes with the same history.",
            ),
            21000: ("Oak’s lab", "Deliver the Parcel in Pallet Town."),
            events["parcel"]: (
                "Parcel delivered",
                "Pallet Town   /   Next stop, Pewter Gym",
            ),
            196490: (
                "Charmander evolves",
                "Charmeleon at Lv.16   /   On the way to Cerulean City",
            ),
            events["ticket"]: (
                "S.S. Ticket acquired",
                "Bill’s cottage   /   Return to Cerulean Gym",
            ),
            499152: ("Charmeleon learns Cut", "HM01   /   A path to Vermilion Gym"),
            events["hideout"]: (
                "Rocket Hideout",
                "Celadon City   /   Find the Silph Scope",
            ),
            771076: ("Charmeleon evolves", "Charizard at Lv.36   /   Fire + Flying"),
            1018615: (
                "Live swap   /   Section 080",
                "Pokémon Tower   /   The controller carries the new weights.",
            ),
            1022721: ("Section 080 accepted", "CRC-16 OK   /   The battle continues."),
            events["tower"]: ("Pokémon Tower", "Lavender Town   /   Rescue Mr. Fuji"),
            events["flute"]: (
                "Poké Flute acquired",
                "Route 12   /   Wake Snorlax and head south",
            ),
            events["safari_zone"]: (
                "Safari Zone",
                "Fuchsia City   /   Rhyhorn, Surf and the Gold Teeth",
            ),
            events["rhyhorn"]: (
                "Rhyhorn joins",
                "Two party members   /   Find the Secret House",
            ),
            events["hm03"]: (
                "Surf acquired",
                "HM03   /   Return the Gold Teeth for Strength",
            ),
            events["silph"]: ("Silph Co.", "Saffron City   /   Take on Team Rocket"),
            events["lapras"]: (
                "Lapras joins",
                "Three party members   /   Climb to the eleventh floor",
            ),
            events["surf_crossing"]: (
                "Surf to Cinnabar",
                "Lapras carries the team down Route 21.",
            ),
            events["mansion"]: (
                "Pokémon Mansion",
                "Cinnabar Island   /   Find the Secret Key",
            ),
            events["route22_rival"]: (
                "Rival defeated",
                "Route 22   /   Eight badges open the way",
            ),
            events["victory_1f"]: (
                "Victory Road",
                "Three floors   /   Push boulders with Strength",
            ),
            events["indigo"]: (
                "Indigo Plateau",
                "Four Elite trainers and one Champion remain.",
            ),
            events["hall_room"]: (
                "Hall of Fame",
                "Map 118   /   Professor Oak welcomes the new Champion.",
            ),
            events["hall_of_fame"]: (
                "Hall of Fame induction",
                "Red increments the Hall counter at $D5A2.",
            ),
            1838816: (
                "Charizard   /   Lv.59",
                "Hall of Fame   /   01 of 03   /   Fire + Flying",
            ),
            1839296: (
                "Rhyhorn   /   Lv.26",
                "Hall of Fame   /   02 of 03   /   Ground + Rock",
            ),
            1839808: (
                "Lapras   /   Lv.15",
                "Hall of Fame   /   03 of 03   /   Water + Ice",
            ),
            events["hall_record"]: (
                "Team saved to SRAM",
                "Hall of Fame   /   First 96-byte team record verified",
            ),
            1840392: (
                "Hall of Fame complete",
                "8 badges   /   5 League wins   /   0 failed transfers",
            ),
        }
        for j, name in enumerate(runner.BADGES):
            captions[GYM_TEXT[j] - 256] = (
                f"{GYMS[j]}   /   {BADGES[j]} Badge",
                f"Kanto Gym {j + 1:02d}   /   The badge lights when Red sets its flag.",
            )
            captions[events[name]] = (
                f"{BADGES[j]} Badge earned",
                f"{GYMS[j]} defeated   /   {j + 1} of 8 badges",
            )
        for name in runner.LEAGUE.values():
            title = name.title()
            captions[events[name + "_battle"]] = (
                f"Vs. {title}",
                "Indigo Plateau   /   Pokémon League",
            )
            captions[events[name]] = (
                f"{title} defeated",
                "Victory confirmed by Red’s League flag.",
            )
        self.starts = sorted(captions)
        self.captions = captions

    def at(self, frame: int) -> tuple[str, str]:
        return self.captions[self.starts[bisect_right(self.starts, frame) - 1]]
