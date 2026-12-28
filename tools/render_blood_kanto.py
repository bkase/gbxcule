"""Audit a continuous Kanto evaluation, then encode its native scanline footage."""

from __future__ import annotations

import argparse
import base64
import hashlib
import json
import re
import subprocess
import zlib
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw
from render_blood_parcel_video import MAPS, PALETTE, font

NAMES = {
    **MAPS,
    **{11 + i: f"Route {i}" for i in range(1, 26)},
    2: "Pewter City",
    3: "Cerulean City",
    4: "Lavender Town",
    5: "Vermilion City",
    6: "Celadon City",
    7: "Fuchsia City",
    8: "Cinnabar Island",
    9: "Indigo Plateau",
    10: "Saffron City",
    45: "Viridian Gym",
    46: "Cave · Route 2",
    47: "Forest North Gate",
    49: "Route 2 Gate",
    50: "Forest South Gate",
    51: "Viridian Forest",
    54: "Pewter Gym",
    55: "Nidoran House",
    56: "Pewter Mart",
    57: "Pewter House",
    58: "Pewter Center",
    59: "Mt. Moon 1F",
    60: "Mt. Moon B1F",
    61: "Mt. Moon B2F",
    62: "Trashed House",
    63: "Trade House",
    64: "Cerulean Center",
    65: "Cerulean Gym",
    66: "Bike Shop",
    67: "Cerulean Mart",
    68: "Mt. Moon Center",
    70: "Route 5 Gate",
    71: "North Entrance",
    72: "Day Care",
    73: "Route 6 Gate",
    74: "South Entrance",
    76: "Route 7 Gate",
    77: "West Entrance",
    79: "Route 8 Gate",
    80: "East Entrance",
    81: "Rock Tunnel Center",
    82: "Rock Tunnel 1F",
    84: "Route 11 Gate",
    85: "Cave · Route 11",
    87: "Route 12 Gate",
    88: "Bill's House",
    89: "Vermilion Center",
    90: "Fan Club",
    91: "Vermilion Mart",
    92: "Vermilion Gym",
    93: "Pidgey House",
    94: "Vermilion Dock",
    95: "S.S. Anne 1F",
    96: "S.S. Anne 2F",
    97: "S.S. Anne 3F",
    98: "S.S. Anne B1F",
    99: "S.S. Anne Bow",
    100: "Ship Kitchen",
    101: "Captain's Room",
    102: "Cabins 1F",
    103: "Cabins 2F",
    104: "Cabins B1F",
    108: "Victory Road 1F",
    113: "Lance",
    118: "Hall of Fame",
    119: "Underground",
    120: "Champion",
    121: "West Underground",
    **{122 + i: f"Celadon Mart {i + 1}F" for i in range(4)},
    126: "Mart Roof",
    127: "Mart Lift",
    133: "Celadon Center",
    134: "Celadon Gym",
    135: "Game Corner",
    136: "Celadon Mart 5F",
    141: "Lavender Center",
    **{141 + i: f"Pokémon Tower {i}F" for i in range(1, 8)},
    149: "Mr. Fuji's House",
    154: "Fuchsia Center",
    155: "Warden's House",
    156: "Safari Gate",
    157: "Fuchsia Gym",
    163: "Old Rod House",
    164: "Good Rod House",
    165: "Mansion 1F",
    166: "Cinnabar Gym",
    171: "Cinnabar Center",
    174: "Indigo Lobby",
    178: "Saffron Gym",
    181: "Silph Co. 1F",
    182: "Saffron Center",
    184: "Route 15 Gate",
    189: "Super Rod House",
    193: "Route 22 Gate",
    194: "Victory Road 2F",
    196: "Trade House",
    197: "Diglett's Cave",
    198: "Victory Road 3F",
    **{198 + i: f"Rocket Hideout B{i}F" for i in range(1, 5)},
    203: "Hideout Lift",
    **{207 + i: f"Silph Co. {i + 2}F" for i in range(7)},
    214: "Mansion 2F",
    215: "Mansion 3F",
    216: "Mansion B1F",
    217: "Safari East",
    218: "Safari North",
    219: "Safari West",
    220: "Safari Center",
    222: "Secret House",
    232: "Rock Tunnel B1F",
    **{233 + i: f"Silph Co. {i + 9}F" for i in range(3)},
    236: "Silph Lift",
    245: "Lorelei",
    246: "Bruno",
    247: "Agatha",
}
QUEST_EVENTS = {
    152: "cerulean_rival",
    167: "rocket_thief",
    1505: "helped_captain",
    1344: "nugget",
    1345: "bridge_rocket",
    1360: "met_bill",
    1371: "cell_separator",
    1372: "ss_ticket",
    1504: "hm01",
    353: "first_switch",
    352: "second_switch",
    1703: "hideout_giovanni",
    1856: "silph_rival",
    1318: "route_22_rival",
    1334: "earth_check",
    2327: "first_boulder_switch",
    1336: "second_floor_switch",
    1632: "third_floor_switch",
    1638: "dropped_boulder",
    1343: "second_floor_final_switch",
}
SIZE = (640, 800)
INK = "#0e2229"
LIGHT = "#f0f7dd"
ACCENT = "#d3f88a"
QUIET = "#a0c3bd"
BORDER = "#31505a"
GOLD = "#ffcc75"


def verify_victory(rows, award, gym, trainer, event, roster):
    """Validate the entire fight preceding an award against reconstructed RAM."""
    won = next(i for i in range(award, 0, -1) if rows[i]["wins"] > rows[i - 1]["wins"])
    assert rows[won - 1]["trainer"] == trainer and rows[won - 1]["battle"] == 2
    assert rows[won]["map_id"] == gym
    start = won - 1
    while start and rows[start - 1]["battle"] == 2:
        start -= 1
    defeated = [
        (r["enemy_species"], r["enemy_level"])
        for r in rows[start:won]
        if r["kos"] > rows[r["step"] - 1]["kos"]
    ]
    assert sorted(defeated) == sorted(roster), (gym, defeated)
    assert any(event in r["new_event_ids"] for r in rows[start : award + 1])


def verify_league(rows, events):
    """Check each reached League fight, including both identical Dragonair."""
    lance = 2297 if 2297 in events else 2302
    last = 0
    for event, room, trainer, roster in [
        (2273, 245, 44, [(120, 54), (139, 53), (8, 54), (72, 56), (19, 56)]),
        (2281, 246, 33, [(34, 53), (44, 55), (43, 55), (34, 56), (126, 58)]),
        (2289, 247, 46, [(14, 56), (130, 56), (147, 55), (45, 58), (14, 60)]),
        (lance, 113, 47, [(22, 58), (89, 56), (89, 56), (171, 60), (66, 62)]),
        (2305, 120, 43, [(151, 61), (149, 59), (1, 61), (10, 61), (22, 63), (180, 65)]),
    ]:
        if event not in events:
            assert not rows[-1]["hof"], event
            continue
        award = events[event]
        assert award > last
        verify_victory(rows, award, room, trainer, event, roster)
        last = award
    if rows[-1]["hof"]:
        assert rows[0]["hof"] == 0
        entered = next(r for r in rows if r["hof"])
        assert entered["step"] > last
        assert entered["map_id"] == 118 and entered["mask"] == 0xFF


def verify(log):
    previous = np.zeros(8192, dtype=np.uint8)
    first = union = 0
    last = 0
    milestones = set()
    events = {}
    learned_cut = None
    trainer_victories = 0
    trainer_credits = set()
    rows = log["trace"]
    assert len(rows) == log["steps"] + 1
    for t, r in enumerate(rows):
        delta = zlib.decompress(base64.b64decode(r["wram_xor_zlib"]))
        assert len(delta) == 8192
        previous ^= np.frombuffer(delta, np.uint8)
        w = previous.tobytes()
        assert r["step"] == t and hashlib.sha256(w).hexdigest() == r["wram_sha256"]
        flags = int.from_bytes(w[0x1747:0x1887], "little")
        if not t:
            first = flags
        new_bits = (flags ^ first) & ~union
        union |= new_bits
        mask = w[0x1356]
        assert r["event_bits"] == union.bit_count()
        assert r["new_event_ids"] == [
            i for i in range(new_bits.bit_length()) if (new_bits >> i) & 1
        ]
        for event in r["new_event_ids"]:
            events[event] = t
        assert r["bag"] == list(w[0x131E : 0x131E + 2 * min(w[0x131D], 20) : 2])
        assert [
            r[k] for k in ("map_id", "x", "y", "mask", "badges", "level", "d74e", "hof")
        ] == [
            w[0x135E],
            w[0x1362],
            w[0x1361],
            mask,
            mask.bit_count(),
            w[0x118C],
            w[0x174E],
            w[0x15A2],
        ]
        for item, title in ((0x30, "card_key"), (0x2B, "secret_key"), (0x48, "scope")):
            if item in r["bag"]:
                milestones.add(title)
        for flag, title in (
            (1935, "silph_giovanni"),
            (2273, "lorelei"),
            (2281, "bruno"),
            (2289, "agatha"),
            (2297, "lance"),
            (2302, "lance"),
            (2305, "champion"),
        ):
            if flags >> flag & 1:
                milestones.add(title)
        for slot in range(min(w[0x1163], 6)):
            start = 0x1173 + 44 * slot
            for move, title in ((57, "surf"), (70, "strength")):
                if move in w[start : start + 4]:
                    milestones.add(title)
        if w[0x15A2]:
            milestones.add("hall_of_fame")
        assert milestones == set(r["milestones"]).intersection(
            {
                "card_key",
                "secret_key",
                "scope",
                "silph_giovanni",
                "lorelei",
                "bruno",
                "agatha",
                "lance",
                "champion",
                "surf",
                "strength",
                "hall_of_fame",
            }
        ), t
        assert r["stage"] == len(r["milestones"]) + mask.bit_count()
        # Check the battle roster and the party from the trace bytes as
        # well. A stale enemy or a mislabeled level would otherwise make
        # the subsequent gym proof depend on unverified JSON fields.
        for key, offset in (
            ("party", 0x1163),
            ("species", 0x116B),
            ("status", 0x116F),
            ("battle", 0x1057),
            ("trainer", 0x1031),
            ("trainer_id", 0x105D),
            ("enemy_species", 0xFE5),
            ("enemy_level", 0xFF3),
            ("active_level", 0x1022),
        ):
            assert r[key] == w[offset], (t, key)
        for key, offset in (
            ("hp", 0x116C),
            ("max_hp", 0x118D),
            ("enemy_hp", 0xFE6),
            ("enemy_max", 0xFF4),
            ("active_hp", 0x1015),
            ("active_max", 0x1023),
        ):
            assert r[key] == int.from_bytes(w[offset : offset + 2], "big"), (t, key)
        for key, offset in (
            ("moves", 0x1173),
            ("pp", 0x1188),
            ("active_moves", 0x101C),
            ("active_pp", 0x102D),
        ):
            assert r[key] == list(w[offset : offset + 4]), (t, key)
        assert r["exp"] == int.from_bytes(w[0x1179:0x117C], "big")
        if "quantities" in r:
            assert r["quantities"] == list(w[0x131F : 0x131F + 2 * len(r["bag"]) : 2])
        if "guard_pass" in r:
            assert r["guard_pass"] == bool(w[0x1728] & 64)
            assert r["strength"] == bool(w[0x1728] & 1)
            assert r["surfing"] == (w[0x1700] == 2)
            assert r["active_species"] == w[0x1014]
        if t:
            prev = rows[t - 1]
            if r["kos"] != prev["kos"]:
                assert r["kos"] == prev["kos"] + 1
                assert r["battle"] in (1, 2) and r["enemy_hp"] == 0
                assert prev["enemy_hp"] > 0
            if r["wins"] != prev["wins"]:
                assert r["wins"] == prev["wins"] + 1
                assert prev["battle"] in (1, 2) and prev["enemy_hp"] == 0
                assert r["battle"] == 0 and w[0xF0B] == 0
                if prev["battle"] == 2:
                    trainer_victories += 1
                    trainer_credits.add((97 * w[0x1031] + w[0x105D]) & 511)
        assert r["trainers"] == len(trainer_credits)
        if "trainer_victories" in r:
            assert r["trainer_victories"] == trainer_victories
        if learned_cut is None and any(
            15 in w[0x1173 + slot * 44 : 0x1177 + slot * 44]
            for slot in range(min(w[0x1163], 6))
        ):
            learned_cut = t
        if "cut_tile" in r:
            assert r["tileset"] == w[0x1367]
            assert r["front_tile"] == w[0xFC6]
            assert r["cut_tile"] == w[0xD4D]
            assert r["gym_locks"] == w[0x1773] & 3
        assert (mask & last) == last
        last = mask
        if mask & 1:
            assert w[0x1755] & 128
    assert (rows[0]["map_id"], rows[0]["level"], rows[0]["mask"], rows[0]["d74e"]) == (
        40,
        5,
        0,
        0,
    )
    if rows[-1]["d74e"] & 1:
        pickup = next(r for r in rows if 70 in r["bag"] and r["d74e"] & 2)
        delivery = next(r for r in rows if r["d74e"] & 1)
        assert pickup["map_id"] == 42 and delivery["map_id"] == 40
        assert pickup["step"] < delivery["step"] and 70 not in delivery["bag"]
    # For each badge require the preceding trainer victory on that map.
    # Count each knockout, including repeated species (Koga's two Koffing).
    for bit, gym, trainer, event, roster in [
        (1, 54, 34, 119, [(169, 12), (34, 14)]),
        (2, 65, 35, 191, [(27, 18), (152, 21)]),
        (4, 92, 36, 359, [(6, 21), (84, 18), (85, 24)]),
        (8, 134, 37, 425, [(190, 29), (30, 24), (187, 29)]),
        (16, 157, 38, 601, [(55, 37), (136, 39), (55, 37), (143, 43)]),
        (32, 178, 40, 865, [(38, 38), (42, 37), (119, 38), (149, 43)]),
        (64, 166, 39, 665, [(33, 42), (163, 40), (164, 42), (20, 47)]),
        (128, 45, 29, 81, [(18, 45), (118, 42), (16, 44), (7, 45), (1, 50)]),
    ]:
        if not last & bit:
            continue
        award = next(r["step"] for r in rows if r["mask"] & bit)
        assert rows[award]["map_id"] == gym
        verify_victory(rows, award, gym, trainer, event, roster)
    for event, room, trainer, roster in [
        (1703, 202, 29, [(34, 25), (18, 24), (2, 29)]),
        (1856, 212, 42, [(151, 37), (12, 38), (22, 35), (149, 35), (180, 40)]),
        (1935, 235, 29, [(167, 37), (2, 35), (18, 37), (16, 41)]),
        (1318, 33, 42, [(151, 47), (18, 45), (12, 45), (22, 47), (149, 50), (180, 53)]),
    ]:
        if event in events:
            verify_victory(rows, events[event], room, trainer, event, roster)
    verify_league(rows, events)
    if "fossil" in rows[-1]["milestones"]:
        assert any(1401 in r["new_event_ids"] for r in rows)
        assert any({0x29, 0x2A}.intersection(r["bag"]) for r in rows)
    if "ticket" in rows[-1]["milestones"]:
        assert all(union >> i & 1 for i in (152, 1345, 1371, 1372))
        assert any(r["map_id"] == 88 and 0x3F in r["bag"] for r in rows)
    if "hm01" in rows[-1]["milestones"]:
        assert union >> 1504 & 1
        assert any(r["map_id"] == 101 and 0xC4 in r["bag"] for r in rows)
    if "cut" in rows[-1]["milestones"]:
        assert learned_cut is not None
        assert any(0xC4 in r["bag"] for r in rows[:learned_cut])
        if last & 4:
            entered = next(r["step"] for r in rows if r["map_id"] == 92)
            assert any(
                r["map_id"] == 5 and r["cut_tile"] == 0x3D
                for r in rows[learned_cut:entered]
            )
            thunder = next(r["step"] for r in rows if r["mask"] & 4)
            assert any(
                r["map_id"] == 92 and r["gym_locks"] == 3 for r in rows[entered:thunder]
            )
    if last & 8:
        rainbow = next(r["step"] for r in rows if r["mask"] & 8)
        assert any(
            r["map_id"] == 134 and r["tileset"] == 7 and r["cut_tile"] == 0x50
            for r in rows[:rainbow]
        )
    print("Verified WRAM at", len(rows), "decisions including reset")


def name(r):
    m = r["map_id"]
    return NAMES.get(m, f"Map {m}")


def game_image(shades):
    game = Image.fromarray(PALETTE[shades])
    return game.resize((640, 576), Image.Resampling.NEAREST)


def compose(shades, r, total):
    canvas = Image.new("RGB", SIZE, INK)
    canvas.paste(game_image(shades))
    d = ImageDraw.Draw(canvas)

    def text(x, y, label, size=16, color=LIGHT, mono=False, anchor="lm"):
        d.text((x, y), label, font=font(size, True, mono), anchor=anchor, fill=color)

    d.rectangle((0, 576, 639, 580), fill=BORDER)
    d.rectangle((0, 576, int(639 * r["step"] / total), 580), fill=ACCENT)
    text(20, 609, name(r), 20 if len(name(r)) > 14 else 24)
    text(321, 610, f"{r['x']:02d}, {r['y']:02d}", 17, QUIET, True, "rm")
    phase = (
        "HALL OF FAME"
        if r["hof"]
        else (
            "POKÉDEX"
            if "pokedex" in r["milestones"]
            else "PARCEL"
            if r["d74e"] & 2
            else "OAK"
        )
    )
    if r["badges"] and not r["hof"]:
        phase = {
            1: "BOULDER",
            3: "CASCADE",
            7: "THUNDER",
            15: "RAINBOW",
            31: "SOUL",
            63: "MARSH",
            127: "VOLCANO",
            255: "8 BADGES",
        }.get(r["mask"], f"{r['badges']} BADGES")
        if "fossil" in r["milestones"] and r["mask"] == 1:
            phase = "FOSSIL"
        if r["mask"] == 3:
            for key, label in (("ticket", "TICKET"), ("hm01", "HM01"), ("cut", "CUT")):
                if key in r["milestones"]:
                    phase = label
    if r["battle"]:
        phase = "TRAINER" if r["battle"] == 2 else "WILD BATTLE"
        if r["battle"] == 2:
            phase = {
                25: "RIVAL",
                29: "GIOVANNI",
                30: "ROCKET",
                33: "BRUNO",
                34: "BROCK",
                35: "MISTY",
                36: "SURGE",
                37: "ERIKA",
                38: "KOGA",
                39: "BLAINE",
                40: "SABRINA",
                42: "RIVAL",
                43: "CHAMPION",
                44: "LORELEI",
                46: "AGATHA",
                47: "LANCE",
            }.get(r["trainer"], phase)
    d.rounded_rectangle((360, 592, 619, 626), 7, fill=GOLD if r["battle"] else ACCENT)
    text(490, 610, f"STAGE {r['stage']:02d}   /   {phase}", 16, INK, False, "mm")
    d.line((20, 638, 620, 638), BORDER)
    active = bool(r["battle"] and r.get("active_species") and r["active_max"])
    species_id = r["active_species"] if active else r["species"]
    species = {153: "BULBASAUR", 9: "IVYSAUR", 154: "VENUSAUR", 2: "KANGASKHAN"}.get(
        species_id, f"MON {species_id}"
    )
    level = r["active_level"] if active else r["level"]
    hp = r["active_hp"] if active else r["hp"]
    maximum = r["active_max"] if active else r["max_hp"]
    text(20, 666, f"{species} LV {level}", 16, ACCENT, True)
    text(302, 666, f"{hp}/{maximum} HP", 17, LIGHT, True, "rm")
    d.rounded_rectangle((20, 688, 302, 698), 5, fill=BORDER)
    ratio = min(1, hp / max(maximum, 1))
    if ratio:
        d.rounded_rectangle(
            (20, 688, 20 + round(282 * ratio), 698),
            5,
            fill=ACCENT if ratio > 0.35 else GOLD,
        )
    text(360, 666, "BADGES", 17, QUIET, True)
    text(619, 666, f"{r['badges']} / 8", 18, LIGHT, True, "rm")
    for j in range(8):
        x = 370 + 34 * j
        d.polygon(
            ((x, 682), (x + 11, 693), (x, 704), (x - 11, 693)),
            fill=GOLD if (r["mask"] >> j) & 1 else BORDER,
        )
    d.line((20, 717, 620, 717), BORDER)
    for x, label, val in [
        (20, "STEP", str(r["step"])),
        (116, "INPUT", r["action"] or "—"),
        (222, "WINS", str(r["wins"])),
        (320, "EVENT BITS", str(r["event_bits"])),
        (475, "RETURN", f"{r['episode_return']:+.2f}"),
    ]:
        text(x, 741, label, 14, QUIET)
        text(x, 772, val, 22, LIGHT, True)
    return canvas


def milestones(rows, frames, stride):
    seen = set()
    opponents = set()
    for t, r in enumerate(rows):
        prev = rows[max(0, t - 1)]
        if r["map_id"] not in seen:
            seen.add(r["map_id"])
            candidates = [
                i
                for i in range(t, min(t + 7, len(rows)))
                if rows[i]["map_id"] == r["map_id"]
            ]
            arrival = next(
                (
                    i
                    for i in candidates
                    if (not t or i >= t + 2) and np.std(frames[i * stride]) > 0.48
                ),
                t,
            )
            yield arrival, name(r)
        if not prev["d74e"] & 2 and r["d74e"] & 2:
            yield t, "parcel_pickup"
        if not prev["d74e"] & 1 and r["d74e"] & 1:
            yield t, "parcel_delivery"
        if "pokedex" in r["milestones"] and "pokedex" not in prev["milestones"]:
            yield t, "pokedex"
        wins = r.get("trainer_victories", r["trainers"])
        if wins > prev.get("trainer_victories", prev["trainers"]):
            yield t, f"trainer_{wins}"
        if "fossil" in r["milestones"] and "fossil" not in prev["milestones"]:
            yield t, "mt_moon_fossil"
        if 1401 in r["new_event_ids"]:
            yield t, "mt_moon_super_nerd"
        for event in r["new_event_ids"]:
            if event in QUEST_EVENTS:
                yield t, QUEST_EVENTS[event]
        if "cut" in r["milestones"] and "cut" not in prev["milestones"]:
            yield t, "learned_cut"
        if (
            r["map_id"] == 5
            and r.get("cut_tile") == 0x3D
            and prev.get("cut_tile") != 0x3D
            and "cut" in r["milestones"]
        ):
            yield t, "cut_tree"
        if (
            r["map_id"] == 134
            and r.get("cut_tile") == 0x50
            and prev.get("cut_tile") != 0x50
        ):
            yield t, "gym_cut"
        for key in (
            "scope",
            "flute",
            "snorlax12",
            "teeth",
            "hm03",
            "hm04",
            "surf",
            "strength",
            "card_key",
            "silph_giovanni",
            "secret_key",
            "lorelei",
            "bruno",
            "agatha",
            "lance",
            "champion",
        ):
            if key in r["milestones"] and key not in prev["milestones"]:
                yield t, key
        for key in ("surfing", "strength", "guard_pass"):
            if r.get(key) and not prev.get(key) and key not in seen:
                seen.add(key)
                yield t, f"first_{key}"
        if r["party"] > prev["party"]:
            yield t, f"party_{r['party']}"
        if r["map_id"] == 21 and prev["map_id"] == 82:
            yield t, "rock_tunnel_exit"
        if 117 in r["moves"] and 117 not in prev["moves"]:
            yield t, "bide"
        if 75 in r["moves"] and 75 not in prev["moves"]:
            yield t, "razor_leaf"
        if 72 in r["moves"] and 72 not in prev["moves"]:
            yield t, "mega_drain"
        if 92 in r["moves"] and 92 not in prev["moves"]:
            yield t, "toxic"
        if r["battle"] == 2:
            enemy = (r["trainer"], r["enemy_species"])
            labels = {
                (34, 169): "brock_geodude",
                (34, 34): "brock_onix",
                (35, 27): "misty_staryu",
                (35, 152): "misty_starmie",
                (42, 150): "ship_rival_pidgeotto",
                (36, 6): "surge_voltorb",
                (36, 84): "surge_pikachu",
                (36, 85): "surge_raichu",
                (37, 190): "erika_victreebel",
                (37, 30): "erika_tangela",
                (37, 187): "erika_vileplume",
                (38, 143): "koga_weezing",
                (40, 149): "sabrina_alakazam",
                (39, 20): "blaine_arcanine",
                (29, 1): "giovanni_rhydon",
                (44, 19): "lorelei_lapras",
                (33, 126): "bruno_machamp",
                (46, 14): "agatha_gengar",
                (47, 66): "lance_dragonite",
                (43, 180): "champion_charizard",
            }
            if (
                enemy in labels
                and enemy not in opponents
                and 0 < r["enemy_hp"] < r["enemy_max"]
            ):
                opponents.add(enemy)
                yield t, labels[enemy]
        if r["wins"] == 1 and not prev["wins"]:
            yield t, "first_wild_win"
        if r["badges"] > prev["badges"]:
            yield t, f"badge_{r['badges']}"
        if r["level"] > prev["level"]:
            yield t, f"level_{r['level']}"
        if r["species"] != prev["species"]:
            yield t, f"evolution_{r['species']}"
        if (
            r["hp"] == r["max_hp"]
            and r["hp"] > prev["hp"]
            and r["map_id"] in (41, 58, 64, 68, 81, 89, 133, 141, 154, 171, 174, 182)
        ):
            yield t, "center_heal"
        if r["hof"] > prev["hof"]:
            # Oak's dialogue precedes a long fade. Keep that last clear
            # frame and the exact WRAM registration as separate stills.
            for i in range(t - 1, -1, -1):
                if rows[i]["map_id"] != r["map_id"]:
                    break
                if np.std(frames[i * stride]) >= 0.6:
                    yield i, "oak_congratulations"
                    break
            yield t, "hall_of_fame"
    yield len(rows) - 1, "finish"


def render(args):
    log = json.loads(args.input.with_suffix(".trace.json").read_text())
    verify(log)
    if args.verify_only:
        return
    frames = np.load(args.input.with_suffix(".frames.npy"), mmap_mode="r")
    rows = log["trace"]
    stride = log["samples_per_decision"]
    total = log["steps"]
    assert stride and frames.shape == (1 + total * stride, 144, 160)
    args.screens.mkdir(exist_ok=True, parents=True)
    # Seekable chapters refer to the exact captured frame used for the PNG.
    # The first frame is held for 30 ticks, hence 29 extra ticks thereafter.
    titles = {
        "parcel_pickup": "Oak's Parcel",
        "pokedex": "Delivery and Pokédex",
        "first_wild_win": "First wild victory",
        "brock_geodude": "Brock · Geodude",
        "brock_onix": "Brock · Onix",
        "evolution_9": "Ivysaur",
        "mt_moon_fossil": "Mt. Moon fossil",
        "misty_staryu": "Misty · Staryu",
        "misty_starmie": "Misty · Starmie",
        "cerulean_rival": "Cerulean rival",
        "nugget": "Nugget Bridge",
        "bridge_rocket": "Bridge Rocket",
        "cell_separator": "Cell Separator",
        "ss_ticket": "S.S. Ticket",
        "rocket_thief": "Cerulean Rocket",
        "ship_rival_pidgeotto": "S.S. Anne rival",
        "helped_captain": "S.S. Anne captain",
        "hm01": "HM01",
        "learned_cut": "Learned Cut",
        "cut_tree": "Cut in Vermilion",
        "second_switch": "Both switches",
        "surge_raichu": "Lt. Surge · Raichu",
        "rock_tunnel_exit": "Rock Tunnel exit",
        "gym_cut": "Cut in Celadon Gym",
        "erika_victreebel": "Erika · Victreebel",
        "erika_tangela": "Erika · Tangela",
        "erika_vileplume": "Erika · Vileplume",
        "hideout_giovanni": "Rocket Hideout · Giovanni",
        "silph_rival": "Silph Co. · Rival",
        "route_22_rival": "Route 22 · Rival",
        "earth_check": "Final badge check",
        "first_boulder_switch": "Victory Road 1F · Switch",
        "second_floor_switch": "Victory Road 2F · Switch",
        "third_floor_switch": "Victory Road 3F · Switch",
        "dropped_boulder": "Victory Road 3F · Boulder drop",
        "second_floor_final_switch": "Victory Road 2F · Final switch",
        "scope": "Silph Scope",
        "flute": "Poké Flute",
        "snorlax12": "Route 12 · Snorlax",
        "teeth": "Gold Teeth",
        "hm03": "HM03",
        "hm04": "HM04",
        "party_2": "Second party member",
        "strength": "Learned Strength",
        "surf": "Learned Surf",
        "first_surfing": "Surf on water",
        "first_strength": "Strength in use",
        "first_guard_pass": "Saffron guard",
        "card_key": "Card Key",
        "silph_giovanni": "Silph Co. · Giovanni",
        "secret_key": "Secret Key",
        "evolution_154": "Venusaur",
        "mega_drain": "Learned Mega Drain",
        "toxic": "Learned Toxic",
        "lorelei": "Defeated Lorelei",
        "bruno": "Defeated Bruno",
        "agatha": "Defeated Agatha",
        "lance": "Defeated Lance",
        "champion_charizard": "Champion · Charizard",
        "champion": "Champion victory",
        "oak_congratulations": "Hall of Fame",
    }
    chapters = {0: name(rows[0])}
    index = []
    for j, (event_step, label) in enumerate(
        sorted(milestones(rows, frames, stride)), 1
    ):
        # The game's fade to white often coincides with the RAM update.
        # Evolution text precedes that update. Victory is visible after it.
        # Keep the event and screenshot timestamps separate in the index.
        direction = -1 if label.startswith("evolution_") else 1
        i = event_step
        for distance in range(6):
            candidate = event_step + direction * distance
            if (
                not 0 <= candidate <= total
                or rows[candidate]["map_id"] != rows[event_step]["map_id"]
            ):
                break
            if np.std(frames[candidate * stride]) >= 0.6:
                i = candidate
                break
        stem = re.sub("[^a-z0-9]+", "_", label.lower())
        path = args.screens / f"{j:02}_{stem}_{i:05}.png"
        compose(frames[i * stride], rows[i], total).save(path)
        tick = i * stride + 29 if i else 0
        index.append(
            dict(
                step=i,
                event_step=event_step,
                file=path.name,
                seconds=round(tick / 30, 3),
                frame=tick,
                sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
            )
        )
        if label.startswith("badge_"):
            gained = rows[event_step]["mask"] ^ rows[event_step - 1]["mask"]
            badge = (
                "Boulder",
                "Cascade",
                "Thunder",
                "Rainbow",
                "Soul",
                "Marsh",
                "Volcano",
                "Earth",
            )[gained.bit_length() - 1]
            chapters[tick] = f"{badge} Badge"
        elif label in titles:
            chapters[tick] = titles[label]
        elif label in {
            "Route 2",
            "Viridian Forest",
            "Pewter City",
            "Pewter Gym",
            "Route 3",
            "Mt. Moon 1F",
            "Mt. Moon B2F",
            "Cerulean City",
            "Cerulean Gym",
            "Route 24",
            "Route 25",
            "Bill's House",
            "Route 5",
            "Route 6",
            "Vermilion City",
            "S.S. Anne 1F",
            "Captain's Room",
            "Vermilion Gym",
            "Route 9",
            "Route 10",
            "Rock Tunnel 1F",
            "Rock Tunnel B1F",
            "Lavender Town",
            "Route 8",
            "West Underground",
            "Route 7",
            "Celadon City",
            "Celadon Gym",
            "Rocket Hideout B1F",
            "Pokémon Tower 1F",
            "Fuchsia City",
            "Fuchsia Gym",
            "Safari Gate",
            "Saffron City",
            "Silph Co. 1F",
            "Saffron Gym",
            "Cinnabar Island",
            "Mansion 1F",
            "Cinnabar Gym",
            "Viridian Gym",
            "Victory Road 1F",
            "Indigo Lobby",
        }:
            chapters[tick] = label
    args.output.with_suffix(".milestones.json").write_text(
        json.dumps(index, indent=2) + "\n"
    )
    metadata = args.output.with_suffix(".ffmetadata")
    starts = sorted(chapters)
    ends = [*starts[1:], len(frames) + 88]
    metadata.write_text(
        ";FFMETADATA1\n"
        + "".join(
            f"[CHAPTER]\nTIMEBASE=1/30\nSTART={t}\nEND={end}\ntitle={chapters[t]}\n"
            for t, end in zip(starts, ends, strict=True)
        )
    )
    cmd = [
        "ffmpeg",
        "-nostdin",
        "-loglevel",
        "error",
        "-y",
        "-f",
        "rawvideo",
        "-pix_fmt",
        "rgb24",
        "-s",
        f"{SIZE[0]}x{SIZE[1]}",
        "-r",
        "30",
        "-i",
        "pipe:0",
        "-f",
        "ffmetadata",
        "-i",
        str(metadata),
        "-map",
        "0:v:0",
        "-map_chapters",
        "1",
        "-an",
        "-c:v",
        "libx264",
        "-crf",
        "16",
        "-preset",
        "veryfast",
        "-pix_fmt",
        "yuv420p",
        "-movflags",
        "+faststart",
        str(args.output),
    ]
    with subprocess.Popen(cmd, stdin=subprocess.PIPE) as proc:
        assert proc.stdin is not None
        # The HUD is constant within a decision. Only the native image
        # changes between its samples.
        canvas = None
        for i, frame in enumerate(frames):
            t = (i + stride - 1) // stride
            if canvas is None or (i - 1) % stride == 0:
                canvas = compose(frame, rows[t], total)
            else:
                canvas.paste(game_image(frame))
            buf = canvas.tobytes()
            proc.stdin.write(
                buf * (30 if i == 0 else 60 if i == len(frames) - 1 else 1)
            )
        proc.stdin.close()
        if proc.wait():
            raise RuntimeError("Encoding failed")
    info = json.loads(
        subprocess.check_output(
            [
                "ffprobe",
                "-v",
                "error",
                "-show_streams",
                "-show_chapters",
                "-of",
                "json",
                str(args.output),
            ]
        )
    )
    (stream,) = [s for s in info["streams"] if s["codec_type"] == "video"]
    assert all(s["codec_type"] != "audio" for s in info["streams"])
    assert [c["tags"]["title"] for c in info["chapters"]] == [
        chapters[t] for t in starts
    ]
    assert (
        stream["codec_name"] == "h264" and (stream["width"], stream["height"]) == SIZE
    )
    assert int(stream["nb_frames"]) == len(frames) + 88
    args.output.with_suffix(".ffprobe.json").write_text(
        json.dumps(info, indent=2) + "\n"
    )
    print(args.output, stream["nb_frames"], stream["duration"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=Path("target/kanto_eval.json"))
    parser.add_argument("--output", type=Path, default=Path("target/kanto_rl_run.mp4"))
    parser.add_argument("--screens", type=Path, default=Path("target/kanto_milestones"))
    parser.add_argument("--verify-only", action="store_true")
    render(parser.parse_args())
