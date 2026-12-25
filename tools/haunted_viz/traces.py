"""Portable, pickle-free CPU trace reader. Coordinates are external scores only."""

from __future__ import annotations

import json
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

# Interior IDs group under the district containing the entrance. Only use
# these anchors on the overview. The detail camera uses each real room map.
DISTRICT = {
    n: region
    for lo, hi, region in (
        (37, 40, 0),
        (41, 45, 1),
        (46, 51, 13),
        (52, 58, 2),
        (59, 61, 15),
        (62, 67, 3),
        (68, 68, 15),
        (69, 72, 16),
        (73, 75, 17),
        (76, 78, 18),
        (79, 80, 19),
        (81, 83, 21),
        (84, 86, 22),
        (87, 87, 23),
        (88, 88, 36),
        (89, 104, 5),
        (108, 108, 34),
        (113, 118, 9),
        (119, 119, 16),
        (120, 120, 9),
        (121, 121, 18),
        (122, 136, 6),
        (137, 149, 4),
        (150, 164, 7),
        (165, 173, 8),
        (174, 174, 9),
        (175, 183, 10),
        (184, 184, 26),
        (189, 189, 23),
        (193, 193, 33),
        (194, 194, 34),
        (196, 196, 3),
        (197, 197, 13),
        (198, 198, 34),
        (199, 203, 6),
        (207, 213, 10),
        (214, 216, 8),
        (217, 222, 7),
        (232, 232, 21),
        (233, 236, 10),
        (245, 247, 9),
    )
    for n in range(lo, hi + 1)
}
NAMES = {
    **dict(
        enumerate(
            (
                "Pallet",
                "Viridian",
                "Pewter",
                "Cerulean",
                "Lavender",
                "Vermilion",
                "Celadon",
                "Fuchsia",
                "Cinnabar",
                "Indigo",
                "Saffron",
            )
        )
    ),
    **{n: f"Route {n - 11}" for n in range(12, 37)},
    37: "Home",
    38: "Bedroom",
    40: "Oak’s Lab",
    41: "Viridian Center",
    42: "Mart",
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


@dataclass
class Track:
    lane: str
    generation: int
    time: np.ndarray
    maps: np.ndarray
    x: np.ndarray
    y: np.ndarray
    mode: np.ndarray  # 0 ghost, 1 human, 2 SELECT
    completion: int | None = None
    goal: int = 0
    # Frozen Blood evaluations have an archive node ID, not a generation ID.
    node: int | None = None
    badges: np.ndarray | None = None

    def index(self, t: int) -> int:
        return int(self.time.searchsorted(t, side="right")) - 1


def recorded(path: Path) -> list[Track]:
    info = json.loads((path / "capture.json").read_text())
    result = []
    for i, lane in enumerate(info["lanes"]):
        with np.load(path / f"lane{i:02}.npz", allow_pickle=False) as a:
            mode = np.where(a["mask"] & 4, 2, a["mask"] != 0)
            result.append(
                Track(
                    f"{i + 1:02}",
                    0,
                    a["frame"],
                    a["map_id"],
                    a["x"],
                    a["y"],
                    mode,
                    lane["frames"] - 1 if lane["finished"] else None,
                    info["goal"],
                )
            )
    return result


def _columns(data: dict[str, Any], name: str) -> list[Track]:
    maps = np.asarray(data.get("map_id", data.get("map")))
    if maps.ndim not in (1, 2) or not maps.size:
        raise ValueError(f"{name}: expected [time] or [time, lane] map_id")
    shape = (len(maps), 1) if maps.ndim == 1 else maps.shape

    def col(key: str, default: Any = 0) -> np.ndarray:
        value = np.asarray(data.get(key, default))
        if value.ndim == 1 and len(value) == shape[0]:
            value = value[:, None]
        if not np.issubdtype(value.dtype, np.number) and value.dtype != np.bool_:
            raise ValueError(f"{name}: {key} must be numeric")
        if not np.isfinite(value).all() or not np.equal(value, np.floor(value)).all():
            raise ValueError(f"{name}: invalid {key}")
        return np.broadcast_to(value, shape).astype(np.int64)

    if "x" not in data or "y" not in data:
        raise ValueError(f"{name}: missing x or y")
    maps = col("map_id", maps)
    if np.any((maps < -1) | (maps > 247) | (maps == 11)):
        raise ValueError(f"{name}: invalid Red map ID (use -1 for boot)")
    x, y = col("x"), col("y")
    gen = col("generation", data.get("gen", 0))
    time = col("frame", data.get("step", np.arange(shape[0])))
    # In a Kanto evaluation JSON 'mask' means badges, not controller input.
    mode = np.where(
        col("paused", data.get("select", 0)),
        2,
        col("sabotage", data.get("human", 0)) != 0,
    )
    tracks = []
    for lane in range(shape[1]):
        for g in np.unique(gen[:, lane]):
            use = gen[:, lane] == g
            t = time[use, lane]
            if np.any(np.diff(t) <= 0):
                raise ValueError(
                    f"{name}: frame/step must increase per lane and generation"
                )
            tracks.append(
                Track(
                    f"{name}.{lane + 1}" if shape[1] > 1 else name,
                    int(g),
                    t,
                    maps[use, lane],
                    x[use, lane],
                    y[use, lane],
                    mode[use, lane],
                )
            )
    return tracks


def read(path: Path) -> list[Track]:
    """Read time-major NPZ/JSON, lane-keyed rows or Blood's Kanto evaluation."""
    if path.is_dir():
        return recorded(path)
    if path.suffix == ".npz":
        with np.load(path, allow_pickle=False) as archive:
            data = dict(archive)
        if {"mask", "joy", "idle", "decisions"} <= data.keys():
            data["paused"] = data["mask"] & 4
            data["sabotage"] = data["mask"] != 0
        # GPU trace columns are subsampled environment lanes. In Wave 1's
        # power-on files physical is a per-frame action ID, not a bit mask.
        if "sabotage_active" in data:
            data["sabotage"] = data["sabotage_active"]
        if {"physical", "frame", "map", "released", "rom_sha256"} <= data.keys():
            keys = data["physical"][data["frame"]]
            data["paused"] = keys >= 8
            data["sabotage"] = keys != 0
            # Map zero before the bedroom is an uninitialized scorer byte.
            starts = np.flatnonzero(data["map"] == 38)
            if len(starts):
                data["map"] = data["map"].astype(np.int64)
                data["map"][: starts[0]] = -1
        tracks = _columns(data, path.stem)
        if "lane" in data and "sabotage_active" in data:
            for t, lane in zip(tracks, data["lane"], strict=True):
                t.lane = f"Lane {lane}"
        return tracks
    doc = json.loads(path.read_text())
    if isinstance(doc, dict) and "traces" in doc:
        return [
            track
            for i, d in enumerate(doc["traces"])
            for track in _columns(
                {"generation": doc.get("generation", 0), **d}, str(d.get("lane", i + 1))
            )
        ]
    rows = doc.get("trace", doc.get("rows", doc)) if isinstance(doc, dict) else doc
    if isinstance(rows, dict):
        return _columns(rows, path.stem)
    if not rows:
        raise ValueError(f"{path}: empty trace")
    generation = doc.get("generation", 0) if isinstance(doc, dict) else 0
    node = doc.get("training_node") if isinstance(doc, dict) else None
    groups: dict[str, list] = {}
    for row in rows:
        lane = str(row.get("lane", row.get("env_id", path.stem)))
        groups.setdefault(lane, []).append(row)
    result = []
    for lane, group in groups.items():
        data = {
            k: [r.get(k, 0) for r in group]
            for k in ("frame", "step", "sabotage", "select", "paused", "human")
            if any(k in r for r in group)
        }
        for k in ("x", "y", "map_id" if "map_id" in group[0] else "map"):
            data[k] = [r[k] for r in group]
        data["generation"] = [
            r.get("generation", r.get("gen", generation)) for r in group
        ]
        tracks = _columns(data, lane)
        if node is not None and len(tracks) == 1 and "badges" in group[0]:
            t = tracks[0]
            t.node = t.generation = int(node)
            t.lane = "Frozen policy"
            t.badges = np.array([r["badges"] for r in group])
            for row in group:
                if row.get("hof"):
                    t.goal = 9
                    t.completion = int(row["step"])
                    break
        result.extend(tracks)
    return result


def generations(paths: Iterable[Path]) -> dict[int, list[Track]]:
    groups: dict[int, list[Track]] = {}
    for path in paths:
        for t in read(path):
            groups.setdefault(t.generation, []).append(t)
    return dict(sorted(groups.items()))
