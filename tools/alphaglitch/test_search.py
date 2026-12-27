"""CPU-only checks for SAVE partitions, selection, movie ancestry and published data."""

import sys
from hashlib import sha256
from pathlib import Path

if __package__ in (None, "", "alphaglitch"):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from tools.alphaglitch.discover_hof import choose, events, lineage
from tools.alphaglitch.search import OUT, batch, load, opening
from tools.alphaglitch.sweep_save_atlas import CHECKSUM, SAVE_FIRST, intervals
from tools.alphaglitch.verify_routes import ARCHIVE, read_archive


def test_cut_partition():
    # Two writes retire together at cycle 8, so the intermediate battery
    # cannot appear in a cut. A changed byte outside the checksum still
    # creates a distinct battery. A redundant write does not.
    trace = [
        (2, 0, CHECKSUM, 0, 255),
        (3, 0, CHECKSUM, 255, 255),
        (4, 1, 65535, 0, 0),
        (5, 1, SAVE_FIRST, 0, 1),
        (6, 1, CHECKSUM, 255, 254),
        (7, 1, 1, 0, 32),
        (8, 1, CHECKSUM, 254, 253),
        (8, 1, SAVE_FIRST, 1, 2),
        (8, 2, 65535, 0, 0),
        (12, 3, 65535, 0, 0),
    ]
    valid, ticks, final = intervals(bytes(32768), trace, 0, 10)
    assert ticks == [0, 4, 8, 12]
    assert [c["cycles"] for c in valid] == [[2, 4], [6, 6], [7, 7], [8, 12]]
    assert [c["frames"] for c in valid] == [[11, 11], None, None, [12, 13]]
    for time in range(13):
        data = bytearray(32768)
        for ts, _, address, _, value in trace:
            if ts <= time and address != 65535:
                data[address] = value
        found = [c for c in valid if c["cycles"][0] <= time <= c["cycles"][1]]
        if sum(data[SAVE_FIRST : CHECKSUM + 1]) % 256 == 255:
            assert (
                len(found) == 1 and found[0]["sram_sha256"] == sha256(data).hexdigest()
            )
        else:
            assert not found
    assert sha256(final).hexdigest() == valid[-1]["sram_sha256"]


def test_elite_round_robin_and_ragged_inputs():
    assert choose([0, 1, 2, 3, 4], lambda i: i // 2, 4) == [0, 2, 4, 1]
    data, lengths = batch([b"\x80\x01", b"", b"\x02"])
    assert lengths.tolist() == [2, 0, 1]
    assert data.tolist() == [[128, 0, 2], [1, 0, 0]]


def test_published_trace_graph(monkeypatch):
    monkeypatch.chdir(Path(__file__).resolve().parents[2])
    summary = load(OUT / "discovery_summary.json")
    verified = summary["verified"]
    assert sha256(ARCHIVE.read_bytes()).hexdigest() == verified["archive_sha256"]
    nodes, movies = read_archive()
    assert all(edge["parent"] < i for i, edge in nodes.items())
    assert len(movies) == len({m["movie_sha256"] for m in movies}) == verified["movies"]
    assert sum(m["full_bus_checks"] for m in movies) == verified["full_bus_checks"]
    assert sum(r["family_size"] for r in summary["routes"]) == len(movies)
    assert min(m["frames"] for m in movies) == summary["routes"][0]["frames"]
    for row in summary["routes"]:
        path = OUT / row["movie"]
        assert sha256(path.read_bytes()).hexdigest() == row["movie_sha256"]
        i = row["node"]
        assert lineage(nodes, i) == row["lineage"]
        first, second = opening({"events": events(nodes, i)})
        second += bytes(row["frames"] - len(first) - len(second))
        assert (first, second) == opening(load(path))
        assert [len(first), len(second)] == row["boot_frames"]
    atlas = OUT / "save_atlas.json"
    assert sha256(atlas.read_bytes()).hexdigest() == summary["save_atlas"]["sha256"]
    assert summary["save_atlas"]["pyboy_intervals"] == sum(
        bool(c["frames"]) for c in load(atlas)["cuts"]
    )
