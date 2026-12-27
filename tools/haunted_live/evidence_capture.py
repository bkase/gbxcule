"""Read-only LCD and telemetry export from the frozen Kanto proof tape."""

import json
from hashlib import file_digest, sha256
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from numpy.typing import NDArray

from tools.haunted_live import harness as h
from tools.haunted_live import kanto_model as km
from tools.haunted_live import kanto_runner as runner
from tools.haunted_live import kanto_sm83 as hw
from tools.haunted_live import kanto_starter as starter
from tools.haunted_live import kanto_train as train

HOF = h.ROOT / "target/haunted_live/hof"
FRAMES = 1_840_579
WIDTH, HEIGHT = 160, 144
PIXELS = WIDTH * HEIGHT
MANIFEST = "hof-manifest.json"
MANIFEST_SHA = "638a060a847f621c419da41967e6f7f729e1439730ed83e65f8ef3a9630498ed"
GRAY = "hof-lcd.gray"
INDEX = "hof-lcd.frames.npy"
TELEMETRY = "hof-telemetry.npy"
REPORT = "hof-lcd.json"


def digest(path: Path) -> str:
    with path.open("rb") as f:
        return file_digest(f, "sha256").hexdigest()


def inputs(directory: Path) -> dict:
    """Pin the entire proof, including upload boundaries and all decision frames."""
    raw = (directory / MANIFEST).read_bytes()
    if sha256(raw).hexdigest() != MANIFEST_SHA:
        raise ValueError("expected the frozen Hall of Fame manifest")
    manifest = json.loads(raw)
    for name, spec in manifest["files"].items():
        if digest(directory / name) != spec["sha256"]:
            raise ValueError(f"changed input {name}")
    return manifest


def sample_mask(manifest: dict) -> NDArray[np.uint8]:
    """One byte per source frame including the pre-tape fixture at index 0."""
    mask = np.zeros(FRAMES + 1, dtype="u1")
    mask[::4] = 1
    mask[:26_001] = 1
    mask[1_832_000:] = 1
    swap = manifest["uploads"][80]
    mask[swap["start_frame"] - 600 : swap["end_frame"] + 601] = 1
    for name, event in manifest["milestones"].items():
        frame = event["frame"]
        # Badge dialogue precedes the WRAM bit, sometimes by ~1,800 frames.
        lead = 2_400 if name in runner.BADGES else 900
        mask[max(0, frame - lead) : frame + 901] = 1
    return mask


def weight_counts(manifest: dict) -> NDArray[np.uint32]:
    """Count wire bytes, excluding the boot loader, record headers, CRC and chords."""
    marks = np.zeros(manifest["frames"] + 1, dtype="u1")
    for upload in manifest["uploads"]:
        pos = upload["crc_start_frame"]
        for _, _, count in hw.WEIGHTS:
            if upload["section"] == 0:
                pos += 5  # bank, address, length
            marks[pos : pos + count] = 1
            pos += count
    return np.cumsum(marks, dtype=np.uint32)


def telemetry(
    manifest: dict, trace: runner.Replay, lcd: Path, state: bytes, tape: bytes
) -> np.ndarray:
    """Index actual post-frame Red/private RAM independently of LCD sampling."""
    extra = ["species", "party", "bag", "item", "lcdc"]
    fields = [
        ("u1", extra + ["map", "battle", "badges", "level", "hof", "pad", "joy"]),
        ("<u2", ["latch", "prng", "decisions", "section", "battles"]),
        ("<u4", ["weights"]),
    ]
    data = np.zeros(len(tape) + 1, [(key, t) for t, keys in fields for key in keys])
    w = state[h.WRAM : h.WRAM + 8192]
    for key, at in zip(
        [*extra[:4], "map", "battle", "badges", "level", "hof"],
        [0x1164, 0x1163, 0x131D, 0x131E, 0x135E, 0x1057, 0x1356, 0x118C, 0x15A2],
        strict=True,
    ):
        data[key][0] = w[at]
    data["lcdc"][0] = state[31 + 8352]
    values = np.fromfile(lcd / "info", dtype="u1").reshape(len(tape), len(extra))
    for key, col in zip(extra, values.T, strict=True):
        data[key][1:] = col
    data["pad"][1:] = np.frombuffer(tape, "u1")
    data["weights"] = weight_counts(manifest)
    rows = bytearray()
    for status, private, _, _ in trace.frames(include_events=True):
        rows.extend((status[0], status[3], status[6], status[7], status[28], status[9]))
        rows.extend(private[:8])
    raw = np.frombuffer(rows, "u1").reshape(len(tape), 14)
    for j, key in enumerate(("map", "battle", "badges", "level", "hof", "joy")):
        data[key][1:] = raw[:, j]
    active = manifest["milestones"]["activation"]["frame"]
    for j, key in enumerate(("latch", "prng", "decisions", "section")):
        data[key][active:] = raw[active - 1 :, 6:].view("<u2")[:, j]
    battle = data["battle"] != 0
    data["battles"][1:] = np.cumsum(battle[1:] & ~battle[:-1])
    if (
        data["battles"][-1] != manifest["battles"]
        or data["weights"][-1] != manifest["weight_bytes"]
        or not np.array_equal(
            np.flatnonzero(np.diff(data["decisions"])) + 1, manifest["decision_frames"]
        )
        or not np.array_equal(
            np.flatnonzero(np.diff(data["section"])) + 1,
            [u["end_frame"] for u in manifest["uploads"][1:]],
        )
    ):
        raise ValueError("inconsistent telemetry")
    return data


def grayscale(lcd: Path, path: Path, count: int) -> str:
    """Convert the four native PPU shade IDs to lossless, headerless gray8."""
    result = sha256()
    with path.open("wb") as out:
        for i in range(0, count, 512):
            block = np.fromfile(lcd / f"{i // 512}.lcd", dtype="u1")
            if block.size != min(count - i, 512) * PIXELS or block.max() > 3:
                raise ValueError(f"bad scanout at sample {i}")
            block *= 85
            np.subtract(255, block, out=block)
            raw = block.tobytes()
            out.write(raw)
            result.update(raw)
    return result.hexdigest()


def publish(
    directory: Path,
    lcd: Path,
    trace: runner.Replay,
    manifest: dict,
    state: bytes,
    tape: bytes,
) -> None:
    """Re-run the complete verifier. Keep unverified files out of the export."""
    images = (directory / "kanto-hof.sections").read_bytes()
    sections = [
        km.Section.parse(images[i : i + km.SIZE])
        for i in range(0, len(images), km.SIZE)
    ]
    mart = starter.charmander()
    if starter.prepare(h.with_retail_save(mart)) != state:
        raise ValueError("unexpected prepared fixture")
    report = train.verify_game(mart, state, tape, trace, sections)
    dest = lcd / "verified"
    train.export(dest, state, tape, sections, trace, report)
    if inputs(dest) != manifest or inputs(directory) != manifest:
        raise ValueError("capture diverged from the frozen proof")
    indices = np.flatnonzero(sample_mask(manifest)).astype("<u4")
    np.save(dest / INDEX, indices)
    np.save(dest / TELEMETRY, telemetry(manifest, trace, lcd, state, tape))
    hashes = {name: digest(dest / name) for name in (INDEX, TELEMETRY)}
    hashes[GRAY] = grayscale(lcd, dest / GRAY, len(indices))
    metadata = dict(
        manifest_sha256=MANIFEST_SHA,
        sha256=hashes,
        shape=[len(indices), HEIGHT, WIDTH],
        format="uint8 gray, row-major, 255/170/85/0. Offset = sample index * 23040.",
        indexing=(
            "hof-lcd.frames.npy maps sample index to completed tape frames. "
            "0 is the loaded fixture. hof-telemetry.npy uses tape frame directly."
        ),
        final=manifest["final"],
        frames=report.frames,
        decisions=report.commits,
        swaps=report.swaps,
        battles=report.battles,
        helper_battles=0,
        milestones=len(report.milestones),
        failed_transfers=report.rejections,
        post_release_overrides=report.released_overrides,
        sram_sha256=sha256(trace.sram).hexdigest(),
        wram_sha256=sha256(trace.wram).hexdigest(),
        rom_sha256=sha256(h.retail()).hexdigest(),
    )
    (dest / REPORT).write_text(json.dumps(metadata, indent=2) + "\n")
    for name in (*hashes, REPORT):
        (dest / name).replace(directory / name)
    print(f"Verified {report.frames:,} frames, exported {len(indices):,} LCD samples.")


def capture(directory: Path) -> None:
    manifest = inputs(directory)
    h.retail()
    state = (directory / "charmander-8f.state").read_bytes()
    tape = (directory / "charmander-hof.pad").read_bytes()
    with TemporaryDirectory(dir=directory) as tmp:
        lcd = Path(tmp)
        binary = h.build_blood(lcd / "proof", "kanto_replay.blood")
        sample_mask(manifest).tofile(lcd / "sample")
        trace = runner.blood(
            state, tape, binary, release=manifest["release_frame"], lcd=lcd
        )
        publish(directory, lcd, trace, manifest, state, tape)
