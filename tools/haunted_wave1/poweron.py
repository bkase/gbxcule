"""Publish a compact decision trace after an independent PyBoy verification."""

import argparse
import hashlib
import json

import numpy as np

from . import ROOT
from .native import inputs


def export(name: str, profile: str, frames: int | None = None):
    records = list(map(json.loads, (ROOT / "wave1_log.jsonl").read_text().splitlines()))
    batch = next(row for row in reversed(records) if row["name"] == name)
    trial = next(r for r in batch["native"] if r["profile"] == profile)
    total = batch["config"]["frames"]
    length = total if frames is None else frames
    if not 0 < length <= total:
        raise ValueError("The trace must fit inside the recorded session")
    keys = inputs(profile, "pyboy", length)
    if keys != inputs(profile, "pyboy", total)[:length]:
        raise ValueError("The requested cut changes the physical input schedule")
    digest = hashlib.sha256(keys).hexdigest()
    check = next(
        row
        for row in reversed(records)
        if row.get("native_backend") == "pyboy"
        and row.get("rom") == batch["rom"]
        and row.get("inputs_sha256") == digest
        and row.get("coverage")
    )
    data = np.load(ROOT / f"{name}_{profile}.npy", mmap_mode="r")
    data = data[: np.searchsorted(data[:, 0], length)]
    frame = data[:, 0]
    expert = data[:, 7]
    released = data[:, 8 + 135]
    if len(data) != check["verified"] or released.sum() != check["releases"]:
        raise ValueError("Decision or takeover counts differ from verification")
    for e, n in enumerate(np.bincount(expert)):
        if n != round(check["expert_share"].get(str(e), 0.0) * len(data)):
            raise ValueError("Expert counts differ from verification")
    badges = np.zeros(len(data), np.uint8)
    for bit, key in enumerate(("brock", "misty")):
        if key in check["rates"]:
            if abs(trial["marks"][key] - check["rates"][key]) > 48:
                raise ValueError("Badge timing differs from verification")
            badges[frame >= check["rates"][key]] |= 1 << bit
    suffix = "" if length == total else f"_{length}"
    file = ROOT / f"poweron_{name}_{profile}{suffix}.npz"
    with file.with_suffix(".tmp").open("wb") as out:
        np.savez_compressed(
            out,
            frame=frame,
            map=data[:, 1].astype(np.uint8),
            x=data[:, 2].astype(np.uint8),
            y=data[:, 3].astype(np.uint8),
            battle=data[:, 4].astype(np.uint8),
            first_level=data[:, 5].astype(np.uint8),
            action=data[:, 6].astype(np.uint8),
            expert_id=expert.astype(np.uint8),
            released=released.astype(np.uint8),
            badges=badges,
            physical=np.frombuffer(keys, np.uint8),
            rom_sha256=batch["rom"],
        )
    file.with_suffix(".tmp").replace(file)
    return file


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("name")
    parser.add_argument("profile")
    parser.add_argument("--frames", type=int)
    args = parser.parse_args()
    print(export(args.name, args.profile, args.frames))
