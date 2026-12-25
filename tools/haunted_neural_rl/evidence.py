"""Pack the native evaluator's per-decision audit trail, excluding game images."""

import argparse
import json

import numpy as np

from tools.haunted_wave2.native import digest

from . import HERE, ROM, ROOT
from .native import inputs


def compress(name):
    record = next(
        item
        for item in reversed(
            list(map(json.loads, (ROOT / "ledger.jsonl").read_text().splitlines()))
        )
        if item["name"] == name
    )
    keys = inputs(record["profile"], record["backend"], record["frames"])
    raw = np.load(ROOT / f"{name}.npy")
    assert len(raw) == record["decisions"] == record["verified"]
    assert (
        digest(ROM.read_bytes()) == record["rom"] and digest(keys) == record["inputs"]
    )
    bag = np.load(ROOT / f"{name}.bag.npy")
    assert bag.shape == (len(raw), 20)
    data = dict(
        bag=bag,
        obs=raw[:, 8:146],
        rom=record["rom"],
        profile=record["profile"],
        milestones=json.dumps(record["marks"], sort_keys=True),
        backend=record["backend"],
        fill=record.get("fill", "ff"),
        verified=record["verified"],
        polls=json.dumps(record["polls"], sort_keys=True),
        inputs=np.frombuffer(keys, "u1"),
        input_digest=record["inputs"],
        frame=raw[:, 0],
        area=raw[:, 1],
        x=raw[:, 2],
        y=raw[:, 3],
        battle=raw[:, 4],
        level=raw[:, 5],
        action=raw[:, 6],
        expert=raw[:, 7],
        badges=raw[:, 146],
        hp=raw[:, 147],
        maximum=raw[:, 148],
        pp=raw[:, 149:153],
        moves=raw[:, 153:157],
        facing=raw[:, 157],
        latches=raw[:, 158:160],
        release=raw[:, 143],
        ticks=raw[:, 160],
    )
    costs = ROOT / f"{name}.costs.npy"
    if record["backend"] == "pyboy" and costs.exists():
        data["cycles"] = np.load(costs).astype("i4")
        assert data["cycles"].shape == (len(raw), 2)
    party = ROOT / f"{name}.party.npy"
    if party.exists():
        data["party"] = np.load(party)
        assert data["party"].shape == (len(raw), 8)
    field = ROOT / f"{name}.field.npy"
    if field.exists():
        data["field"] = np.load(field)
        assert data["field"].shape == (len(raw), 2)
    for k, v in data.items():
        if isinstance(v, np.ndarray) and v.max() <= 255:
            data[k] = v.astype("u1")
    out = HERE / "traces"
    out.mkdir(exist_ok=True)
    np.savez_compressed(out / f"{name}.npz", **data)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("names", nargs="+")
    for name in p.parse_args().names:
        compress(name)
