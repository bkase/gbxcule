"""Check a completed live recording against the root, lineage and frozen student.

This CPU-only checker runs after evaluation. It never steps an emulator. The
test of live play remains the independent Blood recording and WRAM trace.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from distill_blood_kanto import lineage
from eval_blood_kanto import ACTIONS
from render_blood_kanto import verify

from gbxcule.core.state_io import load_pyboy_state
from gbxcule.rl.blood_kanto_env import ROM_SHA, START_SHA
from gbxcule.rl.blood_kanto_policy import Student
from gbxcule.rl.blood_parcel_eval import START


def digest(file: Path):
    with file.open("rb") as src:
        return hashlib.file_digest(src, "sha256").hexdigest()


@torch.no_grad()
def check(path: Path, base: Path):
    policy = base / "kanto_policy.pt"
    trace = base / "kanto_eval.trace.json"
    result = json.loads(trace.read_text())
    verify(result)
    rows = result.pop("trace")
    assert result == json.loads((base / "kanto_eval.json").read_text())
    assert result["checkpoint_sha256"] == digest(policy)
    assert result["start_sha256"] == START_SHA == digest(Path(START))
    assert result["rom_sha256"] == ROM_SHA == digest(Path("red.gb"))
    root = load_pyboy_state(START, expected_cart_ram_size=32768)
    assert hashlib.sha256(root.wram).hexdigest() == rows[0]["wram_sha256"]
    state = torch.load(policy, weights_only=True, map_location="cpu")
    assert state["root"] == START_SHA and state["rom"] == ROM_SHA
    assert result["training_node"] == state["node"]
    assert result["steps"] == state["count"]
    assert result["policy"] == "greedy"
    audit = result["comparison"]
    assert audit["exact_observations"] and audit["exact_actions"]
    obs, actions, nodes = lineage(path, state["node"])
    sidecar = policy.with_suffix(".lineage.pt")
    saved = torch.load(sidecar, weights_only=True, map_location="cpu")
    assert torch.equal(saved["observations"], obs)
    assert torch.equal(saved["actions"], actions)
    assert audit["ancestors"] == saved["ancestors"] == nodes
    assert len(rows) == len(actions) + 1
    assert rows[0]["action"] is None
    assert [r["action"] for r in rows[1:]] == [ACTIONS[i] for i in actions.tolist()]
    recorded = torch.tensor(
        [
            [
                r[k]
                for k in (
                    "map_id",
                    "x",
                    "y",
                    "stage",
                    "mask",
                    "event_bits",
                    "battle",
                    "wins",
                    "trainers",
                    "kos",
                    "level",
                    "exp",
                )
            ]
            for r in rows
        ]
    )
    expected = obs[:, [0, 1, 2, 48, 49, 51, 56, 81, 82, 86, 157, 158]]
    expected[:, :3] = (expected[:, :3] * 255).round()
    assert torch.equal(recorded, expected.long())
    assert result["final"] == {
        k: v for k, v in rows[-1].items() if k != "wram_xor_zlib"
    }
    changed = [
        r
        for i, r in enumerate(rows)
        if not i
        or any(
            r[k] != rows[i - 1][k]
            for k in ("map_id", "mask", "stage", "level", "event_bits")
        )
    ]
    assert len(changed) == len(result["transitions"])
    for row, summary in zip(changed, result["transitions"], strict=True):
        assert summary == {
            k: row[k]
            for k in (
                "step",
                "map_id",
                "x",
                "y",
                "level",
                "badges",
                "stage",
                "event_bits",
                "new_event_ids",
            )
        }
    # Independent CPU evaluation on the observations reached by the chosen path.
    # Batching the feed-forward pieces does not change the recurrent order.
    model = Student().eval()
    model.load_state_dict(state["model"])
    x = model.encode(obs[:-1])
    hidden = torch.zeros(1, x.shape[1])
    history = torch.empty_like(x)
    for i, row in enumerate(x.split(1)):
        hidden = model.memory(row, hidden)
        history[i] = hidden[0]
    logits = model.readout(torch.cat((x, history), 1))
    assert torch.equal(logits.argmax(1), actions.long())
    best = logits.topk(2, dim=1).values
    margin = float((best[:, 0] - best[:, 1]).min())
    frames = base / "kanto_eval.frames.npy"
    images = np.load(frames, mmap_mode="r")
    assert images.shape == (1 + len(actions) * result["samples_per_decision"], 144, 160)
    assert images.dtype == np.uint8 and images.max() <= 3
    return dict(
        node=state["node"],
        ancestors=len(nodes),
        steps=len(actions),
        cpu_greedy_actions_matched=len(actions),
        cpu_min_margin=margin,
        wram_images=len(rows),
        map_ids=sorted({r["map_id"] for r in rows}),
        map_changes=sum(
            r["map_id"] != p["map_id"] for r, p in zip(rows[1:], rows[:-1], strict=True)
        ),
        frame_count=len(images),
        sha256={f.name: digest(f) for f in (trace, policy, sidecar, frames)},
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--path", type=Path, default=Path("target/kanto/league"))
    parser.add_argument("--base", type=Path, default=Path("target"))
    args = parser.parse_args()
    proof = check(args.path, args.base)
    (args.base / "kanto_proof.json").write_text(json.dumps(proof, indent=2) + "\n")
    print(json.dumps(proof))
