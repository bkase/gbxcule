"""Check the full archive's edge continuity, root IDs and observed peaks."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from gbxcule.rl.blood_kanto_env import FEATURES, ROM_SHA, START_SHA, STORY

METRICS = (
    "stage",
    "badges",
    "events",
    "lead_level",
    "exp",
    "levels",
    "wins",
    "trainers",
    "kos",
    "heals",
    "hof_teams",
)


def load(path):
    return torch.load(path, map_location="cpu", weights_only=True)


def check_segment(obs, actions):
    if obs.shape != (len(actions) + 1, actions.shape[1], len(FEATURES)):
        raise ValueError("Wrong segment shape")
    assert (np.diff(obs[:, :, 85], axis=0) == 1).all()
    assert (np.diff(obs[:, :, 48], axis=0) >= 0).all()
    assert np.array_equal(obs[1:, :, 16:24].argmax(-1), actions)


def audit(path: Path):
    seed = load(path.parent / "seed.pt")
    ckpt = load(path / "frontier.pt")
    assert seed["root"] == START_SHA and seed["rom"] == ROM_SHA
    n = seed["actions"].shape[1]
    roots = seed["observations"].numpy()
    check_segment(roots, seed["actions"].numpy())
    assert np.array_equal(roots[0], np.broadcast_to(roots[0, 0], roots[0].shape))
    assert roots[0, 0, 85] == 0 and roots[0, 0, 48] == 0
    assert np.array_equal(roots[-1], seed["machines"]["senses"].numpy())
    seen_maps = set(np.rint(roots[..., 0] * 255).astype(int).ravel().tolist())
    total = ckpt["gen"]
    ends = np.zeros((n + 1 + total * 64, len(FEATURES)), np.float32)
    ends[1 : n + 1] = roots[-1]
    parent = np.zeros(len(ends), np.int64)
    expected_steps = len(roots) - 1
    digest = hashlib.sha256(seed["actions"].numpy().tobytes())
    for g in range(total):
        part = load(path / f"lineage-{g:05}.pt")
        obs = part["obs"].numpy()
        actions = part["actions"].numpy()
        expected_steps += len(actions)
        ids = part["ids"].numpy()
        ancestors = part["parents"].numpy()
        check_segment(obs, actions)
        assert np.array_equal(ids, n + 1 + 64 * g + np.arange(64))
        assert (ancestors > 0).all() and (ancestors < ids[0]).all()
        assert np.array_equal(obs[0], ends[ancestors]), g
        seen_maps.update(np.rint(obs[..., 0] * 255).astype(int).ravel().tolist())
        ends[ids] = obs[-1]
        parent[ids] = ancestors
        for buf in (ids, ancestors, actions):
            digest.update(buf.tobytes())
    active = ckpt["ids"].numpy()
    valid = active > 0
    assert np.array_equal(ckpt["bank"]["senses"].numpy()[valid], ends[active[valid]])
    continuous = ckpt["roots"]["senses"].numpy()
    assert (continuous[:, 85] == expected_steps).all()
    locations = np.rint(ends[1:, :3] * 255).astype(int)
    peaks = {}
    for feature in METRICS:
        column = ends[1:, FEATURES.index(feature)]
        i = int(column.argmax() + 1)
        peaks[feature] = dict(
            node=i, value=int(column[i - 1]), map=int(locations[i - 1, 0])
        )
    milestones = [name for j, name in enumerate(STORY) if np.any(ends[:, 113 + j])]
    log = [json.loads(row) for row in (path / "train.jsonl").read_text().splitlines()]
    log = {row["gen"]: row for row in log if row["gen"] < total}
    assert set(log) == set(range(total))
    print("Verified", len(parent) - 1, "nodes and", valid.sum(), "occupied slots")
    return dict(
        root_sha256=START_SHA,
        rom_sha256=ROM_SHA,
        seed_policy_sha256=seed["policy"],
        edge_sha256=digest.hexdigest(),
        generations=total,
        decisions=log[total - 1]["steps"],
        nodes=len(parent) - 1,
        active_slots=int(valid.sum()),
        maps=sorted(seen_maps),
        endpoint_maps=np.unique(locations[:, 0]).tolist(),
        # Histograms cover all 384 branch endpoints before selection. They
        # include candidates whose full trajectories were not kept.
        sampled_endpoint_maps=sorted(
            {int(m) for row in log.values() for m in row["maps"]}
        ),
        continuous_training_lanes=dict(
            lanes=len(continuous),
            decisions_per_lane=int(continuous[0, 85]),
            endpoint_maxima={
                key: int(continuous[:, FEATURES.index(key)].max()) for key in METRICS
            },
        ),
        milestones=milestones,
        peaks=peaks,
        parents=parent.tolist(),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--path", type=Path, default=Path("target/kanto/scout"))
    parser.add_argument(
        "--output", type=Path, default=Path("target/kanto_frontier.json")
    )
    args = parser.parse_args()
    result = audit(args.path)
    args.output.write_text(json.dumps(result) + "\n")
    print({k: v for k, v in result.items() if k != "parents"})
