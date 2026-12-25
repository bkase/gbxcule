"""Extract a full evaluation group from saved GPU rollouts, entirely on CPU."""

import argparse

import numpy as np

from . import ROOT


def extract(name, index):
    with np.load(ROOT / f"{name}.npz") as run:
        lanes = np.flatnonzero(run["ids"] == index)
        if not len(lanes):
            raise ValueError(f"No branches for anchor {index}")
        # Wave 1's Swarm records post-step senses beside the command and
        # expert that produced that step. The dense cache omits damage.
        s = run["s"][1::4, lanes]
        active = run["active"][::4, lanes]
        group = dict(
            lane=lanes,
            step=np.broadcast_to(np.arange(len(s))[:, None] * 4 + 1, s.shape[:2]),
            map=s[:, :, 0] * 255,
            x=s[:, :, 1] * 255,
            y=s[:, :, 2] * 255,
            badges=s[:, :, 5],
            events=s[:, :, 12],
            expert_id=np.where(active, run["route"][::4, lanes].astype(int), -1),
            sabotage_active=~active,
            action=run["act"][::4, lanes],
            select=run["select"][::4, lanes],
            sticky=run["sticky"][::4, lanes],
            levels=s[:, :, 6],
            wins=s[:, :, 9],
            kos=s[:, :, 11],
        )
    result = {k: np.rint(v).astype("i4") for k, v in group.items()}
    with np.load(ROOT / f"swarm_trace_{name}.npz") as sparse:
        common, take, match = np.intersect1d(lanes, sparse["lane"], return_indices=True)
        if len(common):
            for field in result.keys() - {"lane"}:
                np.testing.assert_array_equal(
                    result[field][:, take], sparse[field][:, match]
                )
    np.savez_compressed(ROOT / f"anchor_{name}_{index}.npz", **result)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("name")
    p.add_argument("index", type=int)
    args = p.parse_args()
    extract(args.name, args.index)
