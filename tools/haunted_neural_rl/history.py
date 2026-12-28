"""Convert the full local C.1 demonstration archive to offline training inputs."""

import os
from pathlib import Path

import numpy as np

from tools.haunted_scaling.screen import observe, ppu

from . import ROOT


def convert(source: Path, output: Path):
    w = np.load(source / "ram.npy", mmap_mode="r")
    actions = np.load(source / "actions.npy", mmap_mode="r")
    n = len(w)
    assert len(actions) == n - 1
    previous = np.r_[np.uint8(0), actions]
    # Archive positions, HP, badges and battles are teacher labels only.
    r = w[:, 8192:16384]
    s = np.zeros((n, 21), np.float32)
    s[:, :3] = r[:, [0x135E, 0x1362, 0x1361]] / 255
    s[:, 3] = (r[:, 0x109] >> 2) & 3
    s[:, 4] = r[:, 0x1057]
    s[:, 5] = r[:, 0x1356]
    s[:, 6] = r[:, 0x118C]
    s[:, 7] = r[:, 0x116C].astype(int) * 256 + r[:, 0x116D]
    s[:, 8] = r[:, 0x118D].astype(int) * 256 + r[:, 0x118E]
    # Only OBS_V2c and recurrent context reach the deployed policy.
    x = np.vstack(
        [
            observe(ppu(w[t : t + 4096]), previous[t : t + 4096], 0, version="compact")
            for t in range(0, n, 4096)
        ]
    )
    output.parent.mkdir(parents=True, exist_ok=True)
    np.savez(output, x=x, s=s, a=actions, events=np.flatnonzero(np.diff(s[:, 5])) + 1)


if __name__ == "__main__":
    convert(Path(os.environ["WAVE1_DATA"]) / "haunted_h3", ROOT / "hist.npz")
