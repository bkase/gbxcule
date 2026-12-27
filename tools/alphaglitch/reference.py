"""PyBoy evidence written offline, before acquiring a CUDA lock."""

import json
import os

import numpy as np

from tools.alphaglitch.verify_pyboy import registers, replay


def capture(path, script, screenshots=None, observe=None):
    """Collect CPU registers every tick and complete buses at named milestones."""
    if os.environ.get("CUDA_VISIBLE_DEVICES") != "":
        raise RuntimeError("Capture outside the GPU lock with CUDA_VISIBLE_DEVICES=''")
    rows, buses, carts = [], {}, []
    fields = []

    def sample(p, boot, frame, mask, label):
        record = registers(p)
        if not fields:
            fields.extend(("boot", "frame", "mask", *record.keys()))
        if label is not None:
            buses[f"bus_{boot}_{frame}"] = np.array(p.memory[0:65536], np.uint8)
        rows.append((boot, frame, mask, *record.values()))
        if observe:
            observe(p, boot, frame, mask, label)

    result = replay(
        script,
        screenshots_dir=screenshots,
        on_frame=sample,
        on_battery=lambda _, data: carts.append(np.frombuffer(data, np.uint8)),
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        path,
        registers=np.array(rows, dtype=[(f, "<u8") for f in fields]),
        carts=np.array(carts),
        report=json.dumps(result),
        **buses,
    )
    return result
