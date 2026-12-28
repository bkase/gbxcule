"""Wave 2 experiments and a screen-only SM83 build of haunted_ckpt.v1."""

import json
import os
from pathlib import Path

ROOT = Path("target/haunted_wave2_work")
HERE = Path(__file__).parent
SOURCE = Path(os.environ.get("WAVE1_DATA", "target"))
NORTH = HERE.parent / "haunted_wave1" / "north2"
DEFAULT = HERE / "checkpoint"
ROM = Path("target/haunted_wave2_red.gb")
LOCK = Path("/tmp/t3-gb10-gpu.lock")


def log(**record):
    ROOT.mkdir(parents=True, exist_ok=True)
    row = dict(sps=None, rates=None, mcycles=None, banks=None) | record
    with (ROOT / "ledger.jsonl").open("a") as f:
        print(json.dumps(row, default=str), file=f)
    print(json.dumps(row, default=str), flush=True)
