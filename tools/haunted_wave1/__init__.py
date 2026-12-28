"""Screen-only Wave 1 policy training and evaluation."""

import json
from pathlib import Path

ROOT = Path("target/haunted_experiments")
BASE = Path("tests/fixtures/haunted_coldboot")
S4 = Path("target/haunted_checkpoints/s4/hard-0060")


def log(**record):
    ROOT.mkdir(exist_ok=True, parents=True)
    row = json.dumps(
        dict(sps=None, rates=None, expert_share=None, mcycles=None) | record
    )
    print(row, flush=True)
    with (ROOT / "wave1_log.jsonl").open("a") as f:
        print(row, file=f)
