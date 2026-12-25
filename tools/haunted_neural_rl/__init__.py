"""Sparse recurrent neural cartridge, training and native experiments."""

import json
from pathlib import Path

HERE = Path(__file__).parent
CHECKPOINT = HERE / "checkpoint"
ROOT = Path("target/neural")
ROM = Path("target/haunted_neural_red.gb")


def log(name, hypothesis, **results):
    ROOT.mkdir(exist_ok=True, parents=True)
    row = dict(name=name, hypothesis=hypothesis, sps=None, peak_hold=None) | results
    data = json.dumps(row, default=str)
    with (ROOT / "ledger.jsonl").open("a") as f:
        print(data, file=f)
    print(data, flush=True)
