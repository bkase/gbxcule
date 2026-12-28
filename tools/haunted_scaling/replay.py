"""Reconstruct decision-boundary machines with Blood's CPU-compiled CUDA core."""

import argparse
import ctypes as ct
import hashlib
import json
import subprocess
from functools import cache
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch

from gbxcule.core.action_codec import POKERED_PUFFER_V1_ID, get_action_codec
from gbxcule.rl.blood_kanto_env import ROM_SHA, START_SHA
from gbxcule.rl.blood_parcel_env import _initial
from gbxcule.rl.blood_parcel_eval import START

OUT = Path("target/haunted_h3")
CORE = Path("blood/gbxcule_cuda/csrc")
NAMES = get_action_codec(POKERED_PUFFER_V1_ID).action_names
TRACE_SHA = "2b465155110fe3f3ff91e1e058780afa082f0b978f59eade172b0dad0e97df84"


@cache
def compile_host():
    """Use an isolated build so parallel CPU checks never replace a loaded SO."""
    core, marker, _ = (CORE / "gbxcule_cuda.cu").read_text().partition("D U color(")
    if not marker:
        raise RuntimeError("Blood renderer boundary changed. Check the CPU shim.")
    with TemporaryDirectory(prefix="h3-") as folder:
        path = Path(folder)
        (path / "emulate.inc").write_text(core.replace("#include <cuda_runtime.h>", ""))
        library = path / "host.so"
        subprocess.run(
            [
                "g++",
                "-std=c++17",
                "-O3",
                "-fopenmp",
                "-fno-strict-aliasing",
                "-shared",
                "-fPIC",
                "-I",
                str(CORE),
                "-I",
                folder,
                str(Path(__file__).with_name("host.cpp")),
                "-o",
                str(library),
            ],
            check=True,
        )
        return ct.CDLL(str(library))


def replay(trace):
    OUT.mkdir(parents=True, exist_ok=True)
    step = compile_host().h3_step
    step.argtypes = [ct.c_void_p] * 5 + [ct.c_uint8]
    step.restype = ct.c_int
    for path, expected in [
        (Path("red.gb"), ROM_SHA),
        (Path(START), START_SHA),
        (trace, TRACE_SHA),
    ]:
        if hashlib.sha256(path.read_bytes()).hexdigest() != expected:
            raise ValueError(f"Unexpected input {path}")
    rows = json.loads(trace.read_bytes())["trace"]
    actions = np.array([NAMES.index(r["action"]) for r in rows[1:]], np.uint8)
    np.save(OUT / "actions.npy", actions)
    rom = torch.frombuffer(bytearray(Path("red.gb").read_bytes()), dtype=torch.uint8)
    initial = _initial(START, rom)
    arrays = {}
    buffers = {}
    for key in ("ram", "cart", "serial", "planes"):
        data = getattr(initial, key).numpy().reshape(-1)
        buffers[key] = data
        arrays[key] = np.lib.format.open_memmap(
            OUT / f"{key}.npy", "w+", data.dtype, (len(rows), len(data))
        )
    pointers = [rom.data_ptr(), *(b.ctypes.data for b in buffers.values())]
    for i, row in enumerate(rows):
        if i and step(*pointers, int(actions[i - 1])):
            raise ValueError(f"trap at {i}")
        if hashlib.sha256(buffers["ram"][8192:16384]).hexdigest() != row["wram_sha256"]:
            raise ValueError(f"WRAM mismatch at {i}")
        for key, a in arrays.items():
            a[i] = buffers[key]
        if not i % 2048 or i == len(rows) - 1:
            print(i, row["map_id"], row["badges"], row["hof"], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("trace", type=Path)
    replay(parser.parse_args().trace)
