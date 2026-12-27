#!/usr/bin/env python3
"""Sample live scalar and compiled dispatch intervals on GB10.

Build with GBXCULE_STATIC_RECOMPILER=1 blood/build_rl.sh -DGBXCULE_SM83_PROFILE=1
and run under flock /tmp/t3-gb10-gpu.lock. Clocks include divergence and waiting.
Symbols only group scalar samples for reporting. They never affect execution.
"""

import argparse
import ctypes as ct
import json
from bisect import bisect_right
from collections import Counter
from pathlib import Path

import numpy as np


def symbols(path):
    names = {}
    if path:
        for line in path.read_text().splitlines():
            fields = line.split()
            if len(fields) < 2 or line.startswith(";") or "." in fields[1]:
                continue
            bank, pc = (int(x, 16) for x in fields[0].split(":"))
            if pc < 0x8000:
                names[bank, pc] = fields[1]
    return names


def report(samples, names):
    keys = sorted(names)
    total = int(samples[1::2].sum())
    if not total:
        raise RuntimeError("No samples. Check ROM verification and profile build.")
    for row, mode in [(0, "scalar"), (2, "compiled")]:
        clocks = Counter()
        counts = Counter()
        for offset in np.flatnonzero(samples[row]).tolist():
            # A separate 16 KiB range for ROM0 avoids collisions with ROMX
            # when a mapper write selects effective bank zero.
            if offset < 0x4000:
                bank, pc = 0, offset
            elif offset < 0x104000:
                bank, pc = (offset >> 14) - 1, 0x4000 + (offset & 0x3FFF)
            else:
                bank, pc = -1, offset - 0x100000
            label = f"{bank:02x}:{pc:04x}" if bank >= 0 else f"--:{pc:04x}"
            if mode == "scalar" and names and bank >= 0:
                i = bisect_right(keys, (bank, pc)) - 1
                if i >= 0:
                    b, start = keys[i]
                    if b == bank and start >> 14 == pc >> 14:
                        label = f"{b:02x}:{start:04x} {names[b, start]}"
            clocks[label] += int(samples[row + 1, offset])
            counts[label] += int(samples[row, offset])
        print(
            json.dumps(
                dict(
                    mode=mode,
                    samples=counts.total(),
                    clock_percent=round(100 * clocks.total() / total, 2),
                    top=[
                        dict(
                            entry=name,
                            samples=counts[name],
                            clock_percent=round(100 * n / total, 2),
                        )
                        for name, n in clocks.most_common(16)
                    ],
                )
            ),
            flush=True,
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--library", type=Path)
    parser.add_argument("--symbols", type=Path, help="optional RGBDS .sym file")
    parser.add_argument(
        "--report",
        type=Path,
        nargs="+",
        metavar="SAMPLES.npz",
        help="rank saved samples offline, with or without symbols",
    )
    parser.add_argument(
        "--snapshot", type=Path, default=Path("target/blood_diverged.pt")
    )
    parser.add_argument("--num-envs", type=int, default=32768)
    parser.add_argument("--steps", type=int, default=16)
    parser.add_argument("--output", type=Path, default=Path("target/sm83_profile"))
    args = parser.parse_args()
    names = symbols(args.symbols)
    if args.report:
        for path in args.report:
            with np.load(path) as data:
                print(json.dumps(dict(case=path.stem, path=str(path))))
                report(data["samples"], names)
        return

    import bench_blood_live as bench
    import torch

    from gbxcule.rl import blood_cuda

    args.segment_steps = 2
    gpu = bench.SharedGPU()
    if args.library:
        blood_cuda.LIBRARY = args.library.resolve()
    lib = blood_cuda._lib()
    if not hasattr(lib, "rl_sm83_profile"):
        parser.error("Rebuild with -DGBXCULE_SM83_PROFILE=1")
    read = lib.rl_sm83_profile
    read.argtypes = [ct.c_void_p, ct.c_size_t]
    last = np.zeros((4, 0x110000), dtype=np.uint64)
    args.output.mkdir(parents=True, exist_ok=True)
    parcel = bench.START
    for case in ("parcel", "stage", "diverged"):
        bench.START = (
            "states/rl_stage1_exit_oak/start.state" if case == "stage" else parcel
        )
        args.case = case
        bench.measure(args, gpu)
        torch.cuda.synchronize()
        raw = np.empty_like(last)
        if read(raw.ctypes.data, raw.nbytes):
            raise RuntimeError("Failed to read dispatch samples")
        gpu.pause()
        samples = raw - last
        np.savez_compressed(args.output / case, samples=samples)
        report(samples, names)
        last = raw


if __name__ == "__main__":
    main()
