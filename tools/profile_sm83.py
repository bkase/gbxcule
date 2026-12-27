#!/usr/bin/env python3
"""Sample live scalar and compiled dispatch intervals on GB10.

Build with GBXCULE_STATIC_RECOMPILER=1 blood/build_rl.sh -DGBXCULE_SM83_PROFILE=1
and run under flock /tmp/t3-gb10-gpu.lock. Clocks include divergence and waiting.
Symbols only group scalar samples for reporting. They never affect execution.
Use -DGBXCULE_SM83_WARPS=1 and --warps separately for per-lane counts,
SM completion times and wall-clock warp lifetimes.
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


WARP_DTYPE = np.dtype(
    [(key, "u8") for key in ("start", "end")]
    + [(key, "u4") for key in ("sm", "warp", "id", "scalar", "prefixes", "sleeps")]
)


def report_warps(trace):
    """Summarize whole warp lifetimes and the spread in SM completion."""
    idle, durations, spans, last, starts = [], [], [], [], []
    sizes = []
    maxima = []
    slowest = {}
    longest = 0
    for decision, step in enumerate(trace, 1):
        start = int(step["start"].min())
        end = int(step["end"].max())
        span = end - start
        if (
            span <= 0
            or np.any(step["end"] < step["start"])
            or not np.array_equal(np.sort(step["id"]), np.arange(step.size))
        ):
            raise ValueError("Incomplete warp trace or invalid environment order")
        spans.append(span / 1e6)
        sm, indices = np.unique(step["sm"], return_inverse=True)
        finish = np.zeros(sm.size, dtype=np.uint64)
        np.maximum.at(finish, indices, step["end"])
        idle.append(100 * (end - finish).mean() / span)
        warps, first = np.unique(step["warp"], return_index=True)
        if np.any(step["warp"][1:] < step["warp"][:-1]):
            raise ValueError("Expected trace in physical warp order")
        sizes.append(len(warps))
        maxima.extend(np.maximum.reduceat(step["scalar"], first))
        begins = np.minimum.reduceat(step["start"], first)
        ends = np.maximum.reduceat(step["end"], first)
        elapsed = ends - begins
        durations.extend(elapsed / 1e6)
        # A warp that starts early can run longer than the final warp.
        # Keep its physical location and a logical lane for CPU replay.
        index = elapsed.argmax()
        if int(elapsed[index]) > longest:
            longest = int(elapsed[index])
            group = step[step["warp"] == warps[index]]
            lane = group[group["scalar"].argmax()]
            slowest = dict(
                decision=decision,
                sm=int(lane["sm"]),
                warp=int(lane["warp"]),
                lanes=group.size,
                max_scalar=int(lane["scalar"]),
                env=int(lane["id"]),
            )
        worst = ends.argmax()
        slow = step[step["warp"] == warps[worst]]
        last.append(slow["scalar"].max())
        starts.append(100 * int(begins[worst] - start) / span)
    scalar = trace["scalar"]
    decision_index, slot = np.unravel_index(scalar.argmax(), scalar.shape)
    heavy = trace[decision_index, slot]
    print(
        json.dumps(
            dict(
                sms=np.unique(trace["sm"]).size,
                warps=float(np.mean(sizes)),
                warp_count_range=[min(sizes), max(sizes)],
                warp_max_scalar_p50_p99=np.quantile(maxima, [0.5, 0.99]).tolist(),
                mean_ms=round(float(np.mean(spans)), 3),
                mean_idle_tail_percent=round(float(np.mean(idle)), 2),
                last_warp_start_percent=round(float(np.mean(starts)), 2),
                last_warp_mean_max_scalar=round(float(np.mean(last))),
                warp_ms_p50_p99_max=np.quantile(durations, [0.5, 0.99, 1])
                .round(3)
                .tolist(),
                mean_scalar=round(float(scalar.mean()), 2),
                mean_prefixes=round(float(trace["prefixes"].mean()), 2),
                mean_sleeps=round(float(trace["sleeps"].mean()), 2),
                scalar_p99_max=np.quantile(scalar, [0.99, 1]).astype(int).tolist(),
                above_20k=int((scalar > 20000).sum()),
                longest_warp=slowest,
                most_scalar=dict(
                    decision=int(decision_index) + 1,
                    warp=int(heavy["warp"]),
                    env=int(heavy["id"]),
                    scalar=int(heavy["scalar"]),
                ),
            )
        ),
        flush=True,
    )


def measure_warps(args, gpu, bench, lib, torch):
    read = lib.rl_sm83_warps
    read.argtypes = [ct.c_void_p, ct.c_size_t]
    env, actions = bench.machines(args, gpu)
    if not env._compiled:
        raise RuntimeError("Warp tracing needs a verified compiled launch")
    trace = np.zeros((args.steps, args.num_envs), dtype=WARP_DTYPE)
    torch.argsort(env.keys.zero_(), stable=True).int()
    for i, action in enumerate(actions):
        if i and not i % args.segment_steps:
            gpu.pause()
        env._emulate(action)
        torch.cuda.synchronize()
        if read(trace[i].ctypes.data, trace[i].nbytes):
            raise RuntimeError("Failed to read warp timings")
    bench.checked(env)
    np.savez_compressed(args.output / args.case, warps=trace)
    print(json.dumps(dict(case=args.case)))
    report_warps(trace)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--library", type=Path)
    parser.add_argument(
        "--warps",
        action="store_true",
        help="read per-lane traces from a GBXCULE_SM83_WARPS build",
    )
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
    if args.steps <= 0 or args.num_envs <= 0:
        parser.error("Expected a positive trace length and environment count")
    names = symbols(args.symbols)
    if args.report:
        for path in args.report:
            with np.load(path) as data:
                print(json.dumps(dict(case=path.stem, path=str(path))))
                if "warps" in data:
                    report_warps(data["warps"])
                else:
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
    if args.warps:
        if not hasattr(lib, "rl_sm83_warps") or not 0 < args.num_envs <= 65536:
            parser.error("Use -DGBXCULE_SM83_WARPS=1 and 1..65536 lanes")
    elif not hasattr(lib, "rl_sm83_profile"):
        parser.error("Rebuild with -DGBXCULE_SM83_PROFILE=1")
    last = np.zeros((4, 0x110000), dtype=np.uint64)
    args.output.mkdir(parents=True, exist_ok=True)
    parcel = bench.START
    for case in ("parcel", "stage", "diverged"):
        bench.START = (
            "states/rl_stage1_exit_oak/start.state" if case == "stage" else parcel
        )
        args.case = case
        if args.warps:
            measure_warps(args, gpu, bench, lib, torch)
            continue
        bench.measure(args, gpu)
        torch.cuda.synchronize()
        raw = np.empty_like(last)
        read = lib.rl_sm83_profile
        read.argtypes = [ct.c_void_p, ct.c_size_t]
        if read(raw.ctypes.data, raw.nbytes):
            raise RuntimeError("Failed to read dispatch samples")
        gpu.pause()
        samples = raw - last
        np.savez_compressed(args.output / case, samples=samples)
        report(samples, names)
        last = raw


if __name__ == "__main__":
    main()
