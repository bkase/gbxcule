"""Reproducible seeded CPU and CUDA sweeps. Lock the GB10 for one sample at a time."""

import argparse
import importlib
import json
import subprocess
import sys
import time
from pathlib import Path
from typing import Any
from unittest.mock import patch

LOCK = ["flock", "/tmp/t3-gb10-gpu.lock"]
CASES = {
    "alu": ("bench/roms/out/ALU_LOOP.gb", ""),
    "tetris": ("tetris.gb", "states/tetris_gameplay.state"),
    "red": ("red.gb", "states/rl_stage1_exit_oak/start.state"),
    "boot": ("tetris.gb", ""),
}


def warp_sample(args, case, n, packed):
    import numpy as np
    from verify_blood import init_cpu_only, load_pyboy_state, warp_cpu

    rom, state = CASES[case]
    gpu = args.backend == "warp-cuda"
    schedule = [
        np.random.default_rng(1234 + i).integers(0, 8, n, dtype=np.int32)
        for i in range(max(args.warmup, args.steps))
    ]
    launches = 0
    if gpu:
        wp: Any = importlib.import_module("warp")

        from gbxcule.backends.warp_vec import WarpVecCudaBackend
        from gbxcule.core.reset_cache import ResetCache

        wp.config.quiet = True
        w = WarpVecCudaBackend(
            rom,
            num_envs=n,
            stage="full_step",
            render_pixels_packed=packed,
            frames_per_step=0 if args.snapshots else 24,
            release_after_frames=0 if args.snapshots else 8,
        )
        w.reset()
        if state:
            snapshot = load_pyboy_state(
                Path(state), expected_cart_ram_size=max(w._ram_byte_length, 8192)
            )
            w.load_state(snapshot)
            cache = ResetCache.from_backend(w)
            cache._launch_masked_copies(wp.ones(n, dtype=wp.uint8, device="cuda"))
        if args.reset:
            cache = ResetCache.from_backend(w)
            mask = wp.array(np.arange(n) % 2, dtype=wp.uint8, device="cuda")
            # Count launches once, outside either timed loop.
            with patch.object(wp, "launch", wraps=wp.launch) as launch:
                cache._launch_masked_copies(mask)
                launches = launch.call_count

            def run(steps):
                for _ in range(steps):
                    cache._launch_masked_copies(mask)
                wp.synchronize()

        else:
            device_rows = [wp.array(a, dtype=wp.int32, device="cuda") for a in schedule]

            def run(steps):
                for i in range(steps):
                    w._launch_step(device_rows[i])
                wp.synchronize()

    else:
        init_cpu_only()
        w = warp_cpu(rom, Path(state) if state else None, n, 24, 8, packed=packed)

        def run(steps):
            for i in range(steps):
                w.step(schedule[i])

    run(args.warmup)
    start = time.perf_counter_ns()
    run(args.steps)
    ns = time.perf_counter_ns() - start
    assert w._trap_flag is not None and not w._trap_flag.numpy().any()
    w.close()
    return dict(ns=ns, fps=24 * n * args.steps * 1e9 / ns, launches=launches)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("backend", choices=["cpu", "cuda", "warp-cpu", "warp-cuda"])
    parser.add_argument("--cases", nargs="+", choices=CASES)
    parser.add_argument("--counts", nargs="+", type=int)
    parser.add_argument("--steps", type=int, default=5)
    parser.add_argument("--warmup", type=int, default=2)
    parser.add_argument("--binary", default="target/gbxcule")
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--reset", action="store_true")
    modes.add_argument(
        "--snapshots", action="store_true", help="packed full_step with zero frames"
    )
    parser.add_argument("--sample", choices=["plain", "packed"], help=argparse.SUPPRESS)
    args = parser.parse_args()
    gpu = args.backend.endswith("cuda")
    if (args.reset or args.snapshots) and not gpu:
        parser.error("reset and snapshot comparisons require a CUDA backend")
    counts = args.counts or (
        [64, 512, 2048, 8192, 16384] if gpu else [1, 64, 256, 512, 1024]
    )
    cases = args.cases or (list(CASES) if gpu else list(CASES)[:3])
    for case in cases:
        rom, state = CASES[case]
        for n in counts:
            for packed in [False, True]:
                mode = "packed" if packed else "plain"
                if (args.sample and args.sample != mode) or (args.reset and packed):
                    continue
                if args.snapshots and not packed:
                    continue
                flags = ["--steps", str(args.steps), "--warmup", str(args.warmup)]
                if args.reset:
                    flags.append("--reset")
                if args.backend == "warp-cuda" and not args.sample:
                    subprocess.run(
                        [
                            *LOCK,
                            sys.executable,
                            __file__,
                            args.backend,
                            "--cases",
                            case,
                            "--counts",
                            str(n),
                            "--sample",
                            mode,
                            *(["--snapshots"] if args.snapshots else []),
                            *flags,
                        ],
                        check=True,
                    )
                    continue
                if args.backend.startswith("warp"):
                    row = warp_sample(args, case, n, packed)
                else:
                    cmd = [
                        args.binary,
                        "bench",
                        "--rom",
                        rom,
                        "--env-counts",
                        str(n),
                        "--action-gen",
                        "seeded_random",
                        "--json",
                        *flags,
                    ]
                    if args.snapshots:
                        cmd.extend(["--frames-per-step", "0"])
                    if state:
                        cmd.extend(["--state", state])
                    if packed:
                        cmd.append("--render-packed")
                    if gpu:
                        cmd = [*LOCK, *cmd, "--backend", "cuda"]
                    row = json.loads(subprocess.check_output(cmd))[0]
                result = dict(
                    backend=args.backend,
                    case=case,
                    n=n,
                    packed=packed,
                    steps=args.steps,
                    warmup=args.warmup,
                    ns=row["ns"],
                )
                if args.reset:
                    result["launches"] = row.get("launches", 1)
                    result["restores_per_sec"] = (n // 2) * args.steps * 1e9 / row["ns"]
                elif args.snapshots:
                    result["snapshots_per_sec"] = n * args.steps * 1e9 / row["ns"]
                else:
                    result["fps"] = row["fps"]
                print(json.dumps(result), flush=True)


if __name__ == "__main__":
    main()
