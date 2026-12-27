#!/usr/bin/env python3
"""Compare and time the verified live kernel against a frozen ABI v7 build.

Run under flock /tmp/t3-gb10-gpu.lock. The differential uses a logical-order
reference. Both timing arms include their own work keys and stable sort.
"""

import argparse
import ctypes as ct
import json
from pathlib import Path
from statistics import median

import bench_blood_live as bench
import torch

from gbxcule.rl.blood_cuda import LIBRARY, _lib, launch


def reference(path):
    if path.samefile(LIBRARY) or path.read_bytes() == LIBRARY.read_bytes():
        raise ValueError("Supply an independent reference build")
    lib = ct.CDLL(str(path.resolve()))
    if hasattr(lib, "rl_red_sha256"):
        raise ValueError("Reference must be built without the recompiler")
    p, u = ct.c_void_p, ct.c_uint
    lib.rl_emulate_grouped.argtypes = [p, p, p, p, u, u, p]
    lib.rl_work_keys.argtypes = [p, u, p, p, p, p]
    lib.rl_render.argtypes = [p, p, p]
    return lib


def baseline(lib, env, action, grouped):
    stream = torch.cuda.current_stream().cuda_stream
    v = env.live
    order = None
    if grouped:
        if lib.rl_work_keys(
            stream,
            env.num_envs,
            v.planes.data_ptr(),
            v.ram.data_ptr(),
            action.data_ptr(),
            env.keys.data_ptr(),
        ):
            raise RuntimeError("Failed to compute work keys")
        order = torch.argsort(env.keys, stable=True).int()
    if lib.rl_emulate_grouped(
        stream,
        v.handle,
        action.data_ptr(),
        order.data_ptr() if order is not None else None,
        env.frames,
        env.release,
        env.keys.data_ptr(),
    ):
        raise RuntimeError("Reference emulation failed")


def restore(env, initial):
    for name, dest in bench.tensors(env).items():
        dest.copy_(initial[name])
    env.live.trapped.zero_()
    torch.argsort(env.keys.zero_(), stable=True).int()


def compare(lib, env, ref, actions, gpu):
    stream = torch.cuda.current_stream().cuda_stream
    pixels = torch.empty(
        (env.num_envs, *bench.PIXELS), device="cuda", dtype=torch.uint8
    )
    expected = torch.empty_like(pixels)

    def outputs(v, image):
        return dict(
            **bench.tensors(v), history=v.keys, pixels=image, traps=v.live.trapped
        )

    for step, action in enumerate(actions, 1):
        if step % 2:
            gpu.pause()
        baseline(lib, ref, action, False)
        if lib.rl_render(stream, ref.live.handle, expected.data_ptr()):
            raise RuntimeError("Reference rendering failed")
        env._emulate(action)
        launch("render", env.live.handle, pixels)
        actual = outputs(env, pixels)
        for name, value in outputs(ref, expected).items():
            if not torch.equal(value, actual[name]):
                # Avoid a full-size nonzero() result on widespread mismatches.
                mismatch = (value != actual[name]).view(
                    env.num_envs if name != "traps" else 1, -1
                )
                lane = int(mismatch.any(1).byte().argmax())
                pos = int(mismatch[lane].byte().argmax())
                states = [
                    (
                        hex(
                            int(v.live.planes[bench._State.rom1.offset // 4, lane])
                            >> 14
                        ),
                        hex(int(v.live.planes[bench._State.pc.offset // 4, lane])),
                    )
                    for v in (ref, env)
                ]
                raise AssertionError(
                    f"{name} decision {step} lane {lane} index {pos}, "
                    f"ref/candidate bank,pc {states}"
                )
        bench.checked(env)


def paired(lib, env, ref, actions, gpu, repeats, initial):
    runs = []
    tails = []

    def rates(times):
        return [
            round(1000 * env.num_envs * env.frames * len(run) / sum(run))
            for run in times
        ]

    for k in range(repeats):
        restore(env, initial)
        restore(ref, initial)
        times = [[], []]
        for step, action in enumerate(actions):
            # Keep the whole 16-decision timing sample together. Let
            # others use the device between samples and on longer runs.
            if not step % 16:
                gpu.pause()
            first = (step + k) % 2
            events = [torch.cuda.Event(enable_timing=True) for _ in range(3)]
            events[0].record()
            for j, arm in enumerate((first, 1 - first)):
                if arm:
                    env._emulate(action)
                else:
                    baseline(lib, ref, action, True)
                events[j + 1].record()
            events[-1].synchronize()
            for j, arm in enumerate((first, 1 - first)):
                times[arm].append(events[j].elapsed_time(events[j + 1]))
        bench.checked(env)
        bench.checked(ref)
        runs.append(rates(times))
        tails.append(rates([run[-8:] for run in times]))
        print(json.dumps(dict(run=k + 1, fps=runs[-1], step_ms=times)), flush=True)
    base, compiled = map(median, zip(*runs, strict=True))
    return dict(
        reference=base,
        compiled=compiled,
        speedup=round(compiled / base, 4),
        ranges=[[min(arm), max(arm)] for arm in zip(*runs, strict=True)],
        last_eight_fps=list(map(median, zip(*tails, strict=True))),
        traps=0,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("compare", "bench"))
    parser.add_argument(
        "--cases",
        nargs="+",
        default=["parcel", "stage", "diverged"],
        choices=("parcel", "stage", "diverged"),
    )
    parser.add_argument("--sizes", nargs="+", type=int, default=[32768])
    parser.add_argument("--steps", type=int, default=16)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument(
        "--snapshot", type=Path, default=Path("target/blood_diverged.pt")
    )
    parser.add_argument(
        "--reference", type=Path, default=Path("target/blood_reference.so")
    )
    args = parser.parse_args()
    if min(args.sizes) < 1 or args.steps < 1 or args.repeats < 1:
        parser.error("expected positive sizes, steps and repeats")
    gpu = bench.SharedGPU()
    lib = reference(args.reference)
    if args.mode == "bench" and any(
        hasattr(_lib(), name) for name in ("rl_sm83_profile", "rl_sm83_warps")
    ):
        parser.error("Rebuild without SM83 profiling or warp tracing for paired timing")
    parcel = bench.START
    for n in args.sizes:
        for case in args.cases:
            bench.START = (
                "states/rl_stage1_exit_oak/start.state" if case == "stage" else parcel
            )
            args.num_envs = n
            args.case = "diverged" if case == "diverged" else "fresh"
            env, actions = bench.machines(args, gpu)
            if not env._compiled:
                raise RuntimeError(
                    "Build with GBXCULE_STATIC_RECOMPILER=1 and use verified red.gb"
                )
            ref = bench.vector(n)
            initial = {k: v.clone() for k, v in bench.tensors(env).items()}
            result = dict(case=case, n=n, steps=len(actions))
            print(json.dumps(result), flush=True)
            if args.mode == "compare":
                restore(env, initial)
                restore(ref, initial)
                compare(lib, env, ref, actions, gpu)
                result.update(matched=n * len(actions), traps=0)
            else:
                result.update(
                    paired(lib, env, ref, actions, gpu, args.repeats, initial)
                )
            print(json.dumps(result), flush=True)
            del initial, env, ref


if __name__ == "__main__":
    main()
