#!/usr/bin/env python3
"""Measure live Blood scheduling + emulation on a shared GB10.

Run under flock /tmp/t3-gb10-gpu.lock. See blood/PPO.md for the snapshot
recipe and the corresponding segmented, end-to-end PPO profile.
"""

from __future__ import annotations

import argparse
import ctypes as ct
import json
from pathlib import Path

import numpy as np
import torch
from rl_train_blood_parcel import SharedGPU, parse_args, run

from gbxcule.rl.blood_cuda import launch
from gbxcule.rl.blood_parcel_env import PIXELS, BloodPokeredParcelEnv, _State

# First 145 actions from the greedy delivery recorded in blood/PPO.md.
# This fixture only selects benchmark starting states. No training episode
# or measured decision uses a recorded action.
ROUTE = (
    "DDDDDDDDULLLLUUUUURUUUUUUUUUUUUUUULLUURRRRUUUBBBBB"
    "-B-BLLBBBBBBBBLBLBDDRABBB-UUULULLUURRRRUUUURUUUUUU"
    "UUUUUUUUUULLULUUULUUUUULUUUUUUUUURRRRRRRRRRUU"
)
PREFIXES = {0: 40, 10: 0, 29: 12, 70: 12, 119: 1, 145: 42}
START = "states/rl_oak_parcel/start.state"


def vector(n: int) -> BloodPokeredParcelEnv:
    env = BloodPokeredParcelEnv("red.gb", START, n, snow_size=1)
    pixels = torch.empty((n, *PIXELS), dtype=torch.uint8, device="cuda")
    launch(
        "restore", env.live.handle, env.start.handle, pixels, env.initial_pixels, None
    )
    return env


def tensors(env: BloodPokeredParcelEnv):
    v = env.live
    return dict(planes=v.planes.T, ram=v.ram, cart=v.cart, serial=v.serial)


def checked(env: BloodPokeredParcelEnv):
    if env.live.trapped.item():
        raise RuntimeError("Emulator trap")


def prepare(args, gpu: SharedGPU):
    # Replay once. Interleave the six starting points so that both
    # vector sizes can use a prefix of the same set of histories.
    env = vector(args.num_envs)
    lane = vector(1)
    for step in range(len(ROUTE) + 1):
        if step:
            action = "-ABSUDLR".index(ROUTE[step - 1])
            lane._emulate(torch.full((1,), action, dtype=torch.uint8, device="cuda"))
        if step in PREFIXES:
            checked(lane)
            if int(lane.wram[0, 0x135E]) != PREFIXES[step]:
                raise ValueError(f"Policy replay diverged at step {step}")
            index = list(PREFIXES).index(step)
            for name, dest in tensors(env).items():
                dest[index :: len(PREFIXES)].copy_(tensors(lane)[name])
        if step and step % 12 == 0:
            gpu.pause()
    # Independent xorshift32 states. An identical prefix of the lanes can
    # also be used to compare vector widths without changing histories.
    x = np.arange(args.num_envs, dtype=np.uint32) + 1234
    for step in range(112):
        if step % args.segment_steps == 0:
            gpu.pause()
        x ^= x << 13
        x ^= x >> 17
        x ^= x << 5
        env._emulate(torch.from_numpy((x >> 29).astype(np.uint8)).cuda())
    checked(env)
    gpu.pause()
    args.snapshot.parent.mkdir(parents=True, exist_ok=True)
    torch.save({k: t.cpu() for k, t in tensors(env).items()}, args.snapshot)
    describe(env)


def describe(env: BloodPokeredParcelEnv):
    w = env.wram
    maps, counts = np.unique(w[:, 0x135E].cpu().numpy(), return_counts=True)
    print(
        json.dumps(
            dict(
                maps=dict(zip(maps.tolist(), counts.tolist(), strict=True)),
                battle=int((w[:, 0x1057] != 0).sum()),
                text_or_input_lock=int(((w[:, 0xFBE] != 0) | (w[:, 0xF94] != 0)).sum()),
                halted=int(env.live.planes[_State.halted.offset // 4].sum()),
            )
        ),
        flush=True,
    )


def machines(args, gpu: SharedGPU):
    n = args.num_envs
    env = vector(n)
    if args.case in ("diverged", "compare"):
        snapshot = torch.load(args.snapshot, weights_only=True, mmap=True)
        for name, dest in tensors(env).items():
            data = snapshot[name][:n]
            if data.shape != dest.shape or data.dtype != dest.dtype:
                raise ValueError(f"Invalid {name} in {args.snapshot} for {n} lanes")
            # Direct CUDA copies from a large file mapping can spend over
            # ten seconds faulting in pages on GB10. Stage small CPU buffers.
            for src, dst in zip(data.split(1024), dest.split(1024), strict=True):
                dst.copy_(src.clone())
        describe(env)
        gpu.pause()
    actions = torch.from_numpy(
        np.random.default_rng(1234).integers(0, 8, (args.steps, n), dtype=np.uint8)
    ).cuda()
    return env, actions


def compare(args, gpu: SharedGPU):
    """Check each live decision against a separately built ABI v7 library."""
    env, actions = machines(args, gpu)
    ref = vector(args.num_envs)
    for name, dst in tensors(ref).items():
        dst.copy_(tensors(env)[name])
    lib = ct.CDLL(str(args.reference.resolve()))
    ptr = ct.c_void_p
    lib.rl_emulate.argtypes = [ptr, ptr, ptr, ptr, ct.c_uint, ct.c_uint]
    lib.rl_render.argtypes = [ptr, ptr, ptr]
    stream = torch.cuda.current_stream().cuda_stream
    pixels = torch.empty((args.num_envs, *PIXELS), dtype=torch.uint8, device="cuda")
    expected = torch.empty_like(pixels)
    actual = dict(tensors(env), pixels=pixels, trapped=env.live.trapped)
    baseline = dict(tensors(ref), pixels=expected, trapped=ref.live.trapped)
    for step, action in enumerate(actions, 1):
        if (step - 1) % min(2, args.segment_steps) == 0:
            gpu.pause()
        # The reference runs in logical order without scheduling feedback.
        status = lib.rl_emulate(
            stream, ref.live.handle, action.data_ptr(), None, env.frames, env.release
        )
        if status or lib.rl_render(stream, ref.live.handle, expected.data_ptr()):
            raise RuntimeError(f"Reference launch failed at decision {step}")
        env._emulate(action)
        launch("render", env.live.handle, pixels)
        for name, value in actual.items():
            if not torch.equal(value, baseline[name]):
                raise AssertionError(f"{name} mismatch at decision {step}")
        checked(env)
    print(f"{len(actions)} decisions matched across {args.num_envs} machines")


def measure(args, gpu: SharedGPU):
    n = args.num_envs
    env, actions = machines(args, gpu)
    # Initialize the sort without stepping the machines.
    torch.argsort(env.keys.zero_(), stable=True).int()
    samples = []
    for start in range(0, args.steps, args.segment_steps):
        if start:
            gpu.pause()
        batch = actions[start : start + args.segment_steps]
        events = [torch.cuda.Event(enable_timing=True) for _ in range(len(batch) + 1)]
        events[0].record()
        for i, action in enumerate(batch):
            env._emulate(action)
            events[i + 1].record()
        events[-1].synchronize()
        samples.extend(
            a.elapsed_time(b) for a, b in zip(events[:-1], events[1:], strict=True)
        )
    checked(env)
    sps = n * len(samples) * 1000 / sum(samples)
    print(
        json.dumps(
            dict(
                case=args.case,
                num_envs=n,
                steps=args.steps,
                sps=round(sps),
                fps=round(sps * env.frames),
                mean_ms=round(sum(samples) / len(samples), 3),
                step_ms=[round(ms, 3) for ms in samples],
            )
        ),
        flush=True,
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("case", choices=("prepare", "fresh", "diverged", "ppo", "compare"))
    p.add_argument("--num-envs", type=int, choices=(16384, 32768), default=32768)
    p.add_argument("--steps", type=int, default=16)
    p.add_argument("--segment-steps", type=int, default=4)
    p.add_argument("--snapshot", type=Path, default=Path("target/blood_diverged.pt"))
    p.add_argument("--reference", type=Path, help="ABI v7 libgbxcule_rl.so for compare")
    args = p.parse_args()
    if args.steps < 1 or not 1 <= args.segment_steps <= 4:
        p.error("Expected positive --steps and --segment-steps in 1..4")
    if (args.case == "compare") != (args.reference is not None):
        p.error("Use --reference with compare only")
    if args.case == "ppo":
        config = parse_args(
            [
                "--num-envs",
                str(args.num_envs),
                "--steps-per-rollout",
                str(args.steps),
                "--iterations",
                "1",
                "--profile",
                "--profile-segment-steps",
                str(args.segment_steps),
            ]
        )
        with torch.cuda.stream(torch.cuda.Stream()):
            run(config)
    else:
        gpu = SharedGPU()
        if args.case == "prepare":
            prepare(args, gpu)
        elif args.case == "compare":
            compare(args, gpu)
        else:
            measure(args, gpu)


if __name__ == "__main__":
    main()
