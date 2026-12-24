#!/usr/bin/env python3
"""Run live C.1 PPO or online DAgger under the shared GB10 lock."""

from __future__ import annotations

import argparse
import random
from pathlib import Path

import torch

from gbxcule.rl.blood_haunted_env import GpuLease, HauntedEnv, Noise
from gbxcule.rl.haunted_training import train_student, train_teacher


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--teacher", type=Path)
    p.add_argument("--critic-counts", type=Path)
    p.add_argument("--output", type=Path, default=Path("target/haunted_checkpoints"))
    p.add_argument("--goal", choices=["parcel", "badge", "open"], default="parcel")
    p.add_argument("--capture", type=int, default=24)
    p.add_argument("--seed", type=int, default=336)
    p.add_argument("--envs", type=int, default=1024)
    p.add_argument("--limit", type=int, default=1536)
    p.add_argument("--iterations", type=int, default=120)
    p.add_argument("--rollout", type=int, default=16)
    p.add_argument("--epochs", type=int, default=4)
    p.add_argument("--batch", type=int, default=2048)
    p.add_argument("--replay", type=int, default=32)
    p.add_argument("--save-every", type=int, default=20)
    p.add_argument(
        "--retain-snapshots",
        action="store_true",
        help="Keep a teacher and screen replay per save point (can consume several GB)",
    )
    p.add_argument("--lr", type=float, default=0.0015)
    p.add_argument("--aux", type=float, default=2.0)
    p.add_argument("--sticky", type=float, default=0.15)
    p.add_argument("--gap", type=int, nargs=2, default=(100, 300))
    p.add_argument("--length", type=int, nargs=2, default=(10, 40))
    p.add_argument("--student", action="store_true")
    p.add_argument(
        "--experience", type=Path, nargs="+", help="One or more teacher screen replays"
    )
    p.add_argument("--mentor-lanes", type=int, default=0)
    p.add_argument("--updates", type=int, default=64)
    p.add_argument("--width", type=int, choices=(64, 96), default=64)
    p.add_argument("--experts", type=int, choices=range(8, 17), default=8)
    p.add_argument("--threshold", type=float, default=0.7)
    p.add_argument("--density", type=float, default=1.0)
    args = p.parse_args()
    if (
        min(
            args.iterations,
            args.envs,
            args.limit,
            args.rollout,
            args.epochs,
            args.batch,
            args.replay,
            args.save_every,
            args.updates,
            args.lr,
        )
        <= 0
    ):
        p.error("Training counts and learning rate must be positive")
    if not 0 < args.density <= 1 or args.threshold < 0:
        p.error("Use density in (0,1] and a nonnegative threshold")
    if not 0 <= args.mentor_lanes < args.envs or (
        args.mentor_lanes and not args.student
    ):
        p.error("Reserve mentor lanes only alongside at least one live student")
    if args.student and not args.teacher:
        p.error("--student requires --teacher")
    lease = GpuLease()
    args.output.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(args.seed)
    env = HauntedEnv(
        args.envs,
        seed=args.seed,
        capture=args.capture,
        limit=args.limit,
        goal=args.goal,
        noise=Noise(args.sticky, tuple(args.gap), tuple(args.length)),
    )
    random.seed(args.seed)
    (train_student if args.student else train_teacher)(args, env, lease)


if __name__ == "__main__":
    main()
