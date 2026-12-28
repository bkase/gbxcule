#!/usr/bin/env python3
"""Train a live, device-resident Blood policy for Oak's Parcel.

Build once with blood/build_rl.sh. For a short run on the shared GB10:
  flock /tmp/t3-gb10-gpu.lock uv run python tools/rl_train_blood_parcel.py \
      --num-envs 4096 --steps-per-rollout 8 --profile --debug-sync
"""

from __future__ import annotations

import argparse
import fcntl
import json
import struct
import time
from dataclasses import asdict
from pathlib import Path

import torch

from gbxcule.rl.blood_parcel_env import BloodPokeredParcelEnv, Rewards
from gbxcule.rl.blood_ppo import PPO, BloodPPO
from gbxcule.rl.ppo_timing import Timings


class SharedGPU:
    """Keep CUDA state resident while returning the inherited flock to the queue."""

    def __init__(self):
        lock = Path("/tmp/t3-gb10-gpu.lock")
        for fd in Path("/proc/self/fd").iterdir():
            if lock.exists() and fd.exists() and fd.samefile(lock):
                self.fd = int(fd.name)
                break
        else:
            raise RuntimeError(f"Run with flock {lock} uv run --no-sync python ...")
        self.wait = 0.0

    def pause(self):
        # Wait for all work before relinquishing the lock. Only this explicit
        # profiling boundary is allowed to synchronize in --debug-sync mode.
        mode = torch.cuda.get_sync_debug_mode()
        try:
            if mode:
                torch.cuda.set_sync_debug_mode(0)
            torch.cuda.synchronize()
        finally:
            if mode:
                torch.cuda.set_sync_debug_mode(mode)
        start = time.perf_counter()
        fcntl.flock(self.fd, fcntl.LOCK_UN)
        try:
            time.sleep(0.02)
        finally:
            fcntl.flock(self.fd, fcntl.LOCK_EX)
        self.wait += time.perf_counter() - start


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--rom", default="red.gb")
    p.add_argument("--state", default="states/rl_oak_parcel/start.state")
    p.add_argument("--seed", type=int, default=1234)
    p.add_argument("--num-envs", type=int, default=16384)
    p.add_argument("--iterations", type=int, default=1)
    p.add_argument("--steps-per-rollout", type=int, default=64)
    p.add_argument("--minibatch-size", type=int, default=16384)
    p.add_argument("--ppo-epochs", type=int, default=4)
    p.add_argument(
        "--sequence",
        type=int,
        default=1,
        help="1 for feed-forward, >1 for GRU with this BPTT length",
    )
    p.add_argument(
        "--dyna",
        action="store_true",
        help="Fit an auxiliary policy from transition counts",
    )
    p.add_argument("--cnn", action="store_true", help="Use full-resolution CNN")
    p.add_argument("--max-steps", type=int, default=2048)
    p.add_argument("--snow-size", type=int, default=8192)
    p.add_argument("--stagger", action="store_true")
    p.add_argument("--end-on-faint", action="store_true")
    p.add_argument("--reward-scale", type=float, default=0.1)
    for key in (
        "fit_discount",
        "fit_sharpness",
        "lr",
        "gamma",
        "gae_lambda",
        "entropy_coef",
        "value_coef",
        "clip",
        "grad_clip",
    ):
        p.add_argument(
            "--" + key.replace("_", "-"), type=float, default=getattr(PPO, key)
        )
    defaults = Rewards(snow=0.03, pickup=15, delivery=75, discovery=0.5, item=0)
    for key in ("snow", "pickup", "delivery", "item", "dialogue", "step", "discovery"):
        p.add_argument(
            "--" + key + "-reward", type=float, default=getattr(defaults, key)
        )
    p.add_argument(
        "--no-curiosity-reset",
        action="store_true",
        help="Keep exploration history when picking up the parcel",
    )
    p.add_argument("--no-group", action="store_true")
    p.add_argument("--no-graphs", action="store_true")
    p.add_argument("--debug-sync", action="store_true")
    p.add_argument("--profile", action="store_true")
    p.add_argument(
        "--profile-segment-steps",
        type=int,
        help="Yield the shared GB10 lock between rollout graph segments",
    )
    p.add_argument(
        "--checkpoint", type=Path, help="Save model and optimizer to this path"
    )
    p.add_argument("--checkpoint-every", type=int, default=10)
    p.add_argument(
        "--resume", type=Path, help="Restore weights and Adam, restart episodes"
    )
    args = p.parse_args(argv)
    if args.iterations <= 0 or args.checkpoint_every < 1:
        p.error("iterations and checkpoint-every must be positive")
    if args.profile_segment_steps is not None and (
        args.profile_segment_steps < 1 or not args.profile or args.no_graphs
    ):
        p.error("--profile-segment-steps needs --profile, graphs and a positive value")
    return args


def run(args) -> None:
    shared = SharedGPU() if args.profile_segment_steps else None
    torch.manual_seed(args.seed)
    torch.set_float32_matmul_precision("high")
    cfg = PPO(
        steps=args.steps_per_rollout,
        minibatch=args.minibatch_size,
        epochs=args.ppo_epochs,
        lr=args.lr,
        gamma=args.gamma,
        gae_lambda=args.gae_lambda,
        entropy_coef=args.entropy_coef,
        value_coef=args.value_coef,
        clip=args.clip,
        grad_clip=args.grad_clip,
        sequence=args.sequence,
        cnn=args.cnn,
        reward_scale=args.reward_scale,
        dyna=args.dyna,
        fit_discount=args.fit_discount,
        fit_sharpness=args.fit_sharpness,
    )
    cfg.validate(args.num_envs)
    weights = Rewards(
        snow=args.snow_reward,
        pickup=args.pickup_reward,
        delivery=args.delivery_reward,
        item=args.item_reward,
        dialogue=args.dialogue_reward,
        step=args.step_reward,
        discovery=args.discovery_reward,
        curiosity=not args.no_curiosity_reset,
    )
    env = BloodPokeredParcelEnv(
        args.rom,
        args.state,
        args.num_envs,
        max_steps=args.max_steps,
        snow_size=args.snow_size,
        rewards=weights,
        group=not args.no_group,
        stagger=args.stagger,
        end_on_faint=args.end_on_faint,
    )
    train = BloodPPO(env, cfg)
    steps = 0
    if args.resume:
        ckpt = torch.load(args.resume, map_location="cuda", weights_only=True)
        train.model.load_state_dict(ckpt["model"])
        train.optimizer.load_state_dict(ckpt["optimizer"])
        for group in train.optimizer.param_groups:
            group["lr"] = cfg.lr
        if train.fit:
            train.fit.load_state_dict(ckpt["fit"])
        steps = ckpt["env_steps"]
    profile = Timings() if args.profile else None
    if not args.no_graphs:
        train.capture(profile, segment_steps=args.profile_segment_steps)
    torch.cuda.synchronize()
    settings = {
        "ppo": asdict(cfg),
        "rewards": asdict(weights),
        "seed": args.seed,
        "num_envs": env.num_envs,
        "rom": args.rom,
        "state": args.state,
        "max_steps": args.max_steps,
        "snow_size": args.snow_size,
        "graphs": not args.no_graphs,
        "group": not args.no_group,
        "stagger": args.stagger,
        "end_on_faint": args.end_on_faint,
    }
    if shared:
        settings["profile_segment_steps"] = args.profile_segment_steps
    print(json.dumps(settings), flush=True)
    batch = env.num_envs * cfg.steps
    for it in range(1, args.iterations + 1):
        if profile and args.no_graphs:
            profile.events.clear()
        if shared:
            shared.pause()
            shared.wait = 0.0
        start = time.perf_counter()
        if profile:
            profile.start.record()
        previous = torch.cuda.get_sync_debug_mode()
        if args.debug_sync:
            torch.cuda.set_sync_debug_mode("error")
        try:
            metrics = train.iteration(
                profile, between_segments=shared.pause if shared else None
            )
        finally:
            if args.debug_sync:
                torch.cuda.set_sync_debug_mode(previous)
        if profile:
            profile.end.record()
        # Single blocking copy per iteration, after all PPO epochs.
        (
            policy,
            value,
            entropy,
            clipfrac,
            reward,
            got,
            delivered,
            done,
            *bits,
            finished_picked,
            peak,
            battles,
            escaped,
            faints,
            levels,
            total,
            kl,
            explained,
            overflow,
            dropped,
            traps,
        ) = metrics.cpu().tolist()
        elapsed = time.perf_counter() - start - (shared.wait if shared else 0)
        if overflow:
            raise RuntimeError("Dyna location table full")
        if traps:
            raise RuntimeError(f"{traps} emulator traps")
        steps += batch
        maps = [
            [i for i in range(256) if int(bits[k + i // 32]) & (1 << (i % 32))]
            for k in (0, 8)
        ]
        raw = int(peak) & 0xFFFFFFFF
        maximum = (
            struct.unpack(
                "f", struct.pack("I", raw ^ (0x80000000 if raw >> 31 else 0xFFFFFFFF))
            )[0]
            if done
            else None
        )
        result = {
            "iteration": it,
            "env_steps": steps,
            "ms": round(elapsed * 1e3, 3),
            "sps": round(batch / elapsed),
            "fps": round(batch * env.frames / elapsed),
            "policy_loss": policy,
            "value_loss": value,
            "entropy": entropy,
            "clipfrac": clipfrac,
            "total_reward": reward,
            "picked": int(got),
            "delivered": int(delivered),
            "episodes": int(done),
            "maps": sorted(set(maps[0] + maps[1])),
            "stage0_maps": maps[0],
            "stage1_maps": maps[1],
            "pickup_rate": finished_picked / done if done else None,
            "delivery_rate": delivered / done if done else None,
            "mean_return": total / done if done else None,
            "max_return": maximum,
            "approx_kl": kl,
            "explained_var": explained,
            "battles": int(battles),
            "battle_ends": int(escaped),
            "faints": int(faints),
            "level_ups": int(levels),
            "dropped_outcomes": int(dropped),
        }
        if profile:
            stages = profile.result()
            stages.pop("between_segments", None)
            result["ms_by_stage"] = stages
        print(json.dumps(result), flush=True)
        if args.checkpoint and (
            it % args.checkpoint_every == 0 or it == args.iterations
        ):
            dest = args.checkpoint
            dest.parent.mkdir(parents=True, exist_ok=True)
            tmp = dest.with_suffix(".tmp")
            torch.save(
                dict(
                    model=train.model.state_dict(),
                    optimizer=train.optimizer.state_dict(),
                    fit=train.fit.state_dict() if train.fit else None,
                    settings=settings,
                    env_steps=steps,
                ),
                tmp,
            )
            tmp.replace(dest)


if __name__ == "__main__":
    args = parse_args()
    with torch.cuda.stream(torch.cuda.Stream()):
        run(args)
