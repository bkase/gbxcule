#!/usr/bin/env python3
"""Paired, uninterrupted trials from Oak's Lab with the binary integer network."""

from __future__ import annotations

import argparse
import hashlib
import json
from dataclasses import asdict
from pathlib import Path

import torch

from gbxcule.rl.blood_haunted_env import GpuLease, HauntedEnv, Noise
from gbxcule.rl.blood_kanto_env import ROM_SHA, START_SHA
from gbxcule.rl.haunted_model import IntegerPolicy, integer_sample
from gbxcule.rl.haunted_spec import gumbel_table
from gbxcule.rl.haunted_training import advance, report


def arguments():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("checkpoint", type=Path)
    p.add_argument("--seed", type=int, default=38271)
    p.add_argument("--seeds", type=int, default=64)
    p.add_argument("--sampling-scale", nargs="+", type=float, default=[0.02])
    p.add_argument("--goal", choices=["parcel", "badge"], default="parcel")
    p.add_argument("--limit", type=int, default=3072)
    p.add_argument("--sticky", type=float, default=0.15)
    p.add_argument("--gap", nargs=2, type=int, default=(100, 300))
    p.add_argument("--length", nargs=2, type=int, default=(10, 40))
    p.add_argument("--interval", type=int, default=128)
    p.add_argument("--output", type=Path)
    args = p.parse_args()
    if min(args.seeds, args.limit, args.interval) < 1 or min(args.sampling_scale) < 0:
        p.error("Expected positive counts and nonnegative scales (0 for greedy)")
    if not 1 <= args.seed <= 65536 - args.seeds:
        p.error("Each seed must fit a nonzero 16-bit register")
    return args


@torch.no_grad()
def evaluate(args):
    lease = GpuLease()
    policy = IntegerPolicy.load(args.checkpoint)
    profiles = {
        "clean": Noise(0.0, (0, 0)),
        "sticky": Noise(args.sticky, (0, 0)),
        "sabotage": Noise(args.sticky, tuple(args.gap), tuple(args.length)),
    }
    cohorts = [(t, p) for t in args.sampling_scale for p in profiles]
    n = len(cohorts) * args.seeds
    env = HauntedEnv(
        n,
        seed=args.seed,
        limit=args.limit,
        goal=args.goal,
        auto_reset=False,
    )
    env.noise.cohorts([profiles[p] for _, p in cohorts], args.seed)
    rng = torch.arange(
        args.seed, args.seed + args.seeds, device="cuda", dtype=torch.int32
    ).repeat(len(cohorts))
    h = policy.initial(n)
    table = torch.tensor(
        [gumbel_table(t) if t else (0,) * 256 for t, _ in cohorts],
        dtype=torch.int32,
        device="cuda",
    ).repeat_interleave(args.seeds, 0)
    names = ("pickup", "parcel", "route_2", "forest", "pewter", "badge")
    at = torch.zeros((n, len(names)), dtype=torch.int, device="cuda")
    totals = torch.zeros((n, 4), dtype=torch.int, device="cuda")
    active = torch.ones(n, dtype=torch.bool, device="cuda")
    lease.tick(True)
    print(json.dumps(dict(groups=cohorts, first_seed=args.seed, seeds=args.seeds)))
    steps = 0
    for tick in range(1, args.limit + 1):
        raw, hn, _ = policy(env.obs, h)
        action, next_rng = integer_sample(raw, rng, table)
        released = env.obs[:, 135]
        env.step(action)
        rng = torch.where(env.noise.human.bool(), rng, next_rng)
        h = advance(h, hn, env)
        m = (env.last[:, 0] * 255).round().int()
        s = env.last
        pickup = (s[:, 8] > 0) & (s[:, 10] > 0)
        parcel = (at[:, 0] > 0) & (s[:, 9] > 0) & (s[:, 10] > 0) & (s[:, 8] == 0)
        delivered = at[:, 1] > 0
        events = torch.stack(
            (
                pickup,
                parcel,
                delivered & (m == 13),
                delivered & (m == 51),
                delivered & (m == 2),
                delivered & ((s[:, 49].int() & 1) > 0),
            ),
            dim=1,
        )
        at.masked_fill_(events & (at == 0) & active[:, None], tick)
        totals += (
            torch.stack(
                (
                    env.noise.human,
                    released,
                    env.noise.sticky,
                    torch.ones_like(released),
                ),
                dim=1,
            ).int()
            * active[:, None]
        )
        active = at[:, names.index(args.goal)] == 0
        steps = tick * n
        lease.tick()
        if tick % args.interval == 0 or tick == args.limit:
            progress = (at != 0).view(len(cohorts), args.seeds, -1).sum(1)
            report(
                env,
                lease,
                steps,
                tick=tick,
                pickup=progress[:, 0].tolist(),
                parcel=progress[:, 1].tolist(),
                badge=progress[:, -1].tolist(),
                pending_maps=m[active].bincount().nonzero().flatten().tolist(),
                holding=int(((at[:, 0] > 0) & active).sum()),
                latent_positive=int(((h[:, -1] > 0) & active).sum()),
                battles=int(((s[:, 3] > 0) & active).sum()),
            )
            if not active.any():
                break
    groups = []
    for j, (temp, profile) in enumerate(cohorts):
        idx = slice(j * args.seeds, (j + 1) * args.seeds)
        counts = (at[idx] > 0).sum(0).tolist()
        metrics = dict(zip(names, counts, strict=True))
        group = dict(
            sampling_scale=temp,
            profile=profile,
            noise=asdict(profiles[profile]),
            counts=metrics,
            rate=metrics[args.goal] / args.seeds,
            human_ticks=int(totals[idx, 0].sum()),
            releases=int(totals[idx, 1].sum()),
            sticky_ticks=int(totals[idx, 2].sum()),
            decisions=int(totals[idx, 3].sum()),
        )
        print(json.dumps(group))
        groups.append(
            dict(**group, first_seen=at[idx].tolist(), inputs=totals[idx].tolist())
        )
    result = dict(
        manifest_sha256=hashlib.sha256(
            (args.checkpoint / "manifest.json").read_bytes()
        ).hexdigest(),
        rom_sha256=ROM_SHA,
        start_sha256=START_SHA,
        first_seed=args.seed,
        seeds=args.seeds,
        limit=args.limit,
        goal=args.goal,
        groups=groups,
        milestones=names,
        steps=steps,
        sps=round(steps / lease.seconds),
        active_seconds=lease.seconds,
        wait_seconds=lease.wait,
        max_hold=lease.longest,
    )
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(result, indent=2) + "\n")
    return result


if __name__ == "__main__":
    evaluate(arguments())
