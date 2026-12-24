#!/usr/bin/env python3
"""Paired, uninterrupted trials from Oak's Lab with the binary integer network."""

from __future__ import annotations

import argparse
import hashlib
import json
from dataclasses import asdict
from pathlib import Path
from typing import Any

import torch
from torch import Tensor

from gbxcule.rl.blood_haunted_env import GpuLease, HauntedEnv, Noise
from gbxcule.rl.blood_kanto_env import ROM_SHA, START_SHA
from gbxcule.rl.haunted_model import IntegerPolicy, integer_sample
from gbxcule.rl.haunted_spec import gumbel_table
from gbxcule.rl.haunted_training import advance, report

MILESTONES = ("pickup", "parcel", "route_2", "forest", "pewter", "badge")
COMBAT = {
    "party_level_sum": 53,
    "damage": 80,
    "wins": 81,
    "trainer_wins": 82,
    "blackouts": 87,
}


def milestone_hits(at: Tensor, senses: Tensor, map_id: Tensor) -> Tensor:
    """Score first passage from post-step telemetry. Never called by a policy."""
    pickup = (senses[:, 8] > 0) & (senses[:, 10] > 0)
    parcel = (
        (at[:, 0] > 0) & (senses[:, 9] > 0) & (senses[:, 10] > 0) & (senses[:, 8] == 0)
    )
    delivered = at[:, 1] > 0
    return torch.stack(
        (
            pickup,
            parcel,
            delivered & (map_id == 13),
            delivered & (map_id == 51),
            delivered & (map_id == 2),
            delivered & ((senses[:, 49].int() & 1) > 0),
        ),
        dim=1,
    )


def arguments():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("checkpoint", type=Path)
    p.add_argument(
        "--compare",
        action="append",
        nargs=3,
        metavar=("CHECKPOINT", "SCALE", "CAPTURE"),
        default=[],
        help="Pair another checkpoint of equal MT4 width on the same seeds",
    )
    p.add_argument(
        "--profiles",
        nargs="+",
        choices=("clean", "sticky", "sabotage"),
        default=("clean", "sticky", "sabotage"),
    )
    p.add_argument("--capture", type=int, nargs="+", default=[24])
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
    if min(args.seeds, args.limit, args.interval) < 1:
        p.error("Expected positive counts")
    try:
        args.compare = [(Path(c), float(t), int(f)) for c, t, f in args.compare]
    except ValueError:
        p.error(
            "--compare expects a checkpoint path, a scale and an integer capture frame"
        )
    scales = args.sampling_scale + [t for _, t, _ in args.compare]
    if any(t != 0 and not 0.001 <= t <= 10 for t in scales):
        p.error("Choose scales from [0.001,10], or 0 for greedy sampling")
    if not 1 <= args.seed <= 65536 - args.seeds:
        p.error("Each seed must fit a nonzero 16-bit register")
    frames = args.capture + [f for _, _, f in args.compare]
    if not 1 <= min(frames) <= 24 or not set(frames) <= {min(frames), 24}:
        p.error("Compare one early sample frame with optional frame 24")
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
    cases = [(args.checkpoint, t, f) for f in args.capture for t in args.sampling_scale]
    cases += args.compare
    cohorts = [(t, p, f) for _, t, f in cases for p in args.profiles]
    models = [policy] + [IntegerPolicy.load(path) for path, _, _ in args.compare]
    if any(m.cfg.d_model != policy.cfg.d_model for m in models):
        raise ValueError("Paired models must use the same MT4 state width")
    digests = {
        path: hashlib.sha256((path / "manifest.json").read_bytes()).hexdigest()
        for path, _, _ in cases
    }
    n = len(cohorts) * args.seeds
    lanes = args.seeds * len(args.profiles)
    widths = [n - lanes * len(args.compare)] + [lanes] * len(args.compare)
    env = HauntedEnv(
        n,
        seed=args.seed,
        capture=min(f for _, _, f in cases),
        limit=args.limit,
        goal=args.goal,
        auto_reset=False,
    )
    env.capture_at_end.copy_(
        torch.tensor([f == 24 for _, _, f in cohorts], device="cuda").repeat_interleave(
            args.seeds
        )
    )
    env.noise.cohorts([profiles[p] for _, p, _ in cohorts], args.seed)
    rng = torch.arange(
        args.seed, args.seed + args.seeds, device="cuda", dtype=torch.int32
    ).repeat(len(cohorts))
    h = policy.initial(n)
    table = torch.tensor(
        [gumbel_table(t) if t else (0,) * 256 for t, _, _ in cohorts],
        dtype=torch.int32,
        device="cuda",
    ).repeat_interleave(args.seeds, 0)
    stochastic = torch.tensor(
        [bool(t) for t, _, _ in cohorts], device="cuda"
    ).repeat_interleave(args.seeds)
    names = MILESTONES
    at = torch.zeros((n, len(names)), dtype=torch.int, device="cuda")
    totals = torch.zeros((n, 4), dtype=torch.int, device="cuda")
    combat = torch.zeros((n, len(COMBAT)), dtype=torch.int, device="cuda")
    combat_fields = torch.tensor(list(COMBAT.values()), device="cuda")
    active = torch.ones(n, dtype=torch.bool, device="cuda")
    lease.tick(True)
    print(json.dumps(dict(groups=cohorts, first_seed=args.seed, seeds=args.seeds)))
    steps = 0
    for tick in range(1, args.limit + 1):
        if args.compare:
            logits, states, _ = zip(
                *(
                    model(obs, hidden)
                    for model, obs, hidden in zip(
                        models, env.obs.split(widths), h.split(widths), strict=True
                    )
                ),
                strict=True,
            )
            raw, hn = torch.cat(logits), torch.cat(states)
        else:
            raw, hn, _ = policy(env.obs, h)
        action, next_rng = integer_sample(raw, rng, table)
        released = env.obs[:, 135]
        env.step(action)
        rng = torch.where(stochastic & ~env.noise.human.bool(), next_rng, rng)
        h = advance(h, hn, env)
        m = (env.last[:, 0] * 255).round().int()
        s = env.last
        events = milestone_hits(at, s, m)
        at.masked_fill_(events & (at == 0) & active[:, None], tick)
        if args.goal == "badge":
            # Keep per-seed best totals from the uninterrupted physical play.
            # Only telemetry is sampled. No counters feed back to the actor.
            current = s.index_select(1, combat_fields).int()
            combat = torch.where(
                active[:, None], torch.maximum(combat, current), combat
            )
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
                route_2=progress[:, 2].tolist(),
                forest=progress[:, 3].tolist(),
                pewter=progress[:, 4].tolist(),
                badge=progress[:, -1].tolist(),
                pending_maps=m[active].bincount().nonzero().flatten().tolist(),
                holding=int(((at[:, 0] > 0) & active).sum()),
                latent_positive=int(((h[:, -1] > 0) & active).sum()),
                battles=int(((s[:, 3] > 0) & active).sum()),
                **(
                    {"combat_max": combat.amax(0).tolist()}
                    if args.goal == "badge"
                    else {}
                ),
            )
            if not active.any():
                break
    groups = []
    for j, (scale, profile, frame) in enumerate(cohorts):
        idx = slice(j * args.seeds, (j + 1) * args.seeds)
        counts = (at[idx] > 0).sum(0).tolist()
        metrics = dict(zip(names, counts, strict=True))
        path = cases[j // len(args.profiles)][0]
        group: dict[str, Any] = dict(
            manifest_sha256=digests[path],
            checkpoint=str(path),
            sampling_scale=scale,
            capture=frame,
            profile=profile,
            noise=asdict(profiles[profile]),
            counts=metrics,
            rate=metrics[args.goal] / args.seeds,
            human_ticks=int(totals[idx, 0].sum()),
            releases=int(totals[idx, 1].sum()),
            sticky_ticks=int(totals[idx, 2].sum()),
            decisions=int(totals[idx, 3].sum()),
        )
        if args.goal == "badge":
            group["combat_max"] = dict(
                zip(COMBAT, combat[idx].amax(0).tolist(), strict=True)
            )
        print(json.dumps(group))
        group.update(first_seen=at[idx].tolist(), inputs=totals[idx].tolist())
        if args.goal == "badge":
            group["combat"] = combat[idx].tolist()
        groups.append(group)
    result: dict[str, Any] = dict(
        manifest_sha256=digests[args.checkpoint],
        rom_sha256=ROM_SHA,
        start_sha256=START_SHA,
        first_seed=args.seed,
        capture=list(dict.fromkeys(f for _, _, f in cases)),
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
