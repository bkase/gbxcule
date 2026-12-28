#!/usr/bin/env python3
"""Evaluate independent, first-episode trials from the unmodified parcel state."""

from __future__ import annotations

import argparse
import json
import statistics
from pathlib import Path

import torch

from gbxcule.rl.blood_parcel_eval import CHECKPOINT, START, ParcelPlayer, verify_route


def summary(steps: list[int]) -> dict:
    if not steps:
        return {"min": None, "median": None, "mean": None}
    return {
        "min": min(steps),
        "median": statistics.median(steps),
        "mean": statistics.mean(steps),
    }


def results(rows: list[list[list[int]]], seed: int, greedy: bool) -> dict:
    """Read pre-reset RAM up to the first terminal transition per lane."""
    pickups = []
    deliveries = []
    seeds = []
    flags = set()
    ended = set()
    maps = set()
    for lane, episode in enumerate(rows):
        picked = 0
        path = [40]
        for location, parcel, bits, step, done in episode:
            path.append(location >> 16)
            if not picked and parcel and bits & 2:
                pickups.append(step)
                picked = step
            if done:
                maps.update(path)
                ended.add(lane)
                if bits & 1:
                    if not picked:
                        raise RuntimeError("Delivery without a confirmed bag pickup")
                    verify_route(path[: picked + 1], path[picked:])
                    deliveries.append(step)
                    seeds.append(seed + lane)
                    flags.add(bits)
                break
    n = len(rows)
    if len(ended) != n:
        raise RuntimeError("Incomplete evaluation")
    return dict(
        policy="argmax" if greedy else "stochastic",
        episodes=n,
        seed=seed,
        picked=len(pickups),
        delivered=len(deliveries),
        pickup_rate=len(pickups) / n,
        delivery_rate=len(deliveries) / n,
        pickup_steps=summary(pickups),
        delivery_steps=summary(deliveries),
        fastest_seed=seeds[deliveries.index(min(deliveries))]
        if deliveries and not greedy
        else None,
        delivery_flags=sorted(flags),
        maps=sorted(maps),
    )


@torch.no_grad()
def evaluate(args, greedy: bool):
    n = args.episodes
    player = ParcelPlayer(
        args.checkpoint,
        n,
        rom=args.rom,
        state=args.state,
        seed=args.seed,
        greedy=greedy,
        max_steps=args.max_steps,
    )
    # One lane per episode. The CUDA post kernel saves terminal signals
    # before auto-reset. Keep the entire trace on the GPU until batch end.
    trace = torch.empty((player.limit, n, 5), device="cuda", dtype=torch.int32)
    finished = torch.zeros(n, device="cuda", dtype=torch.bool)

    def advance(slot: torch.Tensor):
        player.step()
        slot[:, :4].copy_(player.env.last[:, :4])
        slot[:, 4].copy_(player.done)
        finished.logical_or_(player.done)

    advance(trace[0])
    graph = torch.cuda.CUDAGraph()
    temp = torch.empty_like(trace[0])
    with torch.cuda.graph(graph):
        advance(temp)
    length = 1
    for i in range(1, player.limit):
        graph.replay()
        trace[i].copy_(temp)
        length = i + 1
        if length % 32 == 0 and finished.all().item():
            break
    if player.env.live.trapped.item():
        raise RuntimeError("Emulator trap")
    rows = trace[:length].transpose(0, 1).cpu().tolist()
    return dict(
        env_steps=player.steps,
        max_steps=player.limit,
        **results(rows, args.seed, greedy),
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--checkpoint", type=Path, default=Path(CHECKPOINT))
    p.add_argument("--rom", default="red.gb")
    p.add_argument("--state", default=START)
    p.add_argument("--episodes", type=int, default=64)
    p.add_argument("--max-steps", type=int)
    p.add_argument("--seed", type=int, default=18971)
    p.add_argument("--policy", choices=["stochastic", "argmax", "both"], default="both")
    args = p.parse_args()
    with torch.cuda.stream(torch.cuda.Stream()):
        for mode in ("stochastic", "argmax"):
            if args.policy in (mode, "both"):
                print(json.dumps(evaluate(args, mode == "argmax")), flush=True)


if __name__ == "__main__":
    main()
