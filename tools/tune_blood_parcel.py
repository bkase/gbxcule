#!/usr/bin/env python3
"""One generation of parameter-space policy search for greedy play.

Only output biases vary between members. Each member plays from the same start
using its own fixed neural weights and argmax for the entire episode. Export a
small inference-only checkpoint. Always re-evaluate that file independently.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import torch
from torch import Tensor, nn

from gbxcule.rl.blood_parcel_eval import CHECKPOINT, START, ParcelPlayer


class PopulationLinear(nn.Module):
    """Batched linear layer sharing weights, with one candidate bias per lane."""

    def __init__(self, layer: nn.Linear, std: Tensor):
        super().__init__()
        self.weight = layer.weight
        assert layer.bias is not None
        noise = torch.randn(len(std), len(layer.bias), device=std.device)
        self.bias = layer.bias + noise * std[:, None]

    def forward(self, x: Tensor) -> Tensor:
        return nn.functional.linear(x, self.weight) + self.bias.to(x.dtype)


@torch.no_grad()
def run(args) -> None:
    n = args.population
    torch.manual_seed(args.seed)
    player = ParcelPlayer(
        args.checkpoint,
        n,
        rom=args.rom,
        state=args.state,
        seed=args.seed,
        greedy=True,
        max_steps=args.steps,
    )
    model = player.model
    if model.aux is None:
        raise ValueError("Parameter search expects a --dyna checkpoint")
    std = torch.linspace(0, args.sigma, n, device="cuda")
    actor = PopulationLinear(model.head, std)
    final = model.aux.project[-1]
    assert isinstance(final, nn.Linear)
    auxiliary = PopulationLinear(final, std)
    model.set_submodule("head", actor)
    model.aux.project[-1] = auxiliary

    done = torch.zeros(n, dtype=torch.bool, device="cuda")
    pickup = torch.zeros(n, dtype=torch.int, device="cuda")
    finish = torch.zeros_like(pickup)

    def step():
        player.step()
        result = player.env.last
        steps = result[:, 3]
        got = ~done & (result[:, 1] != 0) & ((result[:, 2] & 2) != 0) & (pickup == 0)
        pickup.copy_(torch.where(got, steps, pickup))
        success = ~done & ((result[:, 2] & 1) != 0) & (pickup > 0)
        finish.copy_(torch.where(success, steps, finish))
        done.logical_or_(player.done)

    graph = torch.cuda.CUDAGraph()
    start = time.perf_counter()
    step()
    with torch.cuda.graph(graph):
        step()
    for _ in range(1, args.steps):
        graph.replay()
    if player.env.live.trapped.item():
        raise RuntimeError("Emulator trap")
    elapsed = time.perf_counter() - start
    print(
        json.dumps(
            dict(
                picked=int((pickup > 0).sum()),
                delivered=int((finish > 0).sum()),
                decisions=n * args.steps,
                seconds=elapsed,
                sps=round(n * args.steps / elapsed),
            )
        ),
        flush=True,
    )
    if not finish.any():
        raise RuntimeError("No greedy delivery in this population")

    # Favor fast deliveries while keeping close to the stochastic policy.
    cost = finish + std * 180
    best = int(cost.masked_fill(finish == 0, torch.inf).argmin())
    ckpt = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    weights = ckpt["model"]
    weights["head.bias"] = actor.bias[best].cpu()
    weights["aux.project.4.bias"] = auxiliary.bias[best].cpu()
    result = dict(
        search_seed=args.seed,
        candidate=best,
        sigma=args.sigma,
        search_steps=args.steps,
        population=n,
        env_steps=ckpt["env_steps"] + n * args.steps,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    torch.save(dict(model=weights, settings=ckpt["settings"], **result), args.output)
    print(
        json.dumps(dict(**result, pickup=int(pickup[best]), delivery=int(finish[best])))
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=Path(CHECKPOINT))
    parser.add_argument("--rom", default="red.gb")
    parser.add_argument("--state", default=START)
    parser.add_argument("--population", type=int, default=1024)
    parser.add_argument("--seed", type=int, default=906)
    parser.add_argument("--steps", type=int, default=448)
    parser.add_argument("--sigma", type=float, default=1.3)
    args = parser.parse_args()
    if args.output.resolve() == args.checkpoint.resolve():
        parser.error("Choose a separate inference checkpoint")
    if min(args.steps, args.population) < 1 or args.sigma < 0:
        parser.error("Invalid search dimensions or noise scale")
    with torch.cuda.stream(torch.cuda.Stream()):
        run(args)


if __name__ == "__main__":
    main()
