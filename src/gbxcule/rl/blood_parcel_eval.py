"""Frozen-policy execution shared by the evaluator and scanline recorder."""

from __future__ import annotations

import random
from collections.abc import Iterable
from pathlib import Path

import torch
from torch import Tensor

from gbxcule.rl.blood_cuda import sample_logprob
from gbxcule.rl.blood_parcel_env import PIXELS, SENSES, BloodPokeredParcelEnv, Rewards
from gbxcule.rl.blood_ppo import FastDualLobeActorCritic

START = "states/rl_oak_parcel/start.state"
CHECKPOINT = "target/oaks_parcel_solved.pt"


def verify_route(outbound: Iterable[int], inbound: Iterable[int]) -> None:
    """Post-episode assertion only. Neither policy sees the required sequence."""
    for path, required in [
        (outbound, (40, 0, 12, 1, 42)),
        (inbound, (42, 1, 12, 0, 40)),
    ]:
        visited = iter(path)
        if not all(m in visited for m in required):
            raise ValueError(f"Incomplete route, expected {required}")


class ParcelPlayer:
    """Load only learned parameters and begin from the same post-boot machine."""

    def __init__(
        self,
        checkpoint: str | Path,
        n: int,
        *,
        rom: str | Path,
        state: str | Path,
        seed: int,
        greedy: bool,
        max_steps: int | None = None,
    ):
        torch.set_float32_matmul_precision("high")
        ckpt = torch.load(checkpoint, map_location="cpu", weights_only=True)
        settings = ckpt["settings"]
        cfg = settings["ppo"]
        self.steps = ckpt["env_steps"]
        self.limit = max_steps or settings["max_steps"]
        self.greedy = greedy
        self.model = FastDualLobeActorCritic(
            cnn=cfg["cnn"], recurrent=cfg["sequence"] > 1, dyna=cfg["dyna"]
        )
        self.model.load_state_dict(ckpt["model"])
        self.model.cuda().eval()
        self.env = BloodPokeredParcelEnv(
            rom,
            state,
            n,
            max_steps=self.limit,
            snow_size=settings["snow_size"],
            rewards=Rewards(**settings["rewards"]),
            group=False,
            end_on_faint=True,
        )
        self.pixels = torch.empty((n, *PIXELS), device="cuda", dtype=torch.uint8)
        self.senses = torch.empty((n, SENSES), device="cuda")
        self.reward = torch.empty(n, device="cuda")
        self.done = torch.empty(n, device="cuda", dtype=torch.bool)
        self.action = torch.empty(n, device="cuda", dtype=torch.uint8)
        self.logp = torch.empty_like(self.reward)
        self.value = torch.empty_like(self.reward)
        self.hidden = (
            torch.zeros(n, 128, device="cuda", dtype=torch.bfloat16)
            if self.model.gru
            else None
        )
        if not 0 < seed <= 2**31 - n:
            raise ValueError("Seed must give nonzero int32 RNGs")
        # A lane is reproducible independently by using seed + lane.
        self.rng = torch.tensor(
            [random.Random(seed + i).randrange(1, 2**31) for i in range(n)],
            dtype=torch.int32,
            device="cuda",
        )
        self.env.reset(self.pixels, self.senses)
        ram = self.env.start.ram[0, 8192:16384].cpu()
        initial = [
            int(ram[i]) for i in (0x135E, 0x1362, 0x1361, 0x174E, 0x131D, 0x118C)
        ]
        if initial != [40, 5, 4, 0, 0, 5]:
            raise ValueError(f"Wrong start (map, x, y, D74E, bag, level): {initial}")

    @torch.no_grad()
    def step(self, record: Tensor | None = None):
        head, h = self.model(self.pixels, self.senses, self.hidden)
        if self.greedy:
            self.action.copy_(head[:, :8].argmax(1))
        else:
            sample_logprob(head, self.rng, self.action, self.logp, self.value)
        self.env.step(
            self.action, self.pixels, self.senses, self.reward, self.done, record=record
        )
        if self.hidden is not None:
            assert h is not None
            self.hidden.copy_(h.masked_fill(self.done[:, None], 0))
