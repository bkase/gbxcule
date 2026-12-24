"""A Dyna-style auxiliary policy fit on the actor's own transition counts.

Only FitPolicy runs at inference. No dynamics, action history buffer, search,
goal coordinates or external demonstrations are needed to play.
"""

from __future__ import annotations

import torch
from torch import Tensor, nn

from gbxcule.rl.blood_cuda import check, launch
from gbxcule.rl.blood_parcel_env import SENSES, Rewards

# Match gbxcule_dyna.cu. Each location has four facing modes, text and menu.
CAPACITY, MODES, OUTCOMES = 8192, 6, 6


class FitPolicy(nn.Module):
    """Neural advantage projection with shared and joint location features."""

    def __init__(self, *, stages: int = 2, stage_index: int = 39):
        super().__init__()
        self.map = nn.Embedding(256, 16)
        self.tile = nn.Embedding(16384, 64)
        self.x = nn.Embedding(256, 8)
        self.y = nn.Embedding(256, 8)
        self.stage_index = stage_index
        self.stage = nn.Embedding(stages, 8)
        self.project = nn.Sequential(
            nn.Linear(104, 128),
            nn.SiLU(),
            nn.Linear(128, 128),
            nn.SiLU(),
            nn.Linear(128, MODES * 8),
        )

    def predict(self, key: Tensor) -> Tensor:
        m, x, y = (key >> 16) & 255, (key >> 8) & 255, key & 255
        # Fixed feature hashing, independent of the training table's slot order.
        code = ((key ^ (key >> 13)) * 2654435769) >> 18 & 16383
        features = torch.cat(
            (self.map(m), self.x(x), self.y(y), self.stage(key >> 24), self.tile(code)),
            1,
        )
        return self.project(features).view(-1, MODES, 8)

    def forward(self, senses: Tensor) -> Tensor:
        m, x, y = (senses[:, :3] * 255).round().int().unbind(1)
        key = (senses[:, self.stage_index].int() << 24) | (m << 16) | (x << 8) | y
        mode = torch.where(
            (senses[:, 38] + senses[:, 41]) > 0,
            4,
            torch.where(senses[:, 40] > 0, 5, senses[:, 32].int()),
        )
        index = mode.long()[:, None, None].expand(-1, 1, 8)
        logits = self.predict(key).gather(1, index).squeeze(1)
        return logits * (1 - senses[:, 3:4])


class PolicyFit:
    """Merge a rollout, back up values and fit a soft greedy neural policy."""

    def __init__(
        self, model: FitPolicy, rewards: Rewards, discount: float, sharpness: float
    ):
        self.model = model
        self.optimizer = torch.optim.AdamW(
            model.parameters(), lr=0.009, fused=True, capturable=True, weight_decay=0
        )
        self.params = discount, sharpness, rewards.pickup, rewards.delivery
        self.keys = torch.zeros(CAPACITY, 2, device="cuda", dtype=torch.int)
        self.rows = torch.zeros(
            CAPACITY, MODES, 8, OUTCOMES, 2, device="cuda", dtype=torch.int
        )
        self.stats = torch.zeros(2, device="cuda", dtype=torch.int)
        self.values = torch.zeros(2, CAPACITY, MODES, device="cuda")
        self.scores = torch.zeros(CAPACITY, MODES, 8, device="cuda")
        self.graph: torch.cuda.CUDAGraph | None = None

    def state_dict(self) -> dict:
        return dict(
            optimizer=self.optimizer.state_dict(),
            keys=self.keys,
            rows=self.rows,
            stats=self.stats,
            values=self.values,
        )

    def load_state_dict(self, state: dict) -> None:
        self.optimizer.load_state_dict(state["optimizer"])
        for name in ("keys", "rows", "stats", "values"):
            getattr(self, name).copy_(state[name])

    def _fit(
        self, senses: Tensor, actions: Tensor, dones: Tensor, delivered: Tensor
    ) -> None:
        t, n = actions.shape
        check(senses, torch.float32, (t + 1, n, SENSES))
        check(actions, torch.uint8, (t, n))
        check(dones, torch.bool, (t, n))
        check(delivered, torch.bool, (t, n))
        launch(
            "fit",
            actions.numel(),
            actions.shape[1],
            senses,
            actions,
            dones,
            delivered,
            self.keys,
            self.rows,
            self.stats,
            self.values,
            self.scores,
            *self.params,
        )
        # Fit on the complete support of the empirical MDP. No sampling from
        # trajectories, including after rare pickup and delivery events.
        target = self.scores.softmax(-1)
        keys = (self.keys[:, 0] - 1).clamp_min(0)
        mask = (self.rows[..., 1].sum((-1, -2)) > 0).float()
        weights = mask / mask.sum().clamp_min(1)
        for _ in range(48):
            logp = self.model.predict(keys).log_softmax(2)
            loss = (-(logp * target).sum(2) * weights).sum()
            self.optimizer.zero_grad(set_to_none=True)
            loss.backward()
            self.optimizer.step()

    def capture(self, *rollout: Tensor) -> None:
        if not self.optimizer.state:
            for p in self.model.parameters():
                p.grad = torch.zeros_like(p)
            self.optimizer.step()
            for state in self.optimizer.state.values():
                state["step"].zero_()
            self.optimizer.zero_grad(set_to_none=True)
        self.graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(self.graph):
            self._fit(*rollout)

    def update(self, *rollout: Tensor) -> None:
        if self.graph is None:
            self._fit(*rollout)
        else:
            self.graph.replay()


class KantoDyna:
    """Sparse active support for 262,144 stage/location pairs.

    Keep counts and warm-started Bellman values across contiguous segments.
    A branch must start a new segment, never feed a restore as a transition.
    """

    capacity = 1 << 18

    def __init__(self):
        self.model = FitPolicy(stages=64, stage_index=48).cuda()
        self.optimizer = torch.optim.AdamW(
            self.model.parameters(), lr=0.005, fused=True, capturable=True
        )
        n = self.capacity
        self.keys = torch.zeros(n, 2, device="cuda", dtype=torch.int)
        self.rows = torch.zeros(
            n, MODES, 8, OUTCOMES, 2, device="cuda", dtype=torch.int
        )
        self.stats = torch.zeros(3 + n, device="cuda", dtype=torch.int)
        self.values = torch.zeros(2, n, MODES, device="cuda")
        self.scores = torch.zeros(n, MODES, 8, device="cuda")

    def update(self, senses: Tensor, actions: Tensor, done: Tensor, steps: int = 8):
        t, n = actions.shape
        check(senses, torch.float32, (t + 1, n, 160))
        check(actions, torch.uint8, (t, n))
        check(done, torch.bool, (t, n))
        hof = (senses[1:, :, 141] > 0).contiguous()
        launch(
            "kanto_fit",
            t * n,
            n,
            senses,
            actions,
            done,
            hof,
            self.keys,
            self.rows,
            self.stats,
            self.values,
            self.scores,
            0.992,
            350.0,
            10.0,
            100.0,
        )
        # Sample the device-side compact index without reading its size.
        for _ in range(steps):
            slot = (torch.rand(2048, device="cuda") * self.stats[2].clamp_min(1)).long()
            idx = self.stats[3:][slot].long()
            keys = (self.keys[idx, 0] - 1).clamp_min(0)
            weight = (self.rows[idx, ..., 1].sum((-1, -2)) > 0).float()
            target = self.scores[idx].softmax(-1)
            logits = self.model.predict(keys)
            loss = -(target * logits.log_softmax(2)).sum(2)
            self.optimizer.zero_grad(set_to_none=True)
            ((loss * weight).sum() / weight.sum().clamp_min(1)).backward()
            self.optimizer.step()
