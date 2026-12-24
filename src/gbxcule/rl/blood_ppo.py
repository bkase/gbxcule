"""Synchronous PPO with device-only rollout, GAE and optimizer updates."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import torch
from torch import Tensor, nn

from gbxcule.rl.blood_cuda import (
    fused_gae,
    packed2bpp_to_bf16,
    ppo_gradient,
    sample_logprob,
)
from gbxcule.rl.blood_parcel_env import PIXELS, SENSES, BloodPokeredParcelEnv


@dataclass(frozen=True)
class PPO:
    steps: int = 64
    minibatch: int = 16384
    epochs: int = 4
    lr: float = 0.00025
    gamma: float = 0.999
    gae_lambda: float = 0.98
    clip: float = 0.2
    value_coef: float = 0.5
    entropy_coef: float = 0.01
    grad_clip: float = 0.5
    cnn: bool = False
    # 1 is feed-forward. Larger values use truncated BPTT of this length.
    sequence: int = 1

    def validate(self, n: int) -> None:
        if min(self.steps, self.epochs, self.minibatch, self.sequence) < 1:
            raise ValueError("Training dimensions must be positive")
        if self.steps * n % self.minibatch:
            raise ValueError("minibatch must divide rollout size")
        if self.steps % self.sequence or self.minibatch % self.sequence:
            raise ValueError("sequence must divide steps and minibatch")
        if not 0 < self.gamma <= 1 or not 0 <= self.gae_lambda <= 1:
            raise ValueError("Invalid discount or lambda")
        if not 0 < self.clip < 1 or self.lr <= 0 or self.grad_clip < 0:
            raise ValueError("Invalid PPO hyperparameters")


class FastDualLobeActorCritic(nn.Module):
    """BF16 visual and RAM encoders with FP32 parameters and policy outputs."""

    def __init__(self, *, cnn: bool = False, recurrent: bool = False):
        super().__init__()
        self.cnn = cnn
        if cnn:
            self.patches = nn.Sequential(nn.Linear(64, 16), nn.ReLU())
            self.conv = nn.Sequential(
                nn.Conv2d(16, 32, 3, stride=2),
                nn.ReLU(),
            ).to(memory_format=torch.channels_last)  # pyright: ignore[reportCallIssue]
        self.visual = nn.Sequential(nn.Linear(512 if cnn else 360, 96), nn.ReLU())
        self.maps = nn.Embedding(256, 16)
        self.senses = nn.Sequential(nn.Linear(SENSES + 16, 64), nn.ReLU())
        self.fusion = nn.Sequential(nn.Linear(160, 128), nn.ReLU())
        self.gru = nn.GRUCell(128, 128) if recurrent else None
        self.head = nn.Linear(128, 9)

    def forward(
        self,
        pixels: Tensor,
        senses: Tensor,
        hidden: Tensor | None = None,
        dones: Tensor | None = None,
    ) -> tuple[Tensor, Tensor | None]:
        with torch.autocast("cuda", dtype=torch.bfloat16):
            x = packed2bpp_to_bf16(pixels, pool=not self.cnn, patches=self.cnn)
            if self.cnn:
                x = self.patches(x).permute(0, 3, 1, 2)
                x = self.conv(x).permute(0, 2, 3, 1)
            vision = self.visual(x.flatten(1))
            maps = self.maps((senses[:, 0] * 255).round().int())
            ram = self.senses(torch.cat((senses, maps), dim=1))
            x = self.fusion(torch.cat((vision, ram), dim=1))
            if self.gru is not None:
                assert hidden is not None
                if dones is None:
                    hidden = x = self.gru(x, hidden)
                else:
                    seq = []
                    for state, end in zip(x.view(*dones.shape, -1), dones, strict=True):
                        h = self.gru(state, hidden)
                        seq.append(h)
                        hidden = h.masked_fill(end[:, None], 0)
                    x = torch.cat(seq)
            return self.head(x).float(), hidden


class BloodPPO:
    """All state is persistent across iterations, including GRU and sampler.

    Use the same CUDA stream for construction and training. Capture is optional
    and runs once at setup. Metrics are device tensors until the caller logs.
    """

    def __init__(self, env: BloodPokeredParcelEnv, config: PPO):
        n = self.n = env.num_envs
        config.validate(n)
        self.env, self.cfg = env, config
        self.model = FastDualLobeActorCritic(
            cnn=config.cnn, recurrent=config.sequence > 1
        ).cuda()
        self.optimizer = torch.optim.AdamW(
            self.model.parameters(),
            lr=config.lr,
            weight_decay=0.0,
            fused=True,
            capturable=True,
        )
        t = config.steps
        self.pixels = torch.empty((t + 1, n, *PIXELS), device="cuda", dtype=torch.uint8)
        self.senses = torch.empty((t + 1, n, SENSES), device="cuda")
        self.hidden = (
            torch.zeros((t + 1, n, 128), device="cuda", dtype=torch.bfloat16)
            if config.sequence > 1
            else None
        )
        self.actions = torch.empty((t, n), device="cuda", dtype=torch.uint8)
        self.dones = torch.empty((t, n), device="cuda", dtype=torch.bool)
        self.logp = torch.empty((t, n), device="cuda")
        self.values = torch.empty_like(self.logp)
        self.rewards = torch.empty_like(self.logp)
        self.adv = torch.empty_like(self.logp)
        self.returns = torch.empty_like(self.logp)
        self.losses = torch.zeros(4, device="cuda")
        self.rng = torch.randint(1, 2**31, (n,), device="cuda", dtype=torch.int32)
        self.batch = torch.empty(
            config.minibatch // config.sequence, device="cuda", dtype=torch.long
        )
        self.offsets = torch.arange(config.sequence, device="cuda")[:, None] * n
        self.rollout_graph: torch.cuda.CUDAGraph | None = None
        self.update_graph: torch.cuda.CUDAGraph | None = None
        self.env.reset(self.pixels[0], self.senses[0])

    @torch.no_grad()
    def _step(self, t: int, mark: Callable | None = None) -> None:
        hidden = self.hidden[t] if self.hidden is not None else None
        head, h = self.model(self.pixels[t], self.senses[t], hidden)
        sample_logprob(head, self.rng, self.actions[t], self.logp[t], self.values[t])
        if mark:
            mark("policy")
        self.env.step(
            self.actions[t],
            self.pixels[t + 1],
            self.senses[t + 1],
            self.rewards[t],
            self.dones[t],
            mark,
        )
        if self.hidden is not None:
            assert h is not None
            self.hidden[t + 1].copy_(h.masked_fill_(self.dones[t, :, None], 0))

    @torch.no_grad()
    def _rollout(self, mark: Callable | None = None) -> None:
        for t in range(self.cfg.steps):
            self._step(t, mark)
        hidden = self.hidden[-1] if self.hidden is not None else None
        head, _ = self.model(self.pixels[-1], self.senses[-1], hidden)
        if mark:
            mark("policy")
        fused_gae(
            self.rewards,
            self.values,
            self.dones,
            head[:, 8].contiguous(),
            gamma=self.cfg.gamma,
            gae_lambda=self.cfg.gae_lambda,
            out=(self.adv, self.returns),
        )
        if mark:
            mark("gae")

    def _backward(self) -> None:
        cfg = self.cfg
        idx = self.batch
        h = done = None
        if self.hidden is not None:
            # Shuffle complete time-major chunks. Only the initial recurrent
            # state is detached. Terminal masks cut both credit and memory.
            start = idx // self.n * (self.n * cfg.sequence) + idx % self.n
            h = self.hidden.flatten(0, 1).index_select(0, start)
            idx = (self.offsets + start).flatten()
            done = self.dones.flatten()[idx].view(cfg.sequence, -1)
        head, _ = self.model(
            self.pixels.flatten(0, 1).index_select(0, idx),
            self.senses.flatten(0, 1).index_select(0, idx),
            h,
            done,
        )
        grad = ppo_gradient(
            head,
            self.actions.flatten()[idx],
            self.logp.flatten()[idx],
            self.adv.flatten()[idx],
            self.returns.flatten()[idx],
            self.losses,
            clip=cfg.clip,
            value_coef=cfg.value_coef,
            entropy_coef=cfg.entropy_coef,
        )
        self.optimizer.zero_grad(set_to_none=True)
        head.backward(grad)
        if cfg.grad_clip:
            nn.utils.clip_grad_norm_(
                self.model.parameters(), cfg.grad_clip, foreach=True
            )

    def _update(self) -> None:
        self._backward()
        self.optimizer.step()

    def capture(self, mark: Callable | None = None) -> None:
        """Capture before training, after optional model/optimizer restore."""
        if self.rollout_graph is not None:
            raise RuntimeError("Graphs already captured")
        # Exercise lazy kernels and initialize Adam buffers outside capture.
        # Zero gradients with zero decay leave parameters and moments unchanged.
        self.batch.zero_()
        # A zero chunk index reads the first sequence in environment zero.
        self.senses[1 : self.cfg.sequence].zero_()
        self.pixels[1 : self.cfg.sequence].zero_()
        self.dones.zero_()
        self.actions.zero_()
        self.logp.zero_()
        self.adv.zero_()
        self.returns.zero_()
        self._backward()
        self.optimizer.zero_grad(set_to_none=True)
        if not self.optimizer.state:
            for p in self.model.parameters():
                p.grad = torch.zeros_like(p)
            self.optimizer.step()
            for state in self.optimizer.state.values():
                state["step"].zero_()
            self.optimizer.zero_grad(set_to_none=True)
        self.rollout_graph = torch.cuda.CUDAGraph()
        self.update_graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(self.rollout_graph):
            self._rollout(mark)
        with torch.cuda.graph(self.update_graph):
            self._update()

    def iteration(self, mark: Callable | None = None) -> Tensor:
        """One complete training iteration. No host read or sync in this method."""
        self.env.clear_stats()
        self.losses.zero_()
        if self.rollout_graph is None:
            self._rollout(mark)
        else:
            self.rollout_graph.replay()
        cfg = self.cfg
        for _ in range(cfg.epochs):
            order = torch.randperm(self.n * cfg.steps // cfg.sequence, device="cuda")
            for indices in order.split(self.batch.numel()):
                self.batch.copy_(indices)
                if self.update_graph is None:
                    self._update()
                else:
                    self.update_graph.replay()
        self.pixels[0].copy_(self.pixels[-1])
        self.senses[0].copy_(self.senses[-1])
        if self.hidden is not None:
            self.hidden[0].copy_(self.hidden[-1])
        updates = cfg.epochs * (self.n * cfg.steps // cfg.minibatch)
        metrics = torch.cat(
            (
                self.losses / updates,
                self.env.total_reward,
                self.env.stats,
                self.env.live.trapped,
            )
        )
        return metrics
