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
from gbxcule.rl.blood_dyna import FitPolicy, PolicyFit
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
    reward_scale: float = 1.0
    dyna: bool = False
    fit_discount: float = 0.992
    fit_sharpness: float = 400.0
    # 1 is feed-forward. Larger values use truncated BPTT of this length.
    sequence: int = 1

    def validate(self, n: int) -> None:
        if not 0 < self.fit_discount < 1 or self.fit_sharpness <= 0:
            raise ValueError("Invalid policy fit parameters")
        if min(self.steps, self.epochs, self.minibatch, self.sequence) < 1:
            raise ValueError("Training dimensions must be positive")
        if self.steps * n % self.minibatch:
            raise ValueError("minibatch must divide rollout size")
        if self.steps % self.sequence or self.minibatch % self.sequence:
            raise ValueError("sequence must divide steps and minibatch")
        if not 0 < self.gamma <= 1 or not 0 <= self.gae_lambda <= 1:
            raise ValueError("Invalid discount or lambda")
        if (
            not 0 < self.clip < 1
            or self.lr <= 0
            or self.grad_clip < 0
            or self.reward_scale <= 0
        ):
            raise ValueError("Invalid PPO hyperparameters")


class FastDualLobeActorCritic(nn.Module):
    """BF16 visual and RAM encoders with FP32 parameters and policy outputs."""

    def __init__(
        self, *, cnn: bool = False, recurrent: bool = False, dyna: bool = False
    ):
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
        self.stages = nn.Embedding(2, 16)
        self.x = nn.Embedding(256, 8)
        self.y = nn.Embedding(256, 8)
        self.senses = nn.Sequential(nn.Linear(SENSES + 48, 96), nn.ReLU())
        self.fusion = nn.Sequential(nn.Linear(192, 128), nn.ReLU())
        self.gru = nn.GRUCell(128, 128) if recurrent else None
        self.head = nn.Linear(128, 18)
        self.aux = FitPolicy() if dyna else None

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
            m, x, y = (senses[:, :3] * 255).round().int().unbind(1)
            stage = senses[:, 39]
            features = torch.cat(
                (senses, self.maps(m), self.x(x), self.y(y), self.stages(stage.int())),
                dim=1,
            )
            ram = self.senses(features)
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
            outbound, inbound = self.head(x).chunk(2, dim=1)
            head = torch.where(stage[:, None].bool(), inbound, outbound)
        head = head.float()
        if self.aux is not None:
            # PPO optimizes a bounded residual. Freeze the fitted head for
            # both rollout and all minibatches using this behavior policy.
            with torch.no_grad():
                logits = self.aux(senses)
            head = torch.cat((logits + 2 * torch.tanh(head[:, :8] / 2), head[:, 8:]), 1)
        return head, hidden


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
            cnn=config.cnn, recurrent=config.sequence > 1, dyna=config.dyna
        ).cuda()
        self.actor_params = [
            p
            for name, p in self.model.named_parameters()
            if not name.startswith("aux.")
        ]
        self.fit = (
            PolicyFit(
                self.model.aux, env.weights, config.fit_discount, config.fit_sharpness
            )
            if self.model.aux is not None
            else None
        )
        self.optimizer = torch.optim.AdamW(
            self.actor_params,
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
        self.delivered = torch.empty_like(self.dones)
        self.logp = torch.empty((t, n), device="cuda")
        self.values = torch.empty_like(self.logp)
        self.rewards = torch.empty_like(self.logp)
        self.adv = torch.empty_like(self.logp)
        self.returns = torch.empty_like(self.logp)
        self.losses = torch.zeros(5, device="cuda")
        self.rng = torch.randint(1, 2**31, (n,), device="cuda", dtype=torch.int32)
        self.batch = torch.empty(
            config.minibatch // config.sequence, device="cuda", dtype=torch.long
        )
        self.offsets = torch.arange(config.sequence, device="cuda")[:, None] * n
        self.rollout_graph: torch.cuda.CUDAGraph | None = None
        self._rollout_tail: list[torch.cuda.CUDAGraph] = []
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
        if self.fit:
            self.delivered[t].copy_(self.env.last[:, 2] & 1)
        if self.hidden is not None:
            assert h is not None
            self.hidden[t + 1].copy_(h.masked_fill_(self.dones[t, :, None], 0))

    @torch.no_grad()
    def _rollout(
        self, mark: Callable | None = None, start: int = 0, stop: int | None = None
    ) -> None:
        for t in range(start, self.cfg.steps if stop is None else stop):
            self._step(t, mark)
        if stop is not None and stop < self.cfg.steps:
            return
        hidden = self.hidden[-1] if self.hidden is not None else None
        head, _ = self.model(self.pixels[-1], self.senses[-1], hidden)
        if mark:
            mark("policy")
        fused_gae(
            self.rewards * self.cfg.reward_scale,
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
            nn.utils.clip_grad_norm_(self.actor_params, cfg.grad_clip, foreach=True)

    def _update(self) -> None:
        self._backward()
        self.optimizer.step()

    def capture(
        self, mark: Callable | None = None, *, segment_steps: int | None = None
    ) -> None:
        """Capture before training, after optional model/optimizer restore."""
        if self.rollout_graph is not None:
            raise RuntimeError("Graphs already captured")
        if segment_steps is not None and segment_steps < 1:
            raise ValueError("segment_steps must be positive")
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
            for p in self.actor_params:
                p.grad = torch.zeros_like(p)
            self.optimizer.step()
            for state in self.optimizer.state.values():
                state["step"].zero_()
            self.optimizer.zero_grad(set_to_none=True)
        self.rollout_graph = torch.cuda.CUDAGraph()
        self.update_graph = torch.cuda.CUDAGraph()
        # Profiling on a shared GPU can yield between graph launches. Keep
        # bootstrap, GAE and all updates at the end of the full rollout.
        width = segment_steps or self.cfg.steps
        for start in range(0, self.cfg.steps, width):
            graph = self.rollout_graph if not start else torch.cuda.CUDAGraph()
            if start:
                self._rollout_tail.append(graph)
            with torch.cuda.graph(graph):
                if start and mark:
                    mark("between_segments")
                self._rollout(mark, start, min(self.cfg.steps, start + width))
        with torch.cuda.graph(self.update_graph):
            self._update()
        if self.fit:
            self.fit.capture(self.senses, self.actions, self.dones, self.delivered)

    def iteration(
        self, mark: Callable | None = None, *, between_segments: Callable | None = None
    ) -> Tensor:
        """Run one iteration asynchronously unless a profiling callback yields."""
        self.env.clear_stats()
        self.losses.zero_()
        if self.rollout_graph is None:
            self._rollout(mark)
        else:
            self.rollout_graph.replay()
            for graph in self._rollout_tail:
                if between_segments:
                    between_segments()
                graph.replay()
        cfg = self.cfg
        for _ in range(cfg.epochs):
            order = torch.randperm(self.n * cfg.steps // cfg.sequence, device="cuda")
            for indices in order.split(self.batch.numel()):
                self.batch.copy_(indices)
                if self.update_graph is None:
                    self._update()
                else:
                    self.update_graph.replay()
        if self.fit:
            self.fit.update(self.senses, self.actions, self.dones, self.delivered)
        self.pixels[0].copy_(self.pixels[-1])
        self.senses[0].copy_(self.senses[-1])
        if self.hidden is not None:
            self.hidden[0].copy_(self.hidden[-1])
        updates = cfg.epochs * (self.n * cfg.steps // cfg.minibatch)
        explained = 1 - (self.returns - self.values).var(
            unbiased=False
        ) / self.returns.var(unbiased=False).clamp_min(1e-8)
        metrics = torch.cat(
            (
                self.losses[:4] / updates,
                self.env.total_reward[:1],
                self.env.stats,
                self.env.total_reward[1:],
                self.losses[4:] / updates,
                explained.view(1),
                self.fit.stats if self.fit else self.env.stats.new_zeros(2),
                self.env.live.trapped,
            )
        )
        return metrics
