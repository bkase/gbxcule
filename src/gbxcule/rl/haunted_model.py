"""Recurrent C.1 policies. No actor accepts a critic observation."""

from __future__ import annotations

import ctypes as ct
import math
from pathlib import Path

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from gbxcule.rl.blood_cuda import check, launch
from gbxcule.rl.haunted_spec import (
    ACT_RANGE,
    EMBED_GROUPS,
    GELU_LUT,
    OBS_SIZE,
    QMAX,
    HauntedConfig,
    load_checkpoint,
    save_checkpoint,
    tensor_shapes,
)


class Teacher(nn.Module):
    """Two policy heads gated by a recurrent estimate of milestone progress.

    The latch and short-term recurrent features are functions of OBS_V1 only.
    An auxiliary training loss teaches the latch to recognize reward events.
    """

    offset: Tensor

    def __init__(self):
        super().__init__()
        self.register_buffer("offset", torch.tensor(EMBED_GROUPS) * 256)
        self.embed = nn.Embedding(8 * 256, 8)
        self.encoder = nn.Sequential(
            nn.Linear(OBS_SIZE * 8, 384),
            nn.LayerNorm(384),
            nn.SiLU(),
            nn.Linear(384, 256),
            nn.LayerNorm(256),
            nn.SiLU(),
        )
        self.memory = nn.Linear(256, 64)
        self.gate = nn.Linear(256, 1)
        nn.init.constant_(self.gate.bias, -5)
        self.actor = nn.Sequential(
            nn.Linear(320, 256),
            nn.SiLU(),
            nn.Linear(256, 16),
        )

    def initial(self, n: int) -> Tensor:
        return self.embed.weight.new_zeros(n, 65)

    def forward(self, obs: Tensor, h: Tensor):
        z = self.encoder(self.embed(obs.long() + self.offset).flatten(1))
        trigger = self.gate(z)
        latch = torch.maximum(h[:, :1], torch.sigmoid(3 * trigger))
        memory = 0.8 * h[:, 1:] + 0.2 * self.memory(z).tanh()
        heads = self.actor(torch.cat((z, memory), dim=1)).view(-1, 2, 8)
        logits = torch.lerp(heads[:, 0], heads[:, 1], latch)
        return logits, torch.cat((latch, memory), dim=1), heads, trigger


class BadgeTeacher(Teacher):
    """Learn a continuation without overwriting the parcel policy.

    The second memory learns to recognize the next reward event from the
    screen. The initial actor and its private state remain entirely C.1.
    """

    def __init__(self):
        super().__init__()
        self.parcel = Teacher().requires_grad_(False)

    def initial(self, n: int) -> Tensor:
        return self.embed.weight.new_zeros(n, 130)

    def forward(self, obs: Tensor, h: Tensor):
        before, prior, _, first = self.parcel(obs, h[:, 65:])
        _, state, heads, trigger = super().forward(obs, h[:, :65])
        latch = torch.minimum(state[:, :1], prior[:, :1])
        combined = torch.cat((latch, state[:, 1:], prior), dim=1)
        gates = torch.cat((trigger, first), dim=1)
        return torch.lerp(before, heads[:, 0], latch), combined, heads[:, :1], gates


class AsymmetricValue(nn.Module):
    """Training-only critic, with no shared parameters or output path to actors."""

    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(48, 128),
            nn.SiLU(),
            nn.Linear(128, 128),
            nn.SiLU(),
            nn.Linear(128, 1),
        )

    def forward(self, privileged: Tensor):
        return self.net(privileged.clamp(-1, 1)).squeeze(-1)


MT4_RATES = (0.5, 0.75, 0.875, 0.9375)
NORM_EPS = 1.0e-5
UNIT = ACT_RANGE / QMAX


def _ste(x: Tensor, value: Tensor) -> Tensor:
    return value.detach() + (x - x.detach())


def rms_norm_clip(x: Tensor) -> Tensor:
    return (x / (x.square().mean(-1, keepdim=True) + NORM_EPS).sqrt()).clamp(
        -ACT_RANGE, ACT_RANGE
    )


def act_fake_quant(x: Tensor) -> Tensor:
    x = x.clamp(-ACT_RANGE, ACT_RANGE)
    return _ste(x, (x / ACT_RANGE * QMAX).round() / QMAX * ACT_RANGE)


def ternarize_ste(w: Tensor, threshold: Tensor) -> Tensor:
    return _ste(w, (w > threshold).float() - (w < -threshold).float())


def q8_8_ste(scale: Tensor) -> Tensor:
    return _ste(scale, (scale * 256).round().clamp(0, 65535) / 256)


def gelu_approx(x: Tensor) -> Tensor:
    inner = (x + x * x * x * 0.044715) * math.sqrt(2 / math.pi)
    return x * (inner.tanh() + 1.0) * 0.5


def _rounded(x: Tensor) -> Tensor:
    # The integer cartridge uses nearest, ties away, for signed divisions.
    return _ste(x, x.sign() * (x.abs() + 0.5).floor())


def _norm(x: Tensor, hard: bool) -> Tensor:
    normed = rms_norm_clip(x)
    if not hard:
        return normed
    raw = (x.detach() / UNIT).round()
    rms = (raw.square().mean(-1, keepdim=True).floor() + 1).sqrt().floor()
    silicon = _rounded(raw * QMAX / (ACT_RANGE * rms)).clamp(-QMAX, QMAX)
    return _ste(act_fake_quant(normed), silicon * UNIT)


class Projection(nn.Module):
    """Latent FP32 matrix (or bank), threshold and learned per-row Q8.8 scale."""

    threshold: Tensor

    def __init__(self, shape: tuple[int, ...], gain: float = 1.0):
        super().__init__()
        self.weight = nn.Parameter(torch.randn(shape) * (gain / math.sqrt(shape[-1])))
        self.scale = nn.Parameter(torch.ones(shape[:-1]))
        self.register_buffer("threshold", torch.zeros(*shape[:-1], 1))

    @torch.no_grad()
    def calibrate(self, fraction: float):
        magnitude = self.weight.abs()
        self.threshold.copy_(fraction * magnitude.mean(-1, keepdim=True))
        keep = magnitude > self.threshold
        mean = (keep * magnitude).sum(-1) / keep.sum(-1).clamp_min(1)
        self.scale.copy_(mean.clamp_min(1 / 256))

    @torch.no_grad()
    def cap_density(self, density: float):
        """Tighten the ternary dead zone to bound unrolled ADD/SUB count."""
        cols = self.weight.shape[-1]
        keep = max(1, int(cols * density))
        if keep < cols:
            cutoff = self.weight.abs().topk(keep + 1, dim=-1).values[..., -1:]
            self.threshold.copy_(torch.maximum(self.threshold, cutoff))

    def matrix(self, hard: bool):
        return ternarize_ste(self.weight, self.threshold) if hard else self.weight

    def forward(self, x: Tensor, hard: bool):
        return _project(x, self.matrix(hard), self.scale, hard)


def _project(x: Tensor, weight: Tensor, scale: Tensor, hard: bool):
    if not hard:
        return F.linear(x, weight)
    raw = _ste(x / UNIT, (x / UNIT).round())
    z = F.linear(raw, weight) * q8_8_ste(scale)
    return _rounded(z) * UNIT


def _clip(x: Tensor, hard: bool) -> Tensor:
    return x.clamp(-ACT_RANGE, ACT_RANGE) if hard else x


DEFAULT_CONFIG = HauntedConfig()


class Student(nn.Module):
    """Ternary MT4 and sparse hard Top-1. Only selected expert rows are used."""

    offset: Tensor
    decay: Tensor
    fixed: Tensor
    feature: Tensor

    def __init__(self, cfg: HauntedConfig = DEFAULT_CONFIG):
        super().__init__()
        self.cfg = cfg
        self.hard = False
        self.register_buffer("offset", torch.tensor(EMBED_GROUPS) * 256)
        self.register_buffer(
            "decay", torch.tensor(MT4_RATES).repeat_interleave(cfg.d_model // 4)
        )
        self.embed = nn.Parameter(torch.randn(8, 256) * 0.65)
        shapes = tensor_shapes(cfg)
        self.enc = Projection(shapes["enc"])
        self.state_in = Projection(shapes["state_in"], 0.12)
        self.state_out = Projection(shapes["state_out"])
        self.up = Projection(shapes["up"])
        self.down = Projection(shapes["down"])
        self.router = Projection(shapes["router"])
        self.head = Projection(shapes["head"])
        self.register_buffer("fixed", torch.zeros_like(self.embed, dtype=torch.bool))
        self.register_buffer("feature", torch.zeros(2, OBS_SIZE))
        self.memory_slots = 0
        self.gates = 0
        self.density = 1.0

    def initial(self, n: int):
        return self.embed.new_zeros(n, self.cfg.d_model)

    def projections(self):
        return dict(
            enc=self.enc,
            state_in=self.state_in,
            state_out=self.state_out,
            up=self.up,
            down=self.down,
            router=self.router,
            head=self.head,
        )

    @torch.no_grad()
    def calibrate(self, fraction: float = 0.7):
        for p in self.projections().values():
            p.calibrate(fraction)
            if self.density < 1:
                p.cap_density(self.density)
                mag = p.weight.abs()
                keep = mag > p.threshold
                p.scale.copy_(
                    ((mag * keep).sum(-1) / keep.sum(-1).clamp_min(1)).clamp_min(
                        1 / 256
                    )
                )
        self.hard = True
        self.constrain()

    @torch.no_grad()
    def constrain(self):
        """Keep an optional distilled slow-band memory feature on its grid."""
        if self.hard and self.density < 1:
            for p in self.projections().values():
                p.cap_density(self.density)
        k = self.memory_slots
        if not k:
            return
        self.embed.clamp_(-19 * UNIT, 19 * UNIT)
        self.embed.masked_fill_(self.fixed, 26 * UNIT)
        self.state_in.weight[-k:].zero_()
        for gate in range(self.gates):
            row = -1 - gate
            self.enc.weight[row].copy_(
                self.feature[gate] * (1 if self.hard else 1 / 256)
            )
            start = self.cfg.d_model - k + gate * k // self.gates
            cells = slice(start, start + k // self.gates)
            self.state_in.weight[cells, row].fill_(1 if self.hard else 0.25)
        self.enc.threshold[-self.gates :].fill_(0.5)
        self.enc.scale[-self.gates :].fill_(1 / 256)
        self.state_in.threshold[-k:].fill_(0.5)
        self.state_in.scale[-k:].fill_(4.0)

    def encode(self, obs: Tensor):
        embed = act_fake_quant(self.embed) if self.hard else self.embed
        x = embed.flatten()[obs.long() + self.offset]
        x = _clip(self.enc(x, self.hard), self.hard)
        delta = self.state_in(_norm(x, self.hard), self.hard)
        return x, delta

    def recurrent(self, h: Tensor, delta: Tensor):
        old = self.decay * h
        if self.hard:
            old = _rounded(_ste(h / UNIT, (h / UNIT).round()) * self.decay) * UNIT
        return _clip(old + delta, self.hard)

    def forward(self, obs: Tensor, h: Tensor):
        x, delta = self.encode(obs)
        h = self.recurrent(h, delta)
        y = self.state_out(h, self.hard)
        if self.hard:
            y = act_fake_quant(y)
        x = _clip(x + y, self.hard)
        routes = []
        aux = x.new_zeros(())
        up, down = self.up.matrix(self.hard), self.down.matrix(self.hard)
        for b in range(self.cfg.n_blocks):
            z = _norm(x, self.hard)
            routing = _ste(z / UNIT, (z / UNIT).round()) if self.hard else z
            raw = F.linear(routing, self.router.matrix(self.hard)[b])
            if self.hard:
                raw = raw * (UNIT / math.sqrt(self.cfg.d_model))
            choice = raw.argmax(1)
            routes.append(choice)
            probs = raw.softmax(1)
            freq = (
                (choice[:, None] == torch.arange(self.cfg.n_experts, device=x.device))
                .float()
                .mean(0)
            )
            aux = aux + 0.01 * self.cfg.n_experts * (freq * probs.mean(0)).sum()
            aux = aux + 0.001 * raw.logsumexp(1).square().mean()
            # Group rows by router winner. CUDA rollout uses the fused kernel
            # below and needs no host grouping. This path also supports CPUs.
            order = choice.argsort()
            sizes = torch.bincount(choice, minlength=self.cfg.n_experts).tolist()
            chunks = z[order].split(sizes)
            deltas = []
            for e, inputs in enumerate(chunks):
                hidden = _project(inputs, up[b, e], self.up.scale[b, e], self.hard)
                hidden = gelu_approx(_clip(hidden, self.hard))
                if self.hard:
                    hidden = act_fake_quant(hidden)
                deltas.append(
                    _project(hidden, down[b, e], self.down.scale[b, e], self.hard)
                )
            update = torch.cat(deltas)[order.argsort()]
            x = _clip(x + _clip(update, self.hard), self.hard)
        z = _norm(x, self.hard)
        if self.hard:
            z = _ste(z / UNIT, (z / UNIT).round())
        logits = F.linear(z, self.head.matrix(self.hard))
        if self.hard:
            logits = logits * (UNIT * 2.5 / math.sqrt(self.cfg.d_model))
        return logits, h, torch.stack(routes, 1), aux

    @torch.no_grad()
    def tensors(self):
        if not self.hard:
            raise ValueError("Calibrate and run hard QAT before exporting")
        out = {"embed": (self.embed / UNIT).round().clamp(-127, 127).to(torch.int8)}
        for k, p in self.projections().items():
            out[k] = p.matrix(True).to(torch.int8)
            if k not in ("router", "head"):
                out[k + "_scale"] = (256 * q8_8_ste(p.scale)).to(torch.uint16)
        return out

    def export(self, path: Path):
        save_checkpoint(
            path, self.cfg, {k: v.cpu().numpy() for k, v in self.tensors().items()}
        )


class _Network(ct.Structure):
    _fields_ = [
        *((k, ct.c_uint32) for k in ("d", "f", "experts", "blocks")),
        *(
            (k, ct.c_void_p)
            for k in (
                "embed",
                "enc",
                "state_in",
                "state_out",
                "up",
                "down",
                "router",
                "head",
                "gelu",
                "enc_scale",
                "state_in_scale",
                "state_out_scale",
                "up_scale",
                "down_scale",
            )
        ),
    ]


class IntegerPolicy:
    """Batched independent CUDA integer forward from the binary wire format."""

    def __init__(self, cfg: HauntedConfig, weights: dict[str, Tensor]):
        self.cfg = cfg
        shapes = tensor_shapes(cfg)
        self.storage = {**weights, "gelu": torch.from_numpy(GELU_LUT).cuda()}
        for k, shape in shapes.items():
            check(
                weights[k], torch.uint16 if k.endswith("_scale") else torch.int8, shape
            )
        self.args = ct.byref(
            _Network(
                cfg.d_model,
                cfg.d_ff,
                cfg.n_experts,
                cfg.n_blocks,
                *(self.storage[field[0]].data_ptr() for field in _Network._fields_[4:]),
            )
        )

    @classmethod
    def load(cls, path: Path):
        cfg, weights = load_checkpoint(path)
        return cls(cfg, {k: torch.from_numpy(w).cuda() for k, w in weights.items()})

    def initial(self, n: int):
        return self.storage["embed"].new_zeros(n, self.cfg.d_model)

    def __call__(self, obs: Tensor, state: Tensor):
        n = len(obs)
        check(obs, torch.uint8, (n, OBS_SIZE))
        check(state, torch.int8, (n, self.cfg.d_model))
        logits = obs.new_empty((n, 8), dtype=torch.int32)
        routes = obs.new_empty((n, self.cfg.n_blocks))
        new = torch.empty_like(state)
        launch("haunted_forward", n, self.args, obs, state, new, routes, logits)
        return logits, new, routes


def integer_sample(raw: Tensor, seed: Tensor, table: Tensor):
    """Eight xorshift16 draws and the cartridge's signed Gumbel lookup."""
    scores = []
    for j in range(8):
        seed = seed ^ ((seed << 7) & 65535)
        seed = seed ^ (seed >> 9)
        seed = seed ^ ((seed << 8) & 65535)
        noise = table.gather(1, (seed >> 8)[:, None]).flatten()
        scores.append(raw[:, j] + noise)
    return torch.stack(scores, 1).argmax(1).byte(), seed
