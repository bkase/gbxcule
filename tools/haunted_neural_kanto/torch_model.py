"""Batched hard recall. FP32 accumulates these integer dots exactly.

Use inference_mode() for rollouts. With autograd enabled, categorical scores,
top-one recall, trits and hard reset/set pulses get straight-through gradients.
The integer state is for rollout. Optimize the exposed pre-pack gate outputs.
"""

from __future__ import annotations

from typing import NamedTuple

import torch
from torch import Tensor, nn

from gbxcule.rl.haunted_model import integer_sample
from gbxcule.rl.haunted_spec import gumbel_table
from tools.haunted_neural_rl.model import BASE, Policy, ste, trits, update

from .model import (
    COUNT,
    CURSOR,
    DECAY,
    DIRECTORY,
    DIST,
    EPISODE,
    GAIN,
    LATCH,
    RECENT,
    ROW,
    SLOTS,
    STATE_GAIN,
    WRITE,
    Net,
)


class Sampler(nn.Module):
    """Eight xorshift16 draws, matched to the cartridge's signed Gumbel table."""

    noise: Tensor

    def __init__(self):
        super().__init__()
        self.register_buffer(
            "noise", torch.tensor(gumbel_table(0.17), dtype=torch.int32)
        )

    def forward(self, logits, seed):
        return integer_sample(
            logits.int(), seed.int(), self.noise.expand(len(seed), -1)
        )


class Read(NamedTuple):
    logits: Tensor
    bits: Tensor
    expert: Tensor
    row: Tensor
    write: Tensor
    command: Tensor
    scores: Tensor
    fine: Tensor


def _matches(query, keys, frozen):
    """Exact categorical equality with a smooth surrogate for fitting keys."""
    if frozen:
        return (query == keys).sum(-1, dtype=torch.int32)
    hard = (query == keys.round().clamp(0, 255)).float()
    if not torch.is_grad_enabled():
        return hard.sum(-1)
    soft = (1 + (query - keys).abs()).reciprocal()
    return ste(soft, hard).sum(-1)


def _select(rows, scores, index):
    hard = (torch.arange(rows.shape[1], device=rows.device) == index[:, None]).float()
    weights = ste(scores.softmax(-1), hard)
    return torch.bmm(weights[:, None], rows).squeeze(1)


class Memory(nn.Module):
    """Shared QAT implementation for both the 64x70 and 16x32 key layouts."""

    cols: Tensor
    coarse_cols: Tensor
    confirm: Tensor
    shifts: Tensor
    slots: Tensor
    decay: Tensor
    ring_cols: Tensor
    offset: Tensor

    def __init__(self, weights, *, legacy=False, frozen=False):
        super().__init__()
        self.legacy = legacy
        self.frozen = frozen
        self.trainable = nn.ParameterDict()
        for name, value in weights.items():
            if name == "recency":
                continue
            if name in (
                "coarse",
                "keys",
                "value",
                "up",
                "head",
                "gate",
                "write",
                "context",
            ):
                self.trainable["prototypes" if name == "keys" else name] = nn.Parameter(
                    torch.tensor(value)
                    if frozen
                    else torch.tensor(value, dtype=torch.float32),
                    requires_grad=not frozen,
                )
            else:
                self.register_buffer(name, torch.tensor(value, dtype=torch.long))
        self.register_buffer("offset", torch.arange(DIRECTORY))

    def read(self, x, bits) -> Read:
        w = self.trainable
        if self.legacy:
            # The old directories are unequal in size. Never let a new key
            # compete with the frozen prefix, even on a zero-score tie.
            ctx = w["context"][None]
            coarse = w["coarse"][None]
            start = 0
        else:
            start = (bits[:, :5].long() << self.shifts[:5]).sum(1) * DIRECTORY
            idx = start[:, None] + self.offset
            ctx = w["context"][idx]
            coarse = w["coarse"][idx]
        score = _matches(x[:, None, self.coarse_cols], coarse, self.frozen)
        if not self.frozen:
            ctx = ste(ctx, (ctx >= 0.5).float())
        score += STATE_GAIN * _matches(bits[:, None], ctx, self.frozen)
        if self.legacy:
            score = score.masked_fill(bits[:, None, 0] != ctx[:, :, 0].round(), -1)
        win = score.argmax(1)
        e = start + win
        z = x.gather(1, self.cols[e])
        fine = _matches(z[:, None], w["prototypes"][e], self.frozen)
        j = fine.argmax(1)
        if self.frozen:
            v, cmd = w["value"][e, j].float(), w["gate"][e, j].float()
        elif torch.is_grad_enabled():
            # A hard mixture coefficient is exactly one on the winning
            # expert. Its derivative carries credit back to the router.
            prob = score.softmax(1).gather(1, win[:, None])
            route = ste(prob, torch.ones_like(prob))
            v = _select(trits(w["value"][e]), fine, j) * route
            cmd = _select(trits(w["gate"][e]), fine, j) * route
        else:
            v, cmd = trits(w["value"][e, j]), trits(w["gate"][e, j])
        if self.legacy:
            columns, tokens = self.confirm[e, j].unbind(-1)
            match = x.gather(1, columns[:, None])[:, 0] == tokens
            cmd = torch.where(((tokens == 0) | match)[:, None], cmd, 0)
            write = torch.zeros_like(j)
        else:
            pulse = w["write"][e, j]
            write = pulse if self.frozen else ste(pulse, (pulse >= 0.5).float())

        def weights(key):
            value = w[key][e]
            return value.float() if self.frozen else trits(value)

        raw = torch.bmm(v[:, None], weights("up"))
        hidden = (raw >= 0).float()
        if not self.frozen and torch.is_grad_enabled():
            hidden = ste(torch.sigmoid(raw * 0.55), hidden)
        logits = torch.bmm(hidden, weights("head"))[:, 0] * GAIN
        return Read(logits, update(bits, cmd), e, j, write, cmd, score, fine)


class LegacyMemory(Memory):
    def forward(self, x, bits):
        y = self.read(x, bits)
        return y.logits, y.bits, y.expert + BASE


class BadgePolicy(Policy):
    """Frozen integer MT4 path plus trainable legacy memory. Same call as Policy."""

    def __init__(self, t, w):
        super().__init__(t, w)
        self.memory = LegacyMemory(w, legacy=True)

    def forward(self, obs, old):
        t = dict(self.named_buffers())
        w = dict(self.memory.named_buffers())

        def project(layer, x, route=None):
            weight, scale = t[layer], t[layer + "_scale"]
            if route is None:
                dot = x.float() @ weight.T
            else:
                dot = torch.bmm(weight[0, route], x.float().unsqueeze(2)).squeeze(2)
                scale = scale[0, route]
            raw = dot.int() * scale.int()
            value = raw.sign() * ((raw.abs() + 128) >> 8)
            # A delta can exceed 127 and cancel a negative memory cell.
            # Saturate after addition for state_in, before it elsewhere.
            return value if layer == "state_in" else value.clamp(-127, 127)

        def norm(x):
            rms = ((x.square().sum(1, keepdim=True) >> 7) + 1).float().sqrt().int()
            y = (x.abs() * 127 + 4 * rms) // (8 * rms)
            return x.sign() * y.clamp(max=127)

        def event(key, threshold):
            columns, tokens = w[key].T
            return (obs[:, columns] == tokens).sum(1) >= threshold

        enc = project("enc", t["embed"][t["groups"], obs.long()])
        enc[:, 121] = torch.where(event("restore", w["thresholds"][0]), 127, -127)
        old32 = old.int()
        decay = old32.sign() * ((old32.abs() * t["decay"].int() + 128) >> 8)
        h = (decay + project("state_in", norm(enc))).clamp(-127, 127)
        x = (enc + project("state_out", h)).clamp(-127, 127)
        z = norm(x)
        route = (z.float() @ t["router"][0].T).argmax(1)
        hidden = t["gelu"][project("up", z, route)]
        prefix = norm((x + project("down", hidden, route)).clamp(-127, 127))
        logits = prefix.float() @ t["head"].T
        reset = (route == w["recover_expert"]) & event(
            "recover", w["recover_threshold"]
        )
        h[:, w["reset"]] = torch.where(reset[:, None], 0, h[:, w["reset"]])
        code = (old32[:, 0] & 255) + ((old32[:, 1] & 255) << 8)
        use = (code != 0) | ((route == 11) & event("complete", w["thresholds"][1]))
        address = torch.where(code == 0, w["initial"], code)
        bits = ((address[:, None] >> t["positions"]) & 1).float()
        y, new, e = self.memory(obs, bits)
        result = (new.int() << t["positions"]).sum(1)
        next_h = old.clone()
        next_h[:, 0] = result.to(torch.int8)
        next_h[:, 1] = (result >> 8).to(torch.int8)
        return (
            torch.where(use[:, None], y, logits),
            torch.where(use, e, route),
            torch.where(use[:, None], next_h, h.to(torch.int8)),
        )


class CompactPolicy(Memory):
    def __init__(self, net: Net, *, frozen=False):
        """Use frozen=True to gather packed integer tensors for inference."""
        net.validate()
        super().__init__(vars(net), frozen=frozen)
        self.recency = net.recency
        self.register_buffer("shifts", torch.arange(8))
        self.register_buffer("slots", torch.arange(SLOTS))
        self.register_buffer("decay", torch.tensor(DECAY, dtype=torch.int32))

    def transition(self, obs, state, ring):
        """OBS uint8[B,138], state int8[B,128], ring uint8[B,32,8]."""
        count, cursor = state[:, COUNT], state[:, CURSOR]
        q = obs[:, self.ring_cols]
        d = (q[:, None] != ring).sum(-1)
        valid = self.slots < count[:, None]
        distance = d.masked_fill(~valid, EPISODE + 1).amin(1)
        old = state[:, RECENT:DIST].int()
        x = torch.cat((obs, old.byte(), distance[:, None].byte()), 1)
        bits = ((state[:, LATCH:RECENT, None].int() >> self.shifts) & 1).flatten(1)
        y = self.read(x, bits.float())
        out = state.clone()
        out[:, LATCH:RECENT] = (
            (y.bits.view(-1, 4, 8).int() << self.shifts).sum(2).to(torch.int8)
        )
        if self.recency:
            h = old.sign() * ((old.abs() * self.decay + 128) >> 8)
            out[:, RECENT:DIST] = torch.where(y.command == 0, h, 127 * y.command).to(
                torch.int8
            )
        else:
            out[:, RECENT:DIST] = 0
        out[:, DIST], out[:, ROW], out[:, WRITE] = distance, y.row, y.write
        enable = y.write.bool()
        out[:, CURSOR] = (cursor + enable) & (SLOTS - 1)
        out[:, COUNT] = (count + enable).clamp(max=SLOTS)
        replace = enable[:, None] & (self.slots == cursor[:, None])
        return y, out, torch.where(replace[:, :, None], q[:, None], ring)

    def forward(self, obs, state, ring):
        y, out, records = self.transition(obs, state, ring)
        return y.logits, y.expert, out, records

    @torch.no_grad()
    def restore_prefix(self, frozen: CompactPolicy):
        """Restore installed rows after each optimizer step, including decay."""
        n = len(frozen.cols)
        if n > len(self.cols) or frozen.recency != self.recency:
            raise ValueError("Incompatible frozen checkpoint")
        for key, value in self.trainable.items():
            value[:n].copy_(frozen.trainable[key])
        self.cols[:n].copy_(frozen.cols)
        self.coarse_cols.copy_(frozen.coarse_cols)
        self.ring_cols.copy_(frozen.ring_cols)

    @torch.no_grad()
    def export(self) -> Net:
        arrays = {}
        for k in ("ring_cols", "coarse_cols", "cols"):
            arrays[k] = getattr(self, k).cpu().numpy().astype("u1")
        for k, v in self.trainable.items():
            k = "keys" if k == "prototypes" else k
            if self.frozen:
                value = v
            elif k in ("keys", "coarse"):
                value = v.round().clamp(0, 255).byte()
            elif k in ("write", "context"):
                value = (v >= 0.5).byte()
            else:
                value = trits(v).to(torch.int8)
            arrays[k] = value.cpu().numpy()
        net = Net(**arrays, recency=self.recency)
        net.validate()
        return net


class HybridPolicy(nn.Module):
    """Mixed replay batches. For extension-only rollouts use compact directly."""

    def __init__(self, t, w, net):
        super().__init__()
        self.badges = BadgePolicy(t, w)
        self.compact = CompactPolicy(net)

    def forward(self, obs, state, ring):
        y, e, h = self.badges(obs, state)
        z, expert, memory, slots = self.compact(obs, state, ring)
        use = state[:, 1] == -1
        return (
            torch.where(use[:, None], z, y),
            torch.where(use, expert + 85, e),
            torch.where(use[:, None], memory, h),
            torch.where(use[:, None, None], slots, ring),
        )


def benchmark_cpu(batch=256, steps=128):
    """Single-thread vectorized policy throughput, excluding I/O and emulation."""
    import time

    from .model import benchmark

    torch.set_num_threads(1)
    policy = CompactPolicy(benchmark(), frozen=True)
    generator = torch.Generator().manual_seed(61)
    x = torch.randint(256, (batch, 138), dtype=torch.uint8, generator=generator)
    h = torch.zeros(batch, 128, dtype=torch.int8)
    ring = torch.zeros(batch, SLOTS, EPISODE, dtype=torch.uint8)
    with torch.inference_mode():
        for _ in range(10):
            _, _, h, ring = policy(x, h, ring)
        start = time.perf_counter()
        for _ in range(steps):
            _, _, h, ring = policy(x, h, ring)
        return batch * steps / (time.perf_counter() - start)


if __name__ == "__main__":
    print(f"{benchmark_cpu():,.0f} batched actor decisions/s on one CPU thread")
