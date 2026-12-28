"""Hard attention, trainable ternary write gates and isolated QAT experts.

A memory row contains a categorical pattern, ternary value embedding and
write vector. Top-1 attention is the zero-temperature Hopfield update.
The frozen prefix and new banks share the same physical input and sampler.
"""

import numpy as np
import torch
from torch import nn

from gbxcule.rl.haunted_spec import EMBED_GROUPS, GELU_LUT, rms_norm_clip

from .fit import match

BASE = 14
DIM = 24
HIDDEN = 32
LATCHES = 16
GAIN = 3
STATE_GAIN = 6


def slot(expert):
    """Single-byte SM83 telemetry slot, unique in the active directory."""
    return int(expert) if expert < BASE else BASE + (int(expert) - BASE) % (256 - BASE)


def expert_id(w, reported, prior):
    """Expand a telemetry slot using the same pre-decision directory."""
    if reported < BASE or reported + (256 - BASE) >= BASE + len(w["context"]):
        return reported
    code = prior or int(w["initial"])
    for i in range(reported - BASE, len(w["context"]), 256 - BASE):
        if pack(w["context"][i]) == code:
            return i + BASE
    raise ValueError("Invalid telemetry slot in this directory")


def ste(x, discrete):
    return discrete.detach() + (x - x.detach())


def trits(w):
    return ste(w, (w > 0.32).float() - (w < -0.32).float())


def update(bits, command):
    # c=+1 SET, c=-1 RESET, c=0 HOLD. The forward is a Boolean mux.
    hard = torch.where(command == 0, bits, (command > 0).float())
    return ste((bits + command).clamp(0, 1), hard)


class Experts(nn.Module):
    def __init__(self, n, rows):
        super().__init__()
        self.value = nn.Parameter(torch.randn(n, rows, DIM) * 0.42)
        self.up = nn.Parameter(torch.randn(n, DIM, HIDDEN) * 0.42)
        self.head = nn.Parameter(torch.randn(n, HIDDEN, 8) * 0.42)
        self.gate = nn.Parameter(torch.zeros(n, rows, LATCHES))

    def forward(self, bits):
        score = trits(self.value) @ trits(self.up)
        units = ste(torch.sigmoid(score * 0.55), (score >= 0).float())
        logits = (units @ trits(self.head)) * GAIN
        return logits, update(bits, trits(self.gate))

    def export(self):
        return {
            k: trits(w.detach()).cpu().numpy().astype("i1")
            for k, w in self.named_parameters()
        }


def unpack(code):
    return (
        (np.asarray(code)[..., None].astype("i4") >> np.arange(LATCHES)) & 1
    ).astype("i1")


def pack(bits):
    return int(bits @ (1 << np.arange(LATCHES)))


def prefix(t, w, obs, old):
    """Independent integer reference for the frozen layers and new restore key."""

    def project(k, x, *idx):
        v = (t[k][idx] @ x.astype("i4")) * t[k + "_scale"][idx].astype("i4")
        return np.sign(v) * ((abs(v) + 128) // 256)

    x = project("enc", t["embed"][EMBED_GROUPS, obs]).clip(-127, 127)
    x[121] = 127 if match(obs, w["restore"]) >= w["thresholds"][0] else -127
    prev = old.astype("i4")
    decay = np.repeat([128, 192, 224, 240], 32)
    h = (
        np.sign(prev) * ((abs(prev) * decay + 128) // 256)
        + project("state_in", rms_norm_clip(x))
    ).clip(-127, 127)
    x = (x + project("state_out", h).clip(-127, 127)).clip(-127, 127)
    z = rms_norm_clip(x).astype("i4")
    expert = int((t["router"][0] @ z).argmax())
    v = GELU_LUT[project("up", z, 0, expert).clip(-127, 127)]
    residual = project("down", v, 0, expert).clip(-127, 127)
    logits = t["head"] @ rms_norm_clip((x + residual).clip(-127, 127)).astype("i4")
    if (
        expert == w["recover_expert"]
        and match(obs, w["recover"]) >= w["recover_threshold"]
    ):
        h[w["reset"]] = 0
    return logits.astype("<i2"), expert, h.astype("i1")


def recall(w, obs, bits):
    score = (obs[w["coarse_cols"]] == w["coarse"]).sum(1)
    score += STATE_GAIN * (bits == w["context"]).sum(1)
    ctx = w["context"]
    eligible = (
        (ctx[:, 0] == bits[0]) & (ctx[:, 8] == 1) if bits[8] else (ctx == bits).all(1)
    )
    score[~eligible] = -1
    e = score.argmax()
    hits = (obs[w["cols"][e]] == w["keys"][e]).sum(1)
    j = hits.argmax()
    gate = w["gate"][e, j]
    if "confirm" in w:
        col, token = w["confirm"][e, j]
        if token and obs[col] != token:
            gate = np.zeros_like(gate)
    new = np.where(gate == 0, bits, gate > 0)
    hidden = (w["value"][e, j] @ w["up"][e] >= 0).astype("i2")
    return (hidden @ w["head"][e]) * GAIN, int(e) + BASE, pack(new)


def forward(t, w, raw, old):
    obs = np.frombuffer(raw, np.uint8) if isinstance(raw, bytes) else raw
    code = int.from_bytes(old[:2].tobytes(), "little")
    if not code:
        y, e, h = prefix(t, w, obs, old)
        if e != 11 or match(obs, w["complete"]) < w["thresholds"][1]:
            return y, e, h
        code = int(w["initial"])
    y, e, new = recall(w, obs, unpack(code))
    h = old.copy()
    h[:2] = np.frombuffer(new.to_bytes(2, "little"), "i1")
    return y, e, h


class Memory(nn.Module):
    """Batched CUDA and CPU hard attention with stable lowest-index ties."""

    def __init__(self, w):
        super().__init__()
        for k, v in w.items():
            self.register_buffer(k, torch.as_tensor(v.astype("i4")))

    def forward(self, x, bits):
        t = dict(self.named_buffers())
        z = x[:, t["coarse_cols"]]
        score = (z[:, None] == t["coarse"]).sum(-1)
        score += STATE_GAIN * (bits[:, None] == t["context"]).sum(-1)
        ctx = t["context"]
        legacy = (bits[:, None, 0] == ctx[None, :, 0]) & (ctx[None, :, 8] == 1)
        eligible = torch.where(
            bits[:, 8:9] != 0, legacy, (bits[:, None] == ctx).all(-1)
        )
        score = score.masked_fill(~eligible, -1)
        e = score.argmax(-1)
        z = x.gather(1, t["cols"][e].long())
        j = (z[:, None] == t["keys"][e]).sum(-1).argmax(-1)
        v = t["value"][e, j].float()
        h = (torch.bmm(v[:, None], t["up"][e].float()) >= 0).float()
        logits = torch.bmm(h, t["head"][e].float())[:, 0] * GAIN
        gate = t["gate"][e, j]
        if "confirm" in t:
            cols, tokens = t["confirm"][e, j].unbind(-1)
            match = x.gather(1, cols.long()[:, None])[:, 0] == tokens
            gate = torch.where(((tokens == 0) | match)[:, None], gate, 0)
        return logits, update(bits, gate), e + BASE


class Policy(nn.Module):
    """Full tensor reference, including the frozen integer prefix and handoff.

    All products inside matrix multiplies are signed byte by trit or smaller.
    Rounding, scaling, packing and thresholding are explicit, including ties.
    """

    def __init__(self, t, w):
        super().__init__()
        self.memory = Memory(w)
        for k, v in t.items():
            self.register_buffer(k, torch.tensor(v.astype("f4")))
        self.register_buffer("groups", torch.tensor(EMBED_GROUPS))
        self.register_buffer(
            "decay", torch.tensor([128, 192, 224, 240]).repeat_interleave(32)
        )
        self.register_buffer("gelu", torch.tensor(GELU_LUT).float())
        self.register_buffer("positions", torch.arange(LATCHES))

    def forward(self, obs, old):
        t = dict(self.named_buffers())
        w = dict(self.memory.named_buffers())

        def rounding(y):
            return y.sign() * (y.abs() + 0.5).floor()

        def project(name, x, index=None):
            weight, scale = t[name], t[name + "_scale"]
            if index is None:
                v = x @ weight.T
            else:
                v = torch.bmm(weight[0, index], x[:, :, None]).squeeze(-1)
                scale = scale[0, index]
            return rounding(v * scale / 256).clamp(-127, 127)

        def norm(x):
            rms = (x.square().mean(-1, keepdim=True).floor() + 1).sqrt().floor()
            return rounding(x * 127 / (8 * rms)).clamp(-127, 127)

        def event(key, i):
            cols, tokens = w[key].T
            return (obs[:, cols] == tokens).sum(1) >= w["thresholds"][i]

        z = project("enc", t["embed"][t["groups"], obs.long()])
        z[:, 121] = torch.where(event("restore", 0), 127.0, -127.0)
        h = (
            rounding(old.float() * t["decay"] / 256) + project("state_in", norm(z))
        ).clamp(-127, 127)
        x = (z + project("state_out", h)).clamp(-127, 127)
        v = norm(x)
        e = (v @ t["router"][0].T).argmax(1)
        a = t["gelu"][project("up", v, e).long()]
        y = norm((x + project("down", a, e)).clamp(-127, 127)) @ t["head"].T

        cols, tokens = w["recover"].T
        recover = (e == w["recover_expert"]) & (
            (obs[:, cols] == tokens).sum(1) >= w["recover_threshold"]
        )
        h[:, w["reset"]] = torch.where(recover[:, None], 0.0, h[:, w["reset"]])
        code = (old[:, 0].int() & 255) + 256 * (old[:, 1].int() & 255)
        use = (code != 0) | ((e == 11) & event("complete", 1))
        code = torch.where(code == 0, w["initial"], code)
        bits = ((code[:, None] >> t["positions"]) & 1).float()
        logits, new, route = self.memory(obs, bits)
        packed = (new.int() << t["positions"]).sum(1)
        state = old.clone()
        state[:, 0] = packed.to(torch.int8)
        state[:, 1] = (packed >> 8).to(torch.int8)
        return (
            torch.where(use[:, None], logits, y),
            torch.where(use, route, e),
            torch.where(use[:, None], state, h.to(torch.int8)),
        )
