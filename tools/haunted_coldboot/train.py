"""Fit a sparse MT4 cartridge by CPU quantization-aware imitation learning."""

from __future__ import annotations

import argparse

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from gbxcule.rl.haunted_spec import (
    EMBED_GROUPS,
    GELU_LUT,
    HauntedConfig,
    save_checkpoint,
    tensor_shapes,
)

from . import ROOT

CFG = HauntedConfig(120, 160, 3, compact=True)
# Spatial inputs, V2c opponent and battle fields, OAM and last action.
COLUMNS = [
    *range(90),
    90,
    91,
    92,
    93,
    *range(101, 107),
    110,
    111,
    112,
    122,
    123,
    124,
    134,
]
# Three matching tiles along the starter portrait border or across the
# counter in the shop. Each mark feeds one slow MT4 cell via the encoder.
CUES = (((0, 10, 20), 102), ((4, 5, 6), 62))
BIAS = len(COLUMNS)
GATE = 110
OUT = 112


def examples():
    xs = []
    for p in sorted((ROOT / "examples").glob("*.bin")):
        rows = np.fromfile(p, np.uint8).reshape(-1, 139)
        # Use only screens and the action target. A latched indicator is exactly
        # the nonzero state of the corresponding MT4 cell (see export below).
        flags = np.stack([np.all(rows[:, c] == tile, axis=1) for c, tile in CUES], 1)
        active = np.maximum.accumulate(flags, axis=0)
        xs.append(np.column_stack((rows[:, COLUMNS], flags, active, rows[:, 138])))
    data, counts = np.unique(np.vstack(xs), axis=0, return_counts=True)
    group = data[:, -3:-1].sum(1)
    for e in range(3):
        ids = group == e
        # Cap repeated dialogue frames and oversample menu and cursor decisions.
        w = np.minimum(counts[ids], 100).astype(float) ** 0.7
        w *= np.take([1, 0.55, 3, 2, 1, 1, 1, 1], data[ids, -1])
        w[data[ids, 0] == 124] *= 2
        print(e, len(w), np.bincount(data[ids, -1], weights=w).astype(int))
        yield (
            torch.tensor(data[ids], dtype=torch.long),
            torch.tensor(w / w.sum(), dtype=torch.float32).cumsum(0),
        )


def ste(x, q):
    return x + (q - x).detach()


def rounded(x):
    return ste(x, x.sign() * (x.abs() + 0.5).floor())


def ternary(x, hard):
    w = x.clamp(-1, 1)
    return rounded(w) if hard else w


def norm(x):
    rms = (x.square().mean(-1, keepdim=True) + 1).sqrt()
    return rounded(x * 127 / (8 * ste(rms, rms.floor()))).clamp(-127, 127)


class Actor(nn.Module):
    def __init__(self):
        super().__init__()
        d, f, e = CFG.d_model, CFG.d_ff, CFG.n_experts
        self.embedding = nn.Parameter(torch.randn(8, 256) * 0.4)
        self.up = nn.Parameter(torch.randn(e, f, d) * 0.33)
        self.down = nn.Parameter(torch.randn(e, 7, f) * 0.4)
        self.groups = torch.tensor(EMBED_GROUPS)[COLUMNS]
        self.lut = torch.tensor(GELU_LUT, dtype=torch.float32)
        self.scale = nn.Parameter(torch.full((e, 7), 0.115))
        self.uscale = nn.Parameter(torch.full((e, f), 0.18))

    def embed(self):
        table = rounded(self.embedding.clamp(-1, 1) * 55)
        table[0, 102] = -127
        table[0, 62] = 127
        table[5:] = 127
        return table

    def project(self, x, w, s, hard):
        return rounded(
            (x @ ternary(w, hard).T) * (rounded(s.clamp(0.01, 1) * 256) / 256)
        ).clamp(-127, 127)

    def forward(self, data, e, hard):
        x = self.embed()[self.groups, data[:, :BIAS]]
        x = torch.cat(
            (
                x,
                x.new_full((len(x), 1), 127),
                (data[:, BIAS : BIAS + 2] - 1) * 127,
                data[:, BIAS + 2 : BIAS + 4] * 127,
                x.new_zeros((len(x), 8)),
            ),
            dim=1,
        )
        up = self.project(norm(x), self.up[e], self.uscale[e], hard)
        h = ste(
            F.gelu(up * 8 / 127, approximate="tanh") * (127 / 8), self.lut[up.long()]
        )
        y = self.project(h, self.down[e], self.scale[e], hard)
        return norm(torch.cat((x[:, : OUT + 1], y), 1))[:, OUT:]

    def export(self):
        t = {
            name: np.zeros(s, "<u2" if name.endswith("_scale") else "i1")
            for name, s in tensor_shapes(CFG).items()
        }
        t["embed"][:] = self.embed().detach().numpy()
        t["enc"][np.arange(BIAS), COLUMNS] = 1
        t["enc"][BIAS, 136] = 1
        t["enc_scale"][: BIAS + 1] = 256
        for i, (cols, _) in enumerate(CUES):
            # -127 unless every marker agrees, then zero. RMS maps the
            # two opposite constants to exact negatives at every scale.
            t["enc"][BIAS + 1 + i, list(cols)] = (-1, 1)[i]
            t["enc"][BIAS + 1 + i, 135:138] = -1
            t["enc_scale"][BIAS + 1 + i] = 512
            cell = CFG.d_model - 2 + i
            t["state_in"][cell, [BIAS, BIAS + 1 + i]] = 1
            t["state_in_scale"][cell] = 256
            # The slowest decay, round(240*8/256), retains eight indefinitely.
            t["state_out"][GATE + i, cell] = 1
            t["state_out_scale"][GATE + i] = 4096
            t["router"][0, i + 1, GATE : GATE + 1 + i] = 1
        t["up"][0] = ternary(self.up, True).detach().numpy()
        t["down"][0, :, OUT + 1 :] = ternary(self.down, True).detach().numpy()
        t["up_scale"][0] = rounded(self.uscale.clamp(0.01, 1) * 256).detach().numpy()
        t["down_scale"][0, :, OUT + 1 :] = (
            rounded(self.scale.clamp(0.01, 1) * 256).detach().numpy()
        )
        t["head"][np.arange(8), np.arange(OUT, OUT + 8)] = 1
        save_checkpoint(ROOT / "checkpoint", CFG, t)
        print(
            "active nonzeros",
            np.count_nonzero(t["up"], axis=(2, 3))
            + np.count_nonzero(t["down"], axis=(2, 3)),
        )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--iterations", type=int, default=3200)
    p.add_argument("--seed", type=int, default=4401)
    p.add_argument("--batch", type=int, default=256)
    a = p.parse_args()
    torch.set_num_threads(1)
    torch.manual_seed(a.seed)
    data = list(examples())
    model = Actor()
    opt = torch.optim.AdamW(model.parameters(), lr=0.009)
    for step in range(a.iterations):
        opt.zero_grad()
        hard = step >= a.iterations * 0.32
        if step >= a.iterations * 0.85:
            opt.param_groups[0]["lr"] = 0.0015
        losses = []
        for e, (rows, cdf) in enumerate(data):
            samples = rows[
                torch.searchsorted(cdf, torch.rand(a.batch)).clamp_max(len(rows) - 1)
            ]
            logits = model(samples, e, hard)
            losses.append(F.cross_entropy(logits * 0.21, samples[:, -1]))
        loss = torch.stack(losses).sum()
        loss.backward()
        opt.step()
        with torch.no_grad():
            model.uscale.clamp_(0.025, 0.5)
            model.scale.clamp_(0.02, 0.5)
            for w in (model.up, model.down):
                w.clamp_(-1, 1)
            if step % 400 == 0 or step == a.iterations - 1:
                for e, (rows, cdf) in enumerate(data):
                    q = model(rows, e, True)
                    err = q.argmax(1) != rows[:, -1]
                    mass = (cdf.diff(prepend=cdf.new_zeros(1)) * err).sum()
                    print(
                        step,
                        e,
                        round(float(loss), 4),
                        int(err.sum()),
                        round(float(mass), 5),
                        np.round(float((model.up[e].abs() >= 0.5).float().mean()), 3),
                        flush=True,
                    )
    model.export()


if __name__ == "__main__":
    main()
