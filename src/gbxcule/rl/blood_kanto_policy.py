"""Learn local exploration from the actor's own experience."""

from __future__ import annotations

import torch
from torch import Tensor, nn
from torch.nn import functional as F


class Scout(nn.Module):
    """Noisy actor with a separate option for battle. The sampled output
    biases are held for a short rollout to induce temporally correlated search.
    """

    def __init__(self):
        super().__init__()
        self.stage = nn.Embedding(64, 8)
        self.move = nn.Embedding(256, 4)
        self.trunk = nn.Sequential(
            nn.Linear(8 + 16 + 8 + 5 + 8 + 6 + 4 + 4, 96),
            nn.SiLU(),
            nn.Linear(96, 64),
            nn.SiLU(),
        )
        self.head = nn.Linear(64, 16)

    def forward(self, s: Tensor):
        x = torch.cat(
            (
                self.stage(s[:, 48].long()),
                self.move(s[:, 72:76].long()).flatten(1),
                s[:, 16:24],
                s[:, 33:38],
                s[:, 38:46],
                s[:, 57:63] / 100,
                s[:, 66:70] / 16,
                s[:, 76:80] / 40,
            ),
            1,
        )
        logits = self.head(self.trunk(x)).reshape(-1, 2, 8)
        return torch.where(s[:, 3:4].bool(), logits[:, 1], logits[:, 0])

    def learn(self, opt, s, a, w):
        loss = (
            F.cross_entropy(self(s), a.long(), reduction="none") * w
        ).sum() / w.sum().clamp_min(1)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()

    def pretrain(self, obs: Tensor, actions: Tensor):
        # Clone successful motor behavior across stages. Reweight actions
        # that led to movement, leaving interaction examples in the data.
        opt = torch.optim.AdamW(self.parameters(), lr=0.008, fused=True)
        s = obs[:-1].flatten(0, 1)
        a = actions.flatten()
        w = 1 + 2 * obs[1:, :, 37].flatten()
        for _ in range(250):
            i = torch.randint(len(s), (2048,), device="cuda")
            batch = s[i]
            batch[:, 48] = torch.randint(64, (len(i),), device="cuda")
            self.learn(opt, batch, a[i], w[i])


class Student(nn.Module):
    """Recurrent neural classifier for partial observations.

    A fixed, fading recurrent layer mixes the observation history. The trained
    readout also sees the current observation directly. No step, RNG, reward,
    emulation counters, action tape or archive input.
    """

    sign: Tensor
    offset: Tensor

    def __init__(self):
        super().__init__()
        self.categories = nn.Embedding(12 * 256, 32)
        self.encoder = nn.Linear(12 * 32 + 48, 512)
        self.encoder.requires_grad_(False)
        self.categories.requires_grad_(False)
        self.register_buffer("sign", torch.randn(512).sign())
        self.readout = nn.Sequential(
            nn.Linear(1024, 512),
            nn.SiLU(),
            nn.Linear(512, 256),
            nn.SiLU(),
            nn.Linear(256, 8),
        )
        self.register_buffer("offset", torch.arange(12) * 256)

    def encode(self, s):
        # Location, stage, facing, previous input, menu and battle context.
        categories = torch.cat(
            (
                (s[:, :3] * 255).round(),
                s[:, 48:49],
                s[:, 32:33],
                (s[:, 12:13] * 7).round(),
                s[:, 66:69],
                s[:, 56:57],
                s[:, 143:144],
                s[:, 147:148],
            ),
            1,
        )
        raw = torch.cat(
            (
                s[:, 3:11],
                s[:, 16:24],
                s[:, 33:42],
                s[:, 57:63] / 50,
                s[:, 72:76] / 100,
                s[:, 76:80] / 40,
                s[:, 144:147] / 50,
                s[:, 153:156] / 50,
                s[:, 156:157],
                s[:, 157:158] / 100,
                s[:, 131:132],
            ),
            1,
        )
        return self.encoder(
            torch.cat(
                (self.categories(categories.long() + self.offset).flatten(1), raw), 1
            )
        ).tanh()

    def memory(self, x, h):
        return 0.975 * torch.roll(h, 1, 1) * self.sign + 0.24 * x

    def forward(self, s, h):
        x = self.encode(s)
        h = self.memory(x, h)
        return self.readout(torch.cat((x, h), 1)), h
