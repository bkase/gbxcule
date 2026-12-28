"""Small hard-ternary Top-1 student trained on live recovery corrections."""

import argparse

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from .replay import OUT

EXPERTS, WIDTH, HIDDEN = 16, 32, 32


def hard(w):
    return w.sign() * (w.abs() >= 0.25)


def classify(x, route, up, down):
    """Integer reference. Only the selected expert's rows are touched."""
    h = np.matmul(x.astype(np.int16)[:, None], up[route]).clip(0, 127)
    return np.matmul(h, down[route])[:, 0].argmax(1).astype(np.uint8)


class Experts(nn.Module):
    def __init__(self):
        super().__init__()
        self.up = nn.Parameter(
            torch.empty(EXPERTS, WIDTH, HIDDEN).uniform_(-0.45, 0.45)
        )
        self.down = nn.Parameter(torch.empty(EXPERTS, HIDDEN, 8).uniform_(-0.45, 0.45))

    def forward(self, x, route, *, quantized=True):
        def weight(w):
            q = w + (hard(w) - w).detach() if quantized else w
            return q[route]

        h = torch.bmm(x[:, None, :], weight(self.up)).clamp(0, 127)
        return torch.bmm(h, weight(self.down))[:, 0]


def fit(paths, name, steps=1200):
    torch.manual_seed(905)
    torch.set_num_threads(3)
    samples = np.concatenate([np.load(OUT / f"{p}.npy") for p in paths])
    # Aggregate each (input, route, label) with sublinear weighting.
    unique, count = np.unique(samples, axis=0, return_counts=True)
    x = torch.tensor(unique[:, :WIDTH], dtype=torch.float32)
    routes, labels = torch.tensor(unique[:, WIDTH:], dtype=torch.long).T
    model = Experts()
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.016, weight_decay=0.03)
    ids = torch.multinomial(
        torch.from_numpy(np.sqrt(count)), steps * 512, replacement=True
    )
    best = -1.0
    for i, j in enumerate(ids.view(-1, 512)):
        logits = model(x[j], routes[j], quantized=i >= steps * 2 // 5)
        loss = F.cross_entropy(logits / 2, labels[j])
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        with torch.no_grad():
            for w in model.parameters():
                w.clamp_(-1, 1)
            if i % 50 == 49 or i == steps - 1:
                up, down = (hard(w).to(torch.int8).numpy() for w in model.parameters())
                y = classify(unique[:, :WIDTH], unique[:, WIDTH], up, down)
                correct = y == unique[:, WIDTH + 1]
                score = float(count[correct].sum() / count.sum())
                if score > best:
                    best = score
                    np.savez(OUT / f"{name}.npz", up=up, down=down)
                print(i, round(score, 5), round(correct.mean(), 5), flush=True)
    print("samples", len(samples), "unique", len(unique), "best", best)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("sources", nargs="+")
    parser.add_argument("--name", default="nav")
    args = parser.parse_args()
    fit(args.sources, args.name)
