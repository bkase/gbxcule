"""Discover the two PP features and distill move switching into late memory."""

import argparse

import numpy as np
import torch
from torch.nn.functional import cross_entropy

from . import ROOT
from .gpu import experiment
from .model import Experts


def fit_feature(x, labels, keep):
    # Select the categorical column minimizing empirical 0-1 error.
    scores = []
    for col in x.T:
        hist = np.zeros((256, 10))
        np.add.at(hist, (col, labels), 1)
        scores.append(hist.max(1).sum())
    i = int(np.argmax(scores))
    # Factorized codebook. Infer zero units from non-empty multiples of ten
    # and zero tens from the non-empty single digits. No empty boxes needed.
    vocab = [
        np.bincount(x[keep & (labels == d), i]).argmax() for d in np.unique(labels)
    ]
    return i, np.array(vocab)


def specialize(args):
    w = dict(np.load(ROOT / f"{args.base}.npz"))
    runs = [np.load(ROOT / f"{n}.npy") for n in args.traces]
    r = np.vstack([r[r[:, 7] == 12] for r in runs])
    x = r[:, 8:121].astype("u1")
    remaining = r[:, 149] & 63
    keep = remaining > 0
    x, remaining = x[keep], remaining[keep]
    cols = []
    glyphs = []
    for digit in (remaining % 10, remaining // 10):
        i, vocab = fit_feature(x, digit, remaining > 0)
        cols.append(i)
        glyphs.append(vocab)
    # Product quantization with shared background. Only the two learned
    # coordinates vary between patterns. The grid is learned independently
    # of the four held-out examples and their hard negatives.
    center = np.array([np.bincount(c).argmax() for c in x.T], dtype="u1")
    rows = len(w["keys"][0])
    value = (np.arange(rows) + 1) % (len(glyphs[0]) * len(glyphs[1]))
    patterns = np.repeat(center[None], rows, axis=0)
    patterns[:, cols[0]] = glyphs[0][value % 10]
    patterns[:, cols[1]] = glyphs[1][value // 10]
    features = np.r_[cols, np.setdiff1d(np.arange(len(center)), cols)][
        : w["cols"].shape[1]
    ]
    extra = dict(
        coarse=center[w["coarse_cols"]],
        cols=features.astype("i4"),
        context=w["context"][-1],
        keys=patterns[:, features],
    )
    torch.default_generator.manual_seed(args.seed)
    net = Experts(1, rows)
    opt = torch.optim.Adam(net.parameters(), lr=0.025)
    with experiment(
        args.name, "Learn late move switching with zero PP held out of calibration"
    ) as (lease, result):
        result.update(config=vars(args), samples=len(x), columns=cols)
        with lease.slice():
            net.cuda()
            labels = torch.tensor(np.where(value == 0, 5, 1), device="cuda")
            h = torch.zeros_like(net.gate)
        start = lease.total
        i = 0
        while i < args.updates:
            with lease.slice():
                while i < args.updates:
                    y, _ = net(h)
                    loss = cross_entropy(y[0] * 0.17, labels)
                    opt.zero_grad(set_to_none=True)
                    loss.backward()
                    opt.step()
                    i += 1
                    if i % 8 == 0 and lease.due():
                        break
        result.update(sps=rows * i / (lease.total - start))
        with lease.slice():
            export = net.export()
        for k, v in export.items():
            extra[k] = v[0]
        for k, new in extra.items():
            if args.replace:
                w[k][-1] = new
            else:
                w[k] = np.concatenate([w[k], new[None]])
        np.savez_compressed(ROOT / f"{args.name}.npz", **w)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("name")
    p.add_argument("--base", default="east4")
    p.add_argument("--traces", nargs="+", default=["thunderP_hold22", "escapeB_hold18"])
    p.add_argument("--replace", action="store_true")
    p.add_argument("--seed", type=int, default=252)
    p.add_argument("--updates", type=int, default=240)
    specialize(p.parse_args())
