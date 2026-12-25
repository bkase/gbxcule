"""CPU hard-QAT update on observed post-ticket departures and menu stalls."""

import time

import numpy as np
import torch
from torch.nn import functional as F

from gbxcule.rl.haunted_spec import load_checkpoint, save_checkpoint
from tools.haunted_wave1.critic import location, modal

from . import ROOT, log
from .bridge import features
from .model import N, policy
from .train import Student


def student(checkpoint, stage):
    actor = Student()
    weights = torch.load(
        ROOT / f"{checkpoint}.pt", map_location="cpu", weights_only=True
    )
    actor.load_state_dict(weights)
    # Keep every other expert bit exact.
    for p in actor.parameters():
        p.data = p.data[stage : stage + 1].clone()
    actor.mask = actor.mask[stage : stage + 1]
    return actor


def calibrate(name, updates, boarding=0.0):
    cfg, t = load_checkpoint(ROOT / "portt")
    actor = student("portt", 10)
    x, s, a, _ = np.load(ROOT / "hist.npz").values()
    k = location(s)
    successful = (a >= 4) & (s[:-1, 4] == 0) & ~modal(x[:-1]) & (k[:-1] != k[1:])
    out = [np.load(ROOT / "port.npz")["d10"]]

    def add(obs, y, mass):
        z = features(t, obs, 10, -1)
        out.append(
            np.column_stack((z, np.eye(8)[y], np.full(len(y), mass / len(y)))).astype(
                "f4"
            )
        )

    # Successful movements after emerging from the house, before the next
    # route transition and after crossing the border. No coordinates in X.
    for i, j, w in (
        (22220, 22498, 0.28),
        (22498, 22613, 0.12),
        (22613, 24117, 0.09),
        (24427, 24606, 0.055),
    ):
        ids = i + np.flatnonzero(successful[i:j])
        add(x[ids], a[ids], w)
    if boarding:
        # The original critic terminates on boarding. Retain successes
        # after that boundary, up to the next deck transition.
        ids = 24606 + np.flatnonzero(successful[24606:24651])
        add(x[ids], a[ids], boarding)
    # In Blood the Rocket battle opened a bag and selection cycled for
    # thousands of steps. Learn the ordinary cancel response for that box.
    failed = np.load(ROOT / "harborB_hold18.npy")
    screens = np.unique(failed[-1500:, 8:146].astype("u1"), axis=0)
    add(screens, np.full(len(screens), 2), 0.014)
    fit(
        name,
        actor,
        cfg,
        t,
        np.vstack(out),
        updates,
        10,
        data="port",
        base="portt",
        boarding=boarding,
        hypothesis="Extend movement to the next deck"
        if boarding
        else "Reweight successful moves and cancel a stuck bag",
    )


def fit(name, actor, cfg, t, samples, updates, stage, **metadata):
    cdf = samples[:, -1].astype(float).cumsum()
    rng = np.random.default_rng(587)
    ids = np.searchsorted(cdf, rng.random((updates, 384)) * cdf[-1])
    opt = torch.optim.AdamW(actor.parameters(), lr=0.0014)
    start = time.monotonic()
    for i, idx in enumerate(ids):
        batch = torch.from_numpy(samples[idx])
        logits = actor(batch[None, :, :128], True)[0]
        loss = F.cross_entropy(logits * 0.19, batch[:, 128:-1])
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        if i % 250 == 0:
            print(i, loss.item(), flush=True)
        if i + 1 == updates or i + 1 == updates // 2:
            tensors = actor.export(policy())
            for key in ("up", "down", "up_scale", "down_scale"):
                value = tensors[key][0, N - stage - 1]
                bank = t[key][0, stage]
                bank[:] = 0
                bank[tuple(slice(n) for n in value.shape)] = value
            short = f"{name}{i + 1}"
            save_checkpoint(ROOT / short, cfg, t)
            log(
                name=short,
                kind="calibrate",
                **metadata,
                updates=i + 1,
                sps=(i + 1) * 384 / (time.monotonic() - start),
            )


if __name__ == "__main__":
    calibrate("south", 1200)
