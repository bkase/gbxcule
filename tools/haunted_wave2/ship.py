"""Extend the ship specialist with on-policy rooms and live MT4 projections."""

import numpy as np
import torch

from gbxcule.rl.haunted_spec import load_checkpoint
from tools.haunted_wave1.critic import dynamics, location, modal
from tools.haunted_wave1.dagger import compress

from . import ROOT
from .bridge import features
from .data import Graph
from .model import encode, replay_state
from .recover import fit, student


def collect(t, detours, returning=False):
    x, s, a, _ = np.load(ROOT / "hist.npz").values()
    k = location(s)
    successful = (a >= 4) & (s[:-1, 4] == 0) & ~modal(x[:-1]) & (k[:-1] != k[1:])
    # Full MT4 write on the boarding cue can saturate action channel 112.
    # Include that residual in training, and provide an eighth output row.
    out = [np.load(ROOT / "lake.npz")["d11"]]
    out[0][:, -1] *= 0.4

    def add(z, labels, w, weight):
        out.append(
            np.column_stack((z, np.eye(8)[labels], weight * w / w.sum())).astype("f4")
        )

    ids = 24606 + np.flatnonzero(successful[24606:25820])
    states = replay_state(t, ids + 1).astype(int)
    write = states @ t["state_out"].T * t["state_out_scale"]
    y = np.sign(write) * ((np.abs(write) + 128) // 256)
    z = (encode(t, x[ids]) + y.clip(-127, 127)).clip(-127, 127)
    add(z, a[ids], np.ones(len(ids)), 0.6)
    for sign in (1, -1):
        alt = z.copy()
        alt[:, 105] = sign * 42
        add(alt, a[ids], np.ones(len(ids)), 0.14)
    # Only edges confirmed in the forward story phase can cross maps.
    edges = [dynamics(s[24606:25882], a[24606:25881])]
    rooms = []
    for path in detours:
        r = np.load(ROOT / f"{path}.npy")
        r = r[np.flatnonzero(r[:, 7] == 11)[0] :]
        st = np.zeros((len(r), 5))
        st[:, :3] = r[:, 1:4] / 255
        st[:, 4] = r[:, 4]
        moves = dynamics(st, r[:-1, 6])
        edges.append(moves[moves[:, 0] >> 16 == moves[:, 2] >> 16])
        obs = r[:, 8:146].astype("u1")
        keep = (st[:, 4] == 0) & ~modal(obs)
        rooms.append((obs[keep], location(st)[keep]))
    target = k[25820]
    route = Graph(np.vstack(edges), {}).actions(target)
    for obs, loc in rooms:
        labels = np.array([route.get(i, 0) for i in loc])
        idx = np.flatnonzero(labels)
        if not len(idx):
            continue
        views, actions, weights = compress((obs[idx], labels[idx], np.ones(len(idx))))
        for sign in (-1, 1):
            f = features(t, views, 11, sign)
            f[:, 112] = encode(t, views)[:, 112]
            add(f, actions, weights**0.2, 0.14 / len(rooms))
    if returning:
        for rows in out[1:]:
            rows[:, 105] = -np.abs(rows[:, 105])
    return np.vstack(out)


def train(name, base, updates, detours, inventory=(), returning=False, repair=None):
    cfg, t = load_checkpoint(ROOT / base)
    prompt = None
    if returning:
        from .depart import fit_prompt

        prompt = fit_prompt(t)
    data = collect(t, detours, returning)
    if returning:
        from .depart import direction

        data = np.vstack((data, direction(t)))
    if inventory:
        from .inventory import teach

        data = np.vstack((data, teach(t, inventory)))
    if repair:
        from .depart import dismiss

        data = np.vstack((data, dismiss(t, repair)))
    actor = student("laket", 11)
    actor.down.data = torch.cat(
        (torch.zeros_like(actor.down[:, :1]), actor.down.data), 1
    )
    actor.ds.data = torch.cat(
        (torch.full_like(actor.ds[:, :1], 0.24), actor.ds.data), 1
    )
    fit(
        name,
        actor,
        cfg,
        t,
        data,
        updates,
        11,
        base=base,
        detours=detours,
        rows=len(data),
        inventory=inventory,
        prompt=prompt,
        repair=repair,
        hypothesis="Dismiss repeated confirmation screens after a successful teach"
        if repair
        else "Share a prompt latch between nursing and the return route"
        if returning
        else "Learn the bag, cursor and move selection after the captain"
        if inventory
        else (
            "Train all eight action residuals on exact boarding states "
            "and correct on-policy detours"
        ),
    )


if __name__ == "__main__":
    train("cabin", "deck1400", 3200, ["deckP_hold22", "deckB_hold18"])
