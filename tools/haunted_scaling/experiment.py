"""Matched-seed sticky-action battle recovery on live GB10 machine branches."""

import argparse
import json

import numpy as np
import torch

from gbxcule.rl.blood_kanto_env import cpu_phase

from .battle import Memory, Tactics
from .forks import archive, machines, read_screen, restore
from .replay import OUT
from .screen import observe

STARTS = [
    4585,
    13017,
    28708,
    39930,
    54301,
    70367,
    77122,
    80166,
    86693,
    87061,
    87494,
    88648,
    89605,
    91024,
]
LATE = [
    5101,
    13107,
    28915,
    40087,
    54584,
    70665,
    77278,
    80519,
    86886,
    87203,
    88133,
    89190,
    90871,
]
NAMES = (
    "Brock",
    "Misty",
    "Surge",
    "Erika",
    "Koga",
    "Sabrina",
    "Blaine",
    "Giovanni",
    "Lorelei",
    "Bruno",
    "Agatha",
    "Lance",
    "Champion",
    "Ceremony",
)
EVENTS = [2273, 2281, 2289, 2297, 2305]


def awarded(w, stage):
    # Training/evaluation only. Never change what a live actor sees.
    bits = np.column_stack(
        [w[:, 0x1356] & (1 << b) for b in range(8)]
        + [w[:, 0x1747 + bit // 8] & (1 << (bit % 8)) for bit in EVENTS]
        + [w[:, 0x15A2]]
    )
    return bits[np.arange(len(w)), stage] != 0


def hijack(rng, n, length):
    # Each column is one human controller. All use real emulator actions.
    acts = rng.integers(1, 8, size=(length, n), dtype=np.uint8)
    acts[:, 1::4] = rng.choice([1, 2, 3], size=acts[:, 1::4].shape)
    acts[:, 2::4] = rng.choice([4, 5, 6, 7], size=acts[:, 2::4].shape)
    acts[:3, 3::4] = np.array([5, 1, 1])[:, None]
    return acts


def rollout(env, model, pause, *, seed, trials, horizon, train, interval=216):
    modes = ["train"] if train else ["dagger", "clean", "always_a"]
    anchors = STARTS + LATE
    width = trials * len(anchors)
    n = width * len(modes)
    idx = np.tile(np.repeat(anchors, trials), len(modes))
    stage = np.tile(
        np.repeat(np.arange(len(anchors)) % len(STARTS), trials), len(modes)
    )
    restore(env, idx)
    pause()
    rng = np.random.default_rng(seed)
    last = archive("actions")[idx - 1]
    mem = Memory(n)
    won = np.zeros(n, bool)
    hall = np.zeros(n, bool)
    first = np.full(n, -1)
    used = np.zeros((n, 16), np.int32)
    new = np.zeros(n, bool)
    candidates = []
    length = 12
    burst = None
    clean = model.weights.copy()
    if not train:
        data = np.load(OUT / "battle.npz")
        model.counts[:] = data["counts"]
        model.weights[:] = data["weights"]
    for t in range(horizon):
        if t % interval == 0:
            burst = np.tile(hijack(rng, width, length), (1, len(modes)))
        control = t % interval < length
        screen = observe(
            read_screen(env), last, int(t % interval == length), version="compact"
        )
        ex = model.encode(screen, mem)
        if control:
            assert burst is not None
            chosen = burst[t % interval]
        else:
            chosen = model.act(ex)
            if train:
                candidates.append(np.stack(ex))
                chosen = np.where(rng.random(n) < 0.5, ex.teacher, chosen)
            else:
                mid = slice(width, width * 2)
                chosen[mid] = clean[ex.route[mid], ex.cell[mid]].argmax(1)
                chosen[width * 2 :] = 1
            active = ~won
            used[np.arange(n)[active], ex.route[active]] += 1
            new |= active & (model.counts[ex.route, ex.cell].sum(1) == 0)
        sticky = np.tile(rng.random(width) < 0.15, len(modes))
        last = np.where(sticky, last, chosen).astype(np.uint8)
        env._emulate(torch.from_numpy(last).cuda())
        if (t + 1) % 8 == 0 or (t + 1) % interval == length or t == horizon - 1:
            w = env.wram.cpu().numpy()
            now = awarded(w, stage)
            hall |= w[:, 0x15A2] != 0
            first[now & ~won] = t + 1
            won |= now
            if env.live.trapped.item():
                raise RuntimeError("emulator trap")
        pause(check=True)
        if (t + 1) % 128 == 0:
            print(modes[0], t + 1, won[:width].reshape(-1, trials).sum(1), flush=True)
    with cpu_phase():
        if train:
            model.update(tuple(np.concatenate(candidates, axis=1)))
            model.save(OUT / "battle.npz")
        for i, mode in enumerate(modes):
            ix = slice(i * width, (i + 1) * width)
            stats = dict(
                seed=seed,
                trials=trials,
                mode=mode,
                horizon=horizon,
                anchors=anchors,
                interval=interval,
                length=length,
                success=won[ix].reshape(-1, trials).sum(1).tolist(),
                hall=hall[ix].reshape(-1, trials).sum(1).tolist(),
                new_cells=new[ix].reshape(-1, trials).sum(1).tolist(),
                per_burst=won[ix].reshape(-1, trials // 4, 4).sum(1).tolist(),
                during_first=((first[ix] > 0) & (first[ix] <= length))
                .reshape(-1, trials)
                .sum(1)
                .tolist(),
                routes=used[ix].reshape(-1, trials, 16).sum(1).tolist(),
            )
            (OUT / f"{mode}.json").write_text(json.dumps(stats, indent=2) + "\n")
            print(mode, stats["success"], flush=True)
    pause(reset=True)


def main(pause):
    parser = argparse.ArgumentParser()
    parser.add_argument("--trials", type=int, default=32)
    parser.add_argument("--horizon", type=int, default=1408)
    parser.add_argument("--train", action="store_true")
    args = parser.parse_args()
    assert args.trials % 4 == 0
    with cpu_phase():
        model = Tactics(archive("obs"), archive("actions"))
        print(
            "codes",
            len(model.codes),
            "clean cells",
            (model.counts.sum(2) > 0).sum(),
            flush=True,
        )
    pause(reset=True)
    env = machines(args.trials * (len(STARTS) + len(LATE)) * (1 if args.train else 3))
    pause()
    rollout(
        env,
        model,
        pause,
        seed=311 if args.train else 8311,
        trials=args.trials,
        horizon=args.horizon,
        train=args.train,
    )
