"""A C.1 goal-conditioned, off-path return and forward-progress benchmark."""

import argparse
import json
from contextlib import nullcontext

import numpy as np
import torch

from gbxcule.rl.blood_kanto_env import cpu_phase

from .forks import archive, machines, read_screen, restore
from .host import Host
from .navnet import classify
from .replay import OUT
from .screen import observe, ppu

LOCATION = [0x135E, 0x1362, 0x1361]


def anchors():
    """Select straight walking segments. Only the sampler and scorer see WRAM."""
    w = archive("ram")[:, 8192:16384]
    movement = np.diff(w[:, LOCATION].astype(np.int16), axis=0)
    t = np.arange(1, len(w) - 3)
    walk = (movement[t, 0] == 0) & (np.abs(movement[t, 1:]).sum(1) == 1)
    for shift in (-1, 1, 2):
        walk &= (movement[t] == movement[t + shift]).all(1)
    ids = t[walk]
    rng = np.random.default_rng(9207)
    # Split by 8-decision blocks, sample one anchor from each selected block.
    parts = []
    for badge in range(9):
        sample = rng.permutation(ids[w[ids, 0x1356] == (1 << badge) - 1])
        _, first = np.unique(sample // 8, return_index=True)
        parts.append(rng.permutation(sample[first])[:48])
    return np.stack(parts)


def scroll(ppu_regs):
    return ppu_regs[:, [3, 2]]


def onehot(x, n):
    return x[:, None] == np.arange(n)


class Latch:
    """Keep the entry heading and a scroll-relative target through any hijack."""

    def __init__(self, before, current):
        movement = (current - before).view(np.int8)
        sy = movement[:, 1]
        self.heading = np.where(
            abs(sy) > abs(movement[:, 0]),
            np.where(sy > 0, 1, 0),
            np.where(movement[:, 0] > 0, 3, 2),
        )
        self.goal = (
            current + 48 * np.array([[0, -1], [0, 1], [-1, 0], [1, 0]])[self.heading]
        ).astype(np.uint8)
        self.old = current
        self.bump = np.zeros(len(current), np.int16)

    def encode(self, screen, previous, released):
        current = scroll(screen.registers)
        diff = (self.goal - current).view(np.int8).astype(np.int16)
        dx, dy = ((diff + 8) // 16).T
        x = observe(screen, previous, released, version="compact")
        # In navigation an unexpected battle can be an interruption.
        # On FIGHT/PKMN/ITEM/RUN, move toward RUN and confirm.
        cursor = x[:, 101:105] == 237
        self.fighting = (x[:, 105] == 133) & (x[:, 106] == 136) & cursor.any(1)
        self.flee = np.take([7, 5, 7, 1], cursor.argmax(1))
        # Cancel a modal window or a bottom text box. Raw maps outside
        # the visible viewport and all game-specific addresses are excluded.
        window = ((screen.registers[:, 0] & 32) != 0) & (screen.registers[:, 10] < 144)
        box = (x[:, 60] == 124) & (x[:, 70] == 124)
        same = (self.old == current).all(1)
        self.bump = np.where(same & (previous >= 4) & ~released, self.bump + 1, 0)
        self.old = current
        blocked = self.bump >= 2
        modal = window | box
        quadrant = np.where(
            modal, 3, np.where(blocked, 2, np.where((dx != 0) & (dy != 0), 1, 0))
        )
        route = self.heading * 4 + quadrant
        # 6 signs, 8 previous buttons, 4 headings, 6 magnitude bins,
        # 8 flags. The integer model has 32 inputs, all zero or one.
        features = np.column_stack(
            (
                onehot(np.sign(dx) + 1, 3),
                onehot(np.sign(dy) + 1, 3),
                onehot(previous, 8),
                onehot(self.heading, 4),
                abs(dx[:, None]) > np.arange(1, 4),
                abs(dy[:, None]) > np.arange(1, 4),
                same,
                blocked,
                window,
                box,
                self.bump >= 4,
                self.bump % 2,
                np.full(len(dx), released),
                np.ones(len(dx)),
            )
        ).astype(np.int8)
        # Local solver labels. Correct transverse deviation before continuing
        # down the original corridor. If that step is blocked, swap axes.
        across = np.where(dx > 0, 7, 6)
        along = np.where(dy > 0, 5, 4)
        use_x = (dy == 0) | ((dx != 0) & (self.heading < 2))
        use_x ^= blocked & (dx != 0) & (dy != 0)
        target = np.where(use_x, across, along)
        target[(dx == 0) & (dy == 0)] = 0
        target[modal | (self.bump >= 4)] = 2
        return features, route, target


def sabotage(rng, n, length):
    a = rng.integers(4, 8, size=(length, n), dtype=np.uint8)
    # Four paired treatments. A menu press is an attempt. Its effect depends
    # on the current live game and on the sticky channel.
    a[:, 1::4] = np.repeat(a[: (length + 3) // 4, 1::4], 4, axis=0)[:length]
    a[:, 2::4] = rng.integers(1, 8, size=(length, n // 4))
    a[:3, 2::4] = np.array([3, 1, 1])[:, None]
    a[:, 3::4] = rng.choice([1, 2, 3, 4, 5], size=(length, n // 4))
    a[0, 3::4] = 3
    return a


def summarize(ids, hit, returned, off, changed, battle, late, usage):
    def by_class(z):
        return z.reshape(-1, 4).sum(0).tolist()

    return dict(
        episodes=len(ids),
        success=int(hit.sum()),
        by_class=by_class(hit),
        by_badges=hit.reshape(9, -1).sum(1).tolist(),
        active_routes=usage.tolist(),
        displaced=int(off.sum()),
        recovered_displaced=int((hit & off).sum()),
        map_changes=int(changed.sum()),
        recovered_changes=int((hit & changed).sum()),
        battles=int(battle.sum()),
        recovered_battles=int((hit & battle).sum()),
        already_there=int(late.sum()),
        new_progress=int((hit & ~late).sum()),
        returned=int((returned & off).sum()),
        return_and_advance=int((returned & off & hit).sum()),
    )


def main(pause=None):
    cpu = pause is None
    phase = nullcontext if cpu else cpu_phase
    parser = argparse.ArgumentParser()
    parser.add_argument("nav")
    parser.add_argument("mode", choices=["solve", "aggregate", "evaluate", "escape"])
    parser.add_argument("--burst", type=int, default=12)
    parser.add_argument("--trials", type=int, default=8)
    args = parser.parse_args()
    assert args.trials % 4 == 0
    test = args.mode in ("evaluate", "escape")
    with phase():
        split = anchors()
        source = split[:, 24:] if test else split[:, :24]
        selected = source.ravel().repeat(args.trials)
        width = len(selected)
        policies = ["blind", "solver", "bc", "nav"] if test else [args.mode]
        if args.mode == "escape":
            policies = ["nav", "escape"]
        ids = np.tile(selected, len(policies))
        n = len(ids)
        ram = archive("ram")
        original = ram[ids, 8192:16384][:, LOCATION]
        goal = ram[ids + 3, 8192:16384][:, LOCATION]
        # Initialize only from two actual PPU readings made before takeover.
        latch = Latch(
            scroll(ppu(ram[ids - 1]).registers), scroll(ppu(ram[ids]).registers)
        )
        previous = archive("actions")[ids - 1]
        weights = {}
        for name in ("bc", "nav"):
            if test or (args.mode == "aggregate" and name == "bc"):
                saved = np.load(OUT / f"{name}.npz")
                weights[name] = (saved["up"], saved["down"])
        rng = np.random.default_rng(
            dict(solve=273, aggregate=274, evaluate=928, escape=928)[args.mode]
        )
        attacks = sabotage(rng, width, args.burst)
    if pause is None:
        host = Host(ids)
        env = None
    else:
        pause(reset=True)
        env = machines(n)
        pause()
        restore(env, ids)
        pause()
        host = None
    hit = np.zeros(n, bool)
    returned = hit.copy()
    changed = hit.copy()
    battle = hit.copy()
    off = hit.copy()
    late = hit.copy()
    examples = []
    usage = np.zeros((len(policies), 16), int)
    horizon = 96 if args.mode == "escape" else 32
    for t in range(args.burst + horizon):
        if t < args.burst:
            action = np.tile(attacks[t], len(policies))
        else:
            features, route, target = latch.encode(
                host.screen() if host is not None else read_screen(env),
                previous,
                np.bool_(t == args.burst),
            )
            if not test:
                examples.append(
                    np.column_stack((features, route, target)).astype(np.int8)
                )
            action = target.copy()
            for i, name in enumerate(policies):
                ix = slice(i * width, (i + 1) * width)
                usage[i] += np.bincount(route[ix][~hit[ix]], minlength=16)
                if name == "blind":
                    action[ix] = latch.heading[ix] + 4
                if name in ("bc", "nav", "aggregate", "escape"):
                    weights_key = "bc" if name == "aggregate" else name
                    if name == "escape":
                        weights_key = "nav"
                    action[ix] = classify(
                        features[ix], route[ix], *weights[weights_key]
                    )
                    if name == "escape":
                        action[ix] = np.where(
                            latch.fighting[ix], latch.flee[ix], action[ix]
                        )
        sticky = np.tile(rng.random(width) < 0.15, len(policies))
        previous = np.where(sticky, previous, action).astype(np.uint8)
        # The outcome predicates cannot affect a later model input or reset.
        cols = LOCATION + [0x1057]
        if host is not None:
            host.step(previous)
            score = host.score(cols)
        else:
            assert env is not None and pause is not None
            env._emulate(torch.from_numpy(previous).cuda())
            score = env.wram[:, cols].cpu().numpy()
            if env.live.trapped.item():
                raise RuntimeError("emulator trap")
            pause(check=True)
        loc = score[:, :3]
        if t < args.burst:
            changed |= loc[:, 0] != original[:, 0]
            battle |= score[:, 3] != 0
        if t == args.burst - 1:
            off = (loc != original).any(1)
            late = (loc == goal).all(1)
        if t >= args.burst:
            returned |= (loc == original).all(1) & (score[:, 3] == 0) & ~hit
            hit |= (loc == goal).all(1) & (score[:, 3] == 0)
    with phase():
        if not test:
            np.save(OUT / f"{args.mode}.npy", np.concatenate(examples))
        results = {}
        for i, name in enumerate(policies):
            ix = slice(i * width, (i + 1) * width)
            results[name] = summarize(
                ids[ix],
                hit[ix],
                returned[ix],
                off[ix],
                changed[ix],
                battle[ix],
                late[ix],
                usage[i],
            )
            print(name, results[name], flush=True)
        (OUT / f"{args.mode}_{args.burst}.json").write_text(
            json.dumps(results, indent=2) + "\n"
        )
    if pause is not None:
        pause(reset=True)


if __name__ == "__main__":
    main()
