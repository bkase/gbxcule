"""Stress-test stitching the entire archive by visible transitions, from reset."""

import argparse
import json
from collections import Counter, defaultdict

import numpy as np

from .battle import Memory
from .cascade import Landmark, student
from .experiment import hijack
from .forks import archive
from .host import Host
from .replay import OUT
from .screen import observe


class Field:
    """A frequency classifier on the current and previous distinctive terrain.

    No clock, action sequence, saved progress counter or privileged stage.
    Only a visibly changed grid can advance the private context.
    """

    def __init__(self, observations, actions):
        weights = defaultdict(Counter)
        old = b""
        now = observations[0, :90].tobytes()
        for x, action in zip(observations[1:], actions[:-1], strict=True):
            new = x[:90].tobytes()
            if new != now:
                weights[(old, now)][int(action)] += 1
                weights[(b"", now)][int(action)] += 1
                old, now = now, new
        self.policy = {k: v.most_common(1)[0][0] for k, v in weights.items()}

    def act(self, x, previous, context, stagnant, fallback, explore):
        chosen = fallback.copy()
        for i, row in enumerate(x):
            old, now = context[i]
            new = row[:90].tobytes()
            if now != new:
                old, now = now, new
                context[i] = old, now
                stagnant[i] = 0
            else:
                stagnant[i] += 1
            # Only take over on terrain. Tactical classification handles
            # dialogues, modal windows, parties and battle controls.
            if row[60] == 124 or row[110] == 0:
                continue
            tentative = self.policy.get((old, now), self.policy.get((b"", now)))
            if stagnant[i] > 3:
                chosen[i] = explore[i]
            elif tentative is not None:
                chosen[i] = tentative
            elif previous[i] >= 4:
                chosen[i] = previous[i]
        return chosen


class ParcelLatch:
    """Route policies with a shop landmark and a dialogue landmark."""

    def __init__(self, obs, actions, trials, *, pewter=False, east=False):
        self.phase = np.zeros(trials, np.uint8)
        # Supervised segmentation during training. These are demonstration
        # images, never queried by index during live play.
        self.shop = obs[138, :90]
        self.desk = obs[301, :90]
        self.facing_x = obs[301, 111] >> 3
        self.done = {row[:110].tobytes() for row in obs[430:453]}
        self.policy = {}
        self.return_to = {}
        self.pewter = pewter
        self.east = east
        segments = [(0, 0, 138), (1, 138, 301), (2, 540, 2905)]
        if pewter:
            self.nurse = obs[2419, :90]
            self.healed = {row[:110].tobytes() for row in obs[2441:2461]}
            self.boss = obs[4319, :90]
            segments[-1] = (2, 540, 2419)
            segments += [(3, 2507, 2673), (3, 4300, 4312)]
        if east:
            # The last post-Brock dialogue rows are unique in this part of
            # the training set, even after masking the room behind the text.
            self.award = {row[95:110].tobytes() for row in obs[5645:5679]}
            self.award.difference_update(row[95:110].tobytes() for row in obs[:5624])
            self.cascade = Landmark(obs[12766:12990], actions[12766:12990])
            segments.append((4, 5682, 12990))
        for phase, start, end in segments:
            for j in range(start, end):
                grid = obs[j, :90].reshape(9, 10)
                if obs[j, 60] == 124 or not obs[j, 110]:
                    continue
                # Erase loops by fitting the last successful departure.
                if actions[j] >= 4 and (grid.ravel() != obs[j + 1, :90]).any():
                    self.policy[(phase, grid.tobytes())] = actions[j]
                    # Synthetic detours. Index a central crop after translating
                    # a stored grid. Use the smallest supported correction.
                    for i in range(-2, 3):
                        for k in range(-2, 3):
                            if not i and not k:
                                continue
                            key = phase, grid[2 + i : 7 + i, 2 + k : 8 + k].tobytes()
                            move = (4 if i > 0 else 5) if i else (6 if k > 0 else 7)
                            cost = abs(i) + abs(k)
                            if (
                                key not in self.return_to
                                or cost < self.return_to[key][0]
                            ):
                                self.return_to[key] = (cost, move)

        if east:
            # The visible grid can lag a door input by a decision.
            # Prefer the initial exit direction to the post-warp action.
            for j in range(2507, 2513):
                self.policy[3, obs[j, :90].tobytes()] = 5
            for j in (*range(5682, 5691), 4301, 4300):
                self.policy[4, obs[j, :90].tobytes()] = 5

    def apply(self, screen, x, choices, stagnant):
        self.phase[(x[:, :90] == self.shop).all(1) & (self.phase == 0)] = 1
        received = np.array([row[:110].tobytes() in self.done for row in x])
        self.phase[received & (self.phase == 1)] = 2
        if self.pewter:
            healed = np.array([row[:110].tobytes() in self.healed for row in x])
            self.phase[healed & (self.phase == 2)] = 3
        if self.east:
            award = np.array(
                [row[60] == 124 and row[95:110].tobytes() in self.award for row in x]
            )
            self.phase[award & (self.phase == 3)] = 4
        window = ((screen.registers[:, 0] & 32) != 0) & (screen.registers[:, 10] < 144)
        for i, row in enumerate(x):
            phase = int(self.phase[i])
            if self.pewter and phase >= 2:
                # The same room requires opposite actions on the two visits.
                if phase == 2 and (row[:90] == self.nurse).all():
                    choices[i] = 1 if row[112] == 4 else 4
                    continue
                if phase == 2 and row[60] == 124 and row[112] == 4 and row[110]:
                    choices[i] = 1
                    continue
                if phase == 3 and (row[:90] == self.boss).all():
                    choices[i] = 1 if row[112] == 4 else 4
                    continue
                # Newly acquired moves may give an unseen cursor/size pair.
                if (row[95:99] == 237).any() and not choices[i]:
                    choices[i] = 1 if row[95] == 237 else 4
                    continue
            if phase >= 2 and (
                (row[105] == 133 and row[106] == 136) or (row[95:99] == 237).any()
            ):
                continue
            if row[105] == 133 and row[106] == 136:
                choices[i] = [7, 5, 7, 1][np.argmax(row[101:105] == 237)]
            elif window[i] or row[60] == 124 or not row[110]:
                choices[i] = 2
            elif phase == 1 and (row[:90] == self.desk).all():
                choices[i] = 1 if row[111] == self.facing_x else 7
            elif stagnant[i] <= 3:
                key = phase, row[:90].tobytes()
                crop = phase, row[:90].reshape(9, 10)[2:7, 2:8].tobytes()
                if key in self.policy:
                    choices[i] = self.policy[key]
                elif crop in self.return_to:
                    choices[i] = self.return_to[crop][1]

        if self.east:
            mask = self.phase == 4
            if mask.any():
                choices[mask] = self.cascade.apply(x[mask], choices[mask])


def run(trials=32, horizon=8192, *, latch=False, pewter=False, east=False, seed=777):
    model = student()
    if east:
        model.votes[:] = np.load(OUT / "cascade.npz")["votes"]
    field = Field(archive("obs"), archive("actions"))
    local = (
        ParcelLatch(
            archive("obs"), archive("actions"), trials, pewter=pewter, east=east
        )
        if latch
        else None
    )
    rng = np.random.default_rng(seed)
    # Single reset. No branches, restore, archive query or teacher interventions
    # in the following closed loop.
    env = Host(np.zeros(trials, dtype=int))
    mem = Memory(trials)
    previous = np.zeros(trials, np.uint8)
    context = [(b"", b"") for _ in range(trials)]
    stagnant = np.zeros(trials, int)
    progress = np.zeros((trials, 6), bool)
    maps = np.zeros((trials, 256), bool)
    leaders = np.zeros(trials, bool)
    cascade = np.zeros(trials, bool)
    bursts = None
    for t in range(horizon):
        if t % 216 == 0:
            bursts = hijack(rng, trials, 12)
        raw = env.screen()
        screen = observe(raw, previous, int(t % 216 == 92), version="compact")
        fallback = model.act(model.encode(screen, mem))
        choices = field.act(
            screen, previous, context, stagnant, fallback, rng.integers(1, 8, trials)
        )
        if local is not None:
            local.apply(raw, screen, choices, stagnant)
        if 80 <= t % 216 < 92:
            assert bursts is not None
            choices = bursts[t % 216 - 80]
        previous = np.where(rng.random(trials) < 0.15, previous, choices).astype(
            np.uint8
        )
        env.step(previous)
        # Evaluation only. No lane reset on failure.
        w = env.score(
            [
                0x135E,
                0x174E,
                0x1356,
                0x15A2,
                0x131D,
                0x131E,
                0x1057,
                0x1031,
            ]
        )
        leaders |= (w[:, 6] == 2) & (w[:, 7] == 34)
        cascade |= (w[:, 2] & 2) != 0
        maps[np.arange(trials), w[:, 0]] = True
        progress |= np.column_stack(
            (
                w[:, 0] == 1,
                (w[:, 4] > 0) & (w[:, 5] == 0x46),
                (w[:, 1] & 1) > 0,
                (w[:, 2] & 1) > 0,
                w[:, 2] == 255,
                w[:, 3] > 0,
            )
        )
        if (t + 1) % 1024 == 0:
            print(t + 1, progress.sum(0), leaders.sum(), flush=True)
            if local is not None:
                print("Phase counts", np.bincount(local.phase), flush=True)
    result = dict(
        trials=trials,
        seed=seed,
        brock_fights=int(leaders.sum()),
        cascade=int(cascade.sum()),
        east_milestones=maps[:, [14, 59, 3, 65]].sum(0).tolist(),
        horizon=horizon,
        entries=len(field.policy),
        viridian_parcel_delivery_boulder_eight_hof=progress.sum(0).tolist(),
        maps=np.flatnonzero(maps.any(0)).tolist(),
    )
    if local is not None:
        result.update(
            phases=np.bincount(local.phase, minlength=3).tolist(),
            main_entries=len(local.policy),
            return_entries=len(local.return_to),
            milestones=maps[:, [13, 51, 2, 54]].sum(0).tolist(),
        )
    filename = (
        f"pewter_{seed}.json"
        if pewter
        else ("extended.json" if latch else "field.json")
    )
    if east:
        filename = f"east_{seed}.json"
    (OUT / filename).write_text(json.dumps(result, indent=2) + "\n")
    print(result)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--latch", action="store_true")
    parser.add_argument("--pewter", action="store_true")
    parser.add_argument("--seed", type=int, default=777)
    parser.add_argument("--east", action="store_true")
    args = parser.parse_args()
    run(
        latch=args.latch or args.pewter or args.east,
        pewter=args.pewter or args.east,
        east=args.east,
        seed=args.seed,
        horizon=16384 if args.east else 8192,
    )
