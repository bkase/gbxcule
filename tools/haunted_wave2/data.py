"""Offline asymmetric teacher. Only 138-byte OBS_V2c observations go to students."""

import argparse

import numpy as np

from gbxcule.rl.haunted_spec import GELU_LUT, load_checkpoint
from tools.haunted_wave1.critic import dynamics, location, modal
from tools.haunted_wave1.dagger import compress
from tools.haunted_wave1.student import features as old_features

from . import NORTH, ROOT, SOURCE, log
from .model import features, policy

OLD = SOURCE / "haunted_experiments"


def records(*names):
    for name in names:
        for path in sorted(OLD.glob(name + "_*.npy")):
            if path.stat().st_size:
                yield np.load(path, mmap_mode="r")


def norm(x):
    rms = np.sqrt((x * x).mean(1) + 1).astype(int)[:, None]
    return np.sign(x) * np.floor((np.abs(x) * 127 + 4 * rms) / (8 * rms))


def prefix(t, stage):
    # KL targets from the original cold boot experts. No game features
    # are used to predict their action distribution.
    _, mentor = load_checkpoint(NORTH)
    expert = (3, 4, 5, 2, 1, 0)[stage]
    rows = np.vstack(
        [
            r[r[:, 7] == expert][:5000]
            for r in records(
                "r6stress",
                "q3stress",
                "northExtra",
                "r8eval",
                "cascadeShift",
                "r6eval",
                "north2Eval",
                "q6eval",
                "q5eval",
                "northLong",
            )
        ]
    )
    x = rows[:, 8:].astype(np.uint8)
    x, j, counts = np.unique(x, axis=0, return_index=True, return_counts=True)
    z = old_features(mentor, x, stage - 3)
    z[:, 110 + stage : 112] = 0
    z[:, 115] = 0

    def project(x, name):
        q = (x @ mentor[name][0, expert].T) * mentor[name + "_scale"][0, expert]
        return np.clip(np.sign(q) * np.floor((abs(q) + 128) / 256), -127, 127).astype(
            np.int32
        )

    hidden = GELU_LUT[project(norm(z), "up")].astype(np.float32)
    raw = norm((z + project(hidden, "down")).clip(-127, 127))[:, 112:120]
    p = np.exp((raw - raw.max(1, keepdims=True)) * 0.175)
    probs = p / p.sum(1, keepdims=True)
    w = counts.clip(max=80) ** 0.55
    # Let the student escape repeatedly rejected directions in Pallet.
    # Estimate alternative actions from successes on the same visible grid.
    for name in ("r6stress_10", "r6stress_17"):
        trial = np.load(OLD / f"{name}.npy")
        if trial[-1, 7] != expert:
            continue
        seen = (x[:, :90] == trial[-1, 8:98]).all(1)
        act = np.bincount(trial[-800:, 6]).argmax()
        alt = np.bincount(
            rows[(rows[:, 8:98] == trial[-1, 8:98]).all(1) & (rows[:, 6] != act), 6],
            minlength=8,
        ).astype(float)
        alt[:4] = 0
        alt[4:] += 0.5
        alt[act] = 0
        probs[seen] = 0.25 * probs[seen] + 0.75 * alt / alt.sum()
        w[seen] *= 5
    # Include both signs of the healing signal in distillation.
    # Include both observations in the loss so a whiteout cannot select
    # a spurious action at a screen seen earlier in an episode.
    out = np.column_stack((features(t, x, stage), probs, w)).astype(np.float32)
    return out


def unique_obs(a):
    a = np.ascontiguousarray(a).astype(np.uint8)
    _, idx = np.unique(a.view("V138"), return_index=True)
    return a[idx]


def tactics(x, stage):
    """Relabel visible move lists including every legal cursor and PP band."""
    mark = x[:, 95:99] == 237
    move = mark.any(1) & (x[:, 62] == 124) & (x[:, 72] == 124)
    source = unique_obs(x[move])
    # Only actual digits and legal slots participate. Training-only cursor
    # counterfactuals avoid a bias toward pressing A on depleted attacks.
    size = np.where(source[:, 100] == 227, np.where(source[:, 73] == 227, 2, 3), 4)
    rng = np.random.default_rng(9000)
    fire = source[:, 73] == 132
    plant = source[:, 73] == 139
    views = []
    labels = []
    weights = []
    for j in range(4):
        for state in range(4):
            use = size > j
            z = source[use].copy()
            z[:, 95:99] = 127
            z[:, 95 + j] = 237
            if state == 0:
                z[:, [53, 94]] = [246, 127]
            if state == 1:
                z[:, [53, 94]] = [246, 248]
            if state == 2:
                z[:, [53, 94]] = [251, 127]
            empty = (z[:, 53] == 246) & (z[:, 94] == 127)
            # The winning early arm is Ember for the fire starter and Vine
            # Whip on the archive's four-slot grass starter. Later, accept
            # either damaging attack to avoid bouncing off the empty one.
            target = np.where(
                plant[use] & (size[use] == 4), 3, np.where(fire[use], 2, 0)
            )
            distance = (target - j) % size[use]
            command = np.where(
                distance == 0, 1, np.where(2 * distance <= size[use], 5, 4)
            )
            if stage >= 5:
                command = np.where(
                    fire[use] | (size[use] < 3), 1 if j in (0, 2) else 5, command
                )
                if j == 0:
                    command = np.where(plant[use] & (size[use] == 4), 5, 1)
                if j == 3:
                    command = np.where(plant[use], 1, 5)
                if j == 1:
                    command = np.full(len(z), 5)
                if j == 2:
                    command = np.where(fire[use], 1, 5)
                if j == 2:
                    command = np.where(z[:, 73] == 130, 1, command)
            command = np.where(empty, 5, command)
            # Reserve some probability to spend status PP instead of
            # endlessly cycling when both damaging moves are depleted.
            if stage >= 5 and j in (1, 3):
                act = (~empty) & (rng.random(len(z)) < 0.06)
                command[act] = 1
            views.append(z)
            labels.append(command)
            weights.append(np.where(empty, 2.0, 1.0))
    return compress((np.vstack(views), np.concatenate(labels), np.concatenate(weights)))


def interactions(x):
    main = (x[:, 105] == 133) & (x[:, 106] == 136)
    fight = unique_obs(x[main])
    parts = []
    for j, button in enumerate((1, 6, 4, 6)):
        z = fight.copy()
        z[:, 101:105] = 127
        z[:, 101 + j] = 237
        parts.append((z, np.full(len(z), button), np.ones(len(z))))
    return compress(tuple(np.concatenate(a) for a in zip(*parts, strict=True)))


def entries(x):
    menu = (
        (x[:, [5, 15, 25, 35]] == 124).all(1)
        | np.isin(x[:, 0], [236, 237])
        | (x[:, 1:5] == [132, 147, 146, 132]).all(1)
    )
    dialogue = (x[:, 60] == 124) & (x[:, 62] != 124) & (x[:, 105] != 133)
    use = menu | dialogue
    return compress((x[use], np.where(menu[use], 2, 1), np.where(menu[use], 8.0, 1.0)))


class Graph:
    """Empirical discounted first-arrival Bellman backups by reverse priority."""

    def __init__(self, edges, costly):
        import collections

        trips, n = np.unique(edges, axis=0, return_counts=True)
        ordered = trips[np.argsort(-n)]
        _, first = np.unique(ordered[:, :2], axis=0, return_index=True)
        self.reverse = collections.defaultdict(list)
        # Unit travel times are equivalent to a factor of 0.995 per edge.
        for src, act, dst in ordered[first]:
            self.reverse[int(dst)].append(
                (int(src), int(act), 1 + costly.get((int(src), int(act)), 0))
            )
        self.cache = {}

    def actions(self, target):
        import heapq

        if target in self.cache:
            return self.cache[target]
        result = {target: 1}
        frontier = [(0, target)]
        cost = {target: 0}
        while frontier:
            d, key = heapq.heappop(frontier)
            if d != cost[key]:
                continue
            for src, button, dt in self.reverse[key]:
                if d + dt < cost.get(src, 1e9):
                    cost[src] = d + dt
                    result[src] = button
                    heapq.heappush(frontier, (d + dt, src))
        self.cache[target] = result
        return result


def movement(obs, s, critic, goal, pose):
    keys = location(s)
    lookup = critic.actions(goal)
    button = np.array([lookup.get(k, 0) for k in keys])
    at = button == 1
    button[at & (s[:, 3] != pose)] = [5, 4, 6, 7][pose]
    good = (button > 0) & ~modal(obs) & (s[:, 4] == 0)
    return compress((obs[good], button[good], np.where(at[good], 10.0, 1.0)))


# Targets are successful archive events (reward, warp or interaction).
# A new critic is solved for each. Every edge must be observed on an emulator.
SEGMENTS = [
    (455, 2436, 2436),
    (2436, 5679, 5679),
    (5679, 8660, 8646),
    (8641, 13291, 13263),
    (13263, 21160, 21115),
    (21071, 21237, 21206),
    (21071, 21362, 21290),
    (21150, 24651, 24620),
    (24117, 25897, 25820),
    (25782, 26460, 26426),
    (25897, 29046, 28621),
    (29046, 40237, 40237),
]
HEALS = {6: 12330, 7: 13515, 10: 24304, 13: 26799}


def prepare(args):
    t = policy()
    project = features
    if args.bridge:
        from .bridge import features as project

        _, t = load_checkpoint(ROOT / args.bridge)
    xs, s, a, g = np.load(ROOT / "hist.npz").values()
    keys = location(s)
    parts = [dynamics(s, a)]
    training = []
    stalls = []
    feedback = []
    for p in [
        OLD / "walk.npz",
        OLD / "latewalk.npz",
        ROOT / "survey.npz",
        *[ROOT / f"{q}.npz" for q in args.aggregate],
    ]:
        with np.load(p) as d:
            current = d["s"][..., :21]
            action = d["act"]
            parts.append(dynamics(current, action))
            obs = d["obs"]
            train = (current[:-1, :, 4] == 0) & ~modal(obs.reshape(-1, 138)).reshape(
                action.shape
            )
            if "active" in d:
                train &= d["active"]
            if "route" in d:
                loc = location(current)
                blocked = train & (action >= 4) & (loc[:-1] == loc[1:])
                stalls.append(np.column_stack((loc[:-1][blocked], action[blocked])))
                feedback.append(
                    obs[(obs[:, :, 60] == 124) & (obs[:, :, 62] == 124)][::4]
                )
            training.append(
                (
                    obs[train],
                    current[:-1][train],
                    np.broadcast_to(d["ids"], train.shape)[train],
                )
            )
    native = feedback
    for r in records("northLong", "northExtra", "q6eval", "r6stress", "r8eval"):
        xx = r[:, 8:].astype(np.uint8)
        dirs = (r[:-1, 6] >= 4) & ~modal(xx[:-1]) & (r[:-1, 4] == 0)
        k = location(r[:, 1:4] / 255)
        bad = dirs & (k[:-1] == k[1:])
        stalls.append(np.column_stack((k[:-1][bad], r[:-1, 6][bad])))
        native.append(xx[(xx[:, 60] == 124) | (xx[:, 0] == 237) | (xx[:, 5] == 124)])
    pairs, count = np.unique(np.vstack(stalls), axis=0, return_counts=True)
    costs = {tuple(pair): 8 for pair, n in zip(pairs, count, strict=True) if n >= 30}
    edges = np.vstack(parts)
    critic = Graph(edges, costs)
    more = np.vstack([p[0] for p in training])
    states = np.vstack([p[1] for p in training])
    ids = np.concatenate([p[2] for p in training])
    sample = unique_obs(np.vstack((xs, *native)))
    # Cap repeated families, keeping native fire move variants represented.
    rng = np.random.default_rng(819)
    sample = sample[rng.choice(len(sample), min(30000, len(sample)), replace=False)]
    menu = interactions(sample)
    misc = entries(sample)
    early = np.load(ROOT / "early.npz")
    out = {k: early[k] for k in early.files}
    moves = {j: tactics(sample, j) for j in (3, 6)}
    arms = np.load(OLD / "arms.npz")
    rewards = arms["returns"]
    arms_id = arms["ids"]
    strategies = arms["arm"]
    winners = {
        idx: np.argmax(
            [rewards[(arms_id == idx) & (strategies == i)].mean() for i in range(4)]
        )
        for idx in np.unique(arms_id)
    }
    use = arms["valid"] & np.array(
        [winners[k] == arm for k, arm in zip(arms_id, strategies, strict=True)]
    )
    successful = arms["obs"][use]
    actions = arms["act"][use]
    tactics_won = compress((successful, actions, np.where(actions == 1, 1.0, 6.0)))
    for stage, (lo, hi, goal) in enumerate(SEGMENTS, 3):
        if args.bridge and not 5 <= stage < 12:
            continue
        examples = []

        def add(part, weight, rest=-127, *, stage=stage, examples=examples):
            x, y, w = part
            if not len(y):
                return
            z = project(t, x, stage, rest)
            examples.append(
                np.column_stack((z, np.eye(8)[y], weight * w / w.sum())).astype(
                    np.float32
                )
            )

        def navigate(start, stop, end, maps, rest, weight):
            pose = int(s[end, 3])
            k = keys[end]
            train = np.arange(start, stop)
            off = (ids >= start) & (ids < stop)
            if maps is not None:
                train = train[np.isin(keys[train] >> 16, maps)]
                off &= np.isin(np.rint(states[:, 0] * 255), maps)
            add(movement(xs[train], s[train], critic, k, pose), 0.64 * weight, rest)
            add(movement(more[off], states[off], critic, k, pose), 0.36 * weight, rest)

        # Restore party before setting out. Only positive heal feedback
        # distinguishes the identical city/Center backgrounds on departure.
        if stage in HEALS:
            heal = HEALS[stage]
            local = [
                keys[heal] >> 16,
                keys[np.flatnonzero(s[:heal, 0] != s[heal, 0])[-1]] >> 16,
            ]
            navigate(lo, hi, heal, local, -127, 0.22)
            navigate(lo, hi, goal, local, 127, 0.20)
            other = np.setdiff1d(np.unique(keys[lo:hi] >> 16), local)
            navigate(lo, hi, goal, other, -127, 0.35)
            navigate(lo, hi, goal, other, 127, 0.12)
        else:
            navigate(lo, hi, goal, None, -127, 0.53)
            navigate(lo, hi, goal, None, 127, 0.28)
        if stage in (5, 6):
            # Re-estimate the same objective for whiteouts returning to the
            # previous Center and for interactions obstructing an observed edge.
            navigate(2436, hi, goal, None, 127, 0.09)
            if stage == 6:
                take = (
                    (a == 1)
                    & (xs[1:, 60] == 124)
                    & ~modal(xs[:-1])
                    & (s[:-1, 4] == 0)
                    & (np.arange(len(a)) >= lo)
                    & (np.arange(len(a)) < hi)
                )
                add((xs[:-1][take], a[take], np.ones(take.sum())), 0.022)
        modal_start = len(examples)
        add(menu, 0.10)
        add(moves[3 if stage < 5 else 6], 0.30)
        add(misc, 0.15)
        add(misc, 0.04, 127)
        if stage in (3, 4):
            add(tactics_won, 0.16)
        if stage >= 12:
            # Recent examples of successful nonlinear inventory interactions.
            clip = slice(25897, 26426) if stage == 12 else slice(26852, 27403)
            special = modal(xs[clip]) | (a[clip] == 3)
            add((xs[clip][special], a[clip][special], np.ones(special.sum())), 0.2, 127)
        out[f"d{stage}"] = np.vstack(examples)
        if stage == 10:
            out["port_modal"] = np.vstack(examples[modal_start:])
        print(stage, [len(v) for v in examples], flush=True)
    np.savez(ROOT / f"{args.name}.npz", **out)
    log(
        name=args.name,
        kind="critic",
        hypothesis=(
            "Reuse observed actions after stochastic detours and "
            "learn the return from healing"
        ),
        edges=len(edges),
        stalls=len(costs),
        winners={int(k): int(v) for k, v in winners.items()},
        aggregate=args.aggregate,
        rows={k: len(x) for k, x in out.items()},
    )


def main():
    p = argparse.ArgumentParser()
    p.add_argument("name")
    p.add_argument("--aggregate", nargs="*", default=[])
    p.add_argument("--bridge")
    p.add_argument("--refresh", action="store_true")
    args = p.parse_args()
    if args.refresh:
        from tools.haunted_scaling import forks
        from tools.haunted_wave1.critic import history

        forks.OUT = SOURCE / "haunted_h3"
        x, s, a, g = history(4)
        np.savez(ROOT / "hist.npz", x=x, s=s, a=a, g=g)
        t = policy()
        np.savez(ROOT / "early.npz", **{f"d{i}": prefix(t, i) for i in range(3)})
    prepare(args)


if __name__ == "__main__":
    main()
