"""Can an earlier branch and a C.1 landmark beat a low-HP leader restart?"""

import argparse
import json

import numpy as np

from .battle import Memory, Tactics
from .experiment import hijack
from .forks import archive
from .host import Host
from .replay import OUT
from .screen import observe


def student():
    model = Tactics(archive("obs"), archive("actions"))
    saved = np.load(OUT / "battle.npz")
    model.weights[:] = saved["weights"]
    return model


class Landmark:
    """Bind a visible terrain patch and an interaction pose from training."""

    def __init__(self, obs, actions):
        # The last stroll in this training segment ends with a dialogue.
        # Find its A press, retaining the tile patch and the two visible
        # actors, not an action list or the time of the interaction.
        change = (obs[1:, :90] != obs[:-1, :90]).sum(1)
        eligible = (actions[:-1] == 1) & (change > 20) & (obs[:-1, 126] != 0)
        x = obs[np.flatnonzero(eligible)[-1]]
        self.grid = x[:90]
        self.pose = x[112]
        self.npc = x[128]
        self.offset = x[126:128].astype(np.int16) - x[110:112]
        self.axis = int(np.abs(self.offset).argmax())
        self.face = int(
            np.array([[4, 5], [6, 7]])[self.axis, int(self.offset[self.axis] > 0)]
        )

    def apply(self, x, action):
        # Match a locally translated metatile grid with a one-cell margin.
        sprites = x[:, 110:134].reshape(-1, 8, 3)
        valid = sprites[:, :, 2] == self.npc
        target = sprites[np.arange(len(x)), valid.argmax(1)]
        near = valid.any(1) & (sprites[:, 0, 0] > 0)
        current = x[:, :90].reshape(-1, 9, 10)
        goal = self.grid.reshape(9, 10)
        delta = (target[:, :2].astype(int) - sprites[:, 0, :2]) * 8 - self.offset
        # A one-cell pitch is two 8 px units. Correct the vertical axis first.
        dy, dx = delta.T
        for i, j in [(0, 0), (-1, 0), (1, 0), (0, -1), (0, 1)]:
            same = (current[:, 1:8, 1:9] == goal[1 + i : 8 + i, 1 + j : 9 + j]).sum(
                (1, 2)
            )
            live = near & (same >= 48)
            if i or j:
                action[live] = np.where(
                    abs(dy[live]) >= 8,
                    np.where(dy[live] > 0, 5, 4),
                    np.where(dx[live] > 0, 7, 6),
                )
            else:
                action[live] = np.where(sprites[live, 0, 2] == self.pose, 1, self.face)
        return action


def preference(slot):
    model = student()
    if slot is not None:
        # Learn a single replacement move preference for the displayed
        # list in the first encounter. Never pass the starting index to it.
        obs = archive("obs")[12766:12990]
        move = obs[(obs[:, 95:99] == 237).any(1)][0]
        key = move[[63, 99, 73, 100]]
        glyphs = model.codes.view(np.uint8).reshape(-1, 8)[:, 4:]
        matches = (glyphs == key).all(1)
        model.votes[matches] = np.eye(4, dtype=int)[slot]
    return model


def rollout(trials, seed, variants, landmark, horizon=640):
    if trials % 4:
        raise ValueError("trials must be a multiple of 4")
    initial = np.repeat(
        [13017 if name == "low" else 12766 for name in variants], trials
    )
    host = Host(initial)
    models = [preference(slot) for slot in variants.values()]
    memory = [Memory(trials) for _ in models]
    n = len(initial)
    prior = archive("actions")[initial - 1]
    rng = np.random.default_rng(seed)
    wins = np.zeros(n, bool)
    enters = wins.copy()
    archive_class = archive("ram")[13017, 8192 + 0x1031]
    burst = None
    for t in range(horizon):
        screen = observe(host.screen(), prior, int(t % 216 == 12), version="compact")
        choices = []
        for i, model in enumerate(models):
            x = screen[i * trials : (i + 1) * trials]
            choices.append(model.act(model.encode(x, memory[i])))
        chosen = landmark.apply(screen, np.concatenate(choices))
        if t % 216 == 0:
            burst = np.tile(hijack(rng, trials, 12), (1, len(variants)))
        if t % 216 < 12:
            assert burst is not None
            chosen = burst[t % 216]
        sticky = np.tile(rng.random(trials) < 0.15, len(variants))
        prior = np.where(sticky, prior, chosen).astype(np.uint8)
        host.step(prior)
        # Scoring only.
        state = host.score([0x1356, 0x1057, 0x1031])
        wins |= (state[:, 0] & 2) != 0
        enters |= (state[:, 1] == 2) & (state[:, 2] == archive_class)
    return {
        m: dict(
            trials=trials,
            entered=int(e.sum()),
            wins=int(w.sum()),
            by_burst=w.reshape(-1, 4).sum(0).tolist(),
        )
        for m, e, w in zip(
            variants, enters.reshape(-1, trials), wins.reshape(-1, trials), strict=True
        )
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--trials", type=int, default=128)
    args = parser.parse_args()
    landmark = Landmark(archive("obs")[12766:12990], archive("actions")[12766:12990])
    train = rollout(32, 2121, {str(i): i for i in range(4)}, landmark)
    slot = max(range(4), key=lambda j: train[str(j)]["wins"])
    print("training", train, "selected", slot, flush=True)
    frozen = preference(slot)
    np.savez(
        OUT / "cascade.npz",
        weights=frozen.weights,
        codes=frozen.codes,
        votes=frozen.votes,
        grid=landmark.grid,
        pose=landmark.pose,
        npc=landmark.npc,
        offset=landmark.offset,
        face=landmark.face,
    )
    stats = rollout(
        args.trials, 9383, dict(prior=None, improved=slot, low=slot), landmark
    )
    print("evaluation", stats, flush=True)
    (OUT / "cascade.json").write_text(
        json.dumps(dict(training=train, slot=slot, test=stats), indent=2) + "\n"
    )
