"""C.1 tactical student. The router learns attack preferences from screen events."""

from typing import NamedTuple

import numpy as np

# Mask out spare tile slots, not valid menu labels.
ARROW = 237
A, B, UP, DOWN, LEFT = 1, 2, 4, 5, 6
GLYPHS = [90, 91, 92, 93, 63, 99, 73, 100]
N_EXPERTS = 16


def keys(x):
    return np.ascontiguousarray(x[:, GLYPHS]).view("<u8").ravel()


def slot_mask(x):
    return x[:, 95:99] == ARROW


def selected_empty(x):
    return (x[:, 53] == 246) & (x[:, 94] == 127)


class Examples(NamedTuple):
    route: np.ndarray
    cell: np.ndarray
    teacher: np.ndarray


class Tactics:
    """Online classification with one-hot inputs and signed ternary experts.

    Per column, the empirical 0-1 loss minimizer gets +1, the remaining
    observed alternatives get -1, and unseen logits are zero.
    """

    def __init__(self, observations, actions):
        good = (
            (actions == A)
            & slot_mask(observations).any(1)
            & ~selected_empty(observations)
        )
        x = observations[good]
        self.codes, inv = np.unique(keys(x), return_inverse=True)
        self.votes = np.zeros((len(self.codes), 4), np.int32)
        np.add.at(self.votes, (inv, slot_mask(x).argmax(1)), 1)
        self.counts = np.zeros((N_EXPERTS, 8, 8), np.int32)
        self.weights = np.zeros_like(self.counts, dtype=np.int8)
        self.update(self.encode(observations, Memory(len(observations))))

    def update(self, examples):
        np.add.at(self.counts, examples, 1)
        best = self.counts.argmax(2)
        seen = self.counts.sum(2) > 0
        self.weights[:] = -(self.counts > 0).astype(np.int8)
        e, c = np.nonzero(seen)
        self.weights[e, c, best[e, c]] = 1

    def encode(self, x, mem):
        n = len(x)
        main = (x[:, 105] == 133) & (x[:, 106] == 136)
        cursor = (x[:, 101:105] == ARROW).argmax(1)
        mark = slot_mask(x)
        move = mark.any(1) & (x[:, 62] == 124) & (x[:, 72] == 124)
        slot = mark.argmax(1)
        same = (x[:, :110] == mem.prev).all(1)
        mem.stuck = np.where(same, np.minimum(mem.stuck + 1, 15), 0)
        mem.prev[:] = x[:, :110]
        # Dialogues progress on A. Long static modal screens need a cancel.
        # "Will ..." is the optional party switch after a knockout.
        switch = (x[:, 107] == 150) & (x[:, 108] == 168)
        party = (x[:, 0] == ARROW) | (x[:, 10] == ARROW)
        escape = (
            switch
            | party
            | ((mem.stuck >= 3) & ((mem.stuck % 3 == 0) | (mem.stuck >= 12)))
        )
        # If a cancel leaves the party picker up, a replacement is mandatory.
        force = party & (mem.stuck >= 2)

        route = np.where(main, 1, np.where(escape, 2, 0))
        cell = np.where(main, cursor, 0)
        mentor = np.where(
            main, np.take([A, LEFT, UP, LEFT], cursor), np.where(escape, B, A)
        )
        route[force] = 3
        cell[force] = x[force, 10] == ARROW
        mentor[force] = np.where(cell[force], A, DOWN)
        code = keys(x)
        j = np.searchsorted(self.codes, code).clip(max=len(self.codes) - 1)
        seen = self.codes[j] == code
        mem.empty[move & (mem.last != code)] = False
        mem.picks[move & (mem.last != code)] = 0
        mem.last[move] = code[move]
        committed = (x[:, -4] == A) & mem.was_move & ~move
        mem.picks[committed, mem.slot[committed]] += 1
        mem.slot = slot
        mem.was_move = move
        bad = move & selected_empty(x)
        mem.empty[np.arange(n)[bad], slot[bad]] = True
        # Last observed move unavailable? Fall back to the next supported
        # choice for this visible loadout. Avoid the non-damaging Growl.
        rank = np.where(seen[:, None], self.votes[j] * 8, 0) + [4, 1, 3, 2]
        valid = (x[:, [63, 99, 73, 100]] >= 128) & (x[:, [63, 99, 73, 100]] <= 153)
        rank[~valid | mem.empty] = -1
        goal = rank.argmax(1)
        # If Leech Seed is available alongside Tackle, try it first.
        seed = move & (x[:, 63] == 147) & (x[:, 73] == 139) & ~mem.empty[:, 2]
        goal[seed] = np.where(
            mem.picks[seed, 2] == 0, 2, np.where(mem.picks[seed, 1] < 3, 1, 0)
        )
        size = np.clip(valid.sum(1), 2, 4)
        route[move] = ((size - 1) * 4 + goal)[move]
        cell[move] = slot[move]
        down = (goal - slot) % size
        mentor[move] = np.where(down == 0, A, np.where(down * 2 <= size, DOWN, UP))[
            move
        ]
        return Examples(route, cell, mentor)

    def act(self, examples):
        scores = self.weights[examples.route, examples.cell]
        return scores.argmax(1).astype(np.uint8)

    def save(self, path):
        np.savez(
            path,
            codes=self.codes,
            votes=self.votes,
            counts=self.counts,
            weights=self.weights,
        )


class Memory:
    def __init__(self, n):
        self.stuck = np.zeros(n, np.uint8)
        self.picks = np.zeros((n, 4), np.int16)
        self.was_move = np.zeros(n, bool)
        self.slot = np.zeros(n, int)
        self.last = np.zeros(n, np.uint64)
        self.empty = np.zeros((n, 4), bool)
        self.prev = np.zeros((n, 110), np.uint8)
