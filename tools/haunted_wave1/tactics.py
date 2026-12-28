"""Screen-conditioned tactical arms for the contextual bandit mentor."""

import torch


class Tactics:
    def __init__(self, n):
        self.picks = torch.zeros(n, 4, dtype=torch.int32, device="cuda")
        self.empty = torch.zeros_like(self.picks, dtype=torch.bool)
        self.previous = torch.zeros(n, 138, dtype=torch.uint8, device="cuda")
        self.rows = torch.arange(n, device="cuda")

    def act(self, x, arm):
        mark = x[:, 95:99] == 237
        main = (x[:, 105] == 133) & (x[:, 106] == 136)
        menu = mark.any(1) & (x[:, 62] == 124) & (x[:, 72] == 124)
        slot = mark.int().argmax(1)
        prior = self.previous[:, 95:99] == 237
        same = (x[:, 90:94] == self.previous[:, 90:94]).all(1)
        self.picks *= same[:, None]
        self.empty &= same[:, None]
        self.picks += prior & ((x[:, 134] == 1) & ~menu)[:, None]
        self.previous = x
        self.empty[self.rows, slot] |= menu & (x[:, 53] == 246) & (x[:, 94] == 127)
        glyphs = x[:, [63, 99, 73, 100]]
        size = ((glyphs >= 128) & (glyphs <= 153)).sum(1).clamp(2, 4)
        # Learn which of four tactics to prefer by their measured return.
        seed = (size >= 3) & (x[:, 73] == 139) & ~self.empty[:, 2]
        choose_seed = seed & (self.picks[:, 2] == 0) & (arm != 0)
        growl = (arm == 2) & seed & (self.picks[:, 1] < 3)
        vine = (arm == 3) & (size == 4) & ~self.empty[:, 3]
        target = torch.where(
            vine, 3, torch.where(choose_seed, 2, torch.where(growl, 1, 0))
        )
        target = torch.where(
            self.empty[self.rows, target], torch.where(seed, 2, 1), target
        )
        dist = (target - slot) % size
        move = torch.where(dist == 0, 1, torch.where(2 * dist <= size, 5, 4))
        cursor = (x[:, 101:105] == 237).int().argmax(1)
        fight = torch.where(cursor == 0, 1, torch.where(cursor == 2, 4, 6))
        cancel = (
            (x[:, 0] == 237)
            | (x[:, 10] == 237)
            | ((x[:, 107] == 150) & (x[:, 108] == 168))
        )
        return torch.where(
            main, fight, torch.where(menu, move, torch.where(cancel, 2, 1))
        ).byte()
