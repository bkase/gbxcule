"""Offline consolidation on labeled C.1 replays from the League.

The small demonstration contains four views of the same move menu, screens
from exploratory fights, target action labels for each cursor position and
the best embedding per action from balanced ternary QAT. These examples are
only used for training. Cartridge inference has no notion of a menu.
"""

import numpy as np

from . import CHECKPOINT, HERE
from .extension import load_memory
from .garden import route


def menu_examples(cursor, screens):
    """Cross replay views with the coordinates that varied during a menu sweep."""
    varied = np.flatnonzero(np.ptp(cursor[:, :110], axis=0))
    obs = np.repeat(screens[:, None], len(cursor), axis=1)
    obs[:, :, varied] = cursor[:, varied]
    return obs.reshape(-1, screens.shape[1])


def support(obs, labels, width):
    """Greedy weighted set cover on pairs of differently labeled observations."""
    visual = obs[:, :110]
    diff = (visual[None] != visual[:, None]).reshape(-1, visual.shape[1])
    cost = (labels[None] != labels[:, None]).ravel().astype(float)
    mask = []
    tie = diff.mean(axis=0) * 0.0001
    for _ in range(width):
        gain = cost @ diff + tie
        gain[mask] = -1
        j = gain.argmax()
        mask.append(j)
        # Keep a small weight for redundancy under PP and cursor changes.
        cost *= np.where(diff[:, j], 0.05, 1)
    return np.sort(mask)


def distill(memory, code, cursor, screens, actions, values):
    """Refit only the fine memories reached by this augmented set."""
    obs = menu_examples(cursor, screens)
    labels = actions.ravel()
    assert actions.shape == (len(screens), len(cursor))
    rows, width = memory["keys"].shape[1:]
    assert len(obs) <= rows
    cols = support(obs, labels, width)
    experts = np.unique(route(memory, obs, code)[0])
    for e in experts:
        logits = (values @ memory["up"][e] >= 0).astype(int) @ memory["head"][e]
        np.testing.assert_array_equal(logits.argmax(1), np.arange(len(values)))
        memory["cols"][e] = cols
        memory["keys"][e] = np.resize(obs[:, cols], (rows, width))
        memory["value"][e] = values[np.resize(labels, rows)]
    return experts


def separate(positive, negatives, keys):
    """Fit a new Hopfield prototype with strict margins on protected replays.

    Use a category absent in the training column to suppress matches on
    difficult negatives. Reject a fit that would need an inference override.
    """
    neg = np.unique(negatives, axis=0)
    key = positive.copy()
    margin = (neg == key).sum(1) - (neg[:, None] == keys).sum(2).max(1)
    while margin.max() >= 0:
        hits = (neg == key) & (key == positive)
        j = int((np.exp(margin / 2) @ hits).argmax())
        unused = np.setdiff1d(np.arange(256), np.r_[neg[:, j], positive[j]])
        if not hits[:, j].any() or not len(unused):
            raise ValueError("Replay conflict")
        key[j] = unused[0]
        margin -= hits[:, j]
    if (key == positive).sum() <= (keys == positive).sum(1).max():
        raise ValueError("No positive margin")
    return key


def reproduce():
    """Check the learned battle readouts without the large exploration archive."""
    memory = load_memory(CHECKPOINT)
    fitted = []
    with np.load(HERE / "demos" / "league.npz") as demos:
        for key in demos.files:
            if not key.startswith("source"):
                continue
            code = int(key.removeprefix("source"))
            fitted.extend(
                distill(
                    memory,
                    code,
                    demos["cursor"],
                    demos[key],
                    demos[f"actions{code}"],
                    demos["values"],
                )
            )
    original = load_memory(CHECKPOINT)
    for field in ("cols", "keys", "value"):
        np.testing.assert_array_equal(memory[field][fitted], original[field][fitted])
    return len(fitted)


if __name__ == "__main__":
    print(reproduce(), "battle experts reproduced")
