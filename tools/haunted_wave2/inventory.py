"""Supervision from successful inventory interactions and native captain stalls."""

import numpy as np

from tools.haunted_wave1.critic import modal

from . import ROOT
from .bridge import features
from .data import unique_obs
from .model import encode


def teach(t, failures):
    x = np.load(ROOT / "hist.npz")["x"]
    batches = []

    def label(obs, weight, mix):
        if not len(obs):
            return
        y = np.zeros(8)
        for j, p in mix.items():
            y[j] = p
        assert np.isclose(y.sum(), 1)
        screens = unique_obs(obs)
        for sign in (-1, 1):
            z = features(t, screens, 11, sign)
            z[:, 112] = encode(t, screens)[:, 112]
            batches.append(
                np.column_stack(
                    (z, np.tile(y, (len(z), 1)), np.full(len(z), weight / (2 * len(z))))
                ).astype("f4")
            )

    for f in failures:
        r = np.load(ROOT / (f + ".npy"))
        obs = r[:, 8:146].astype("u1")
        # Last position before receiving the reward in the successful trace.
        s = np.load(ROOT / "hist.npz")["s"]
        pos = np.rint(s[25820, :3] * 255)
        near = (r[:, 1:4] == pos).all(axis=1) & ~modal(obs)
        label(obs[near], 0.06, {1: 0.73, 3: 0.27})

    # The V2c grid drops the row of the Start cursor. Preserve exploration
    # between moving the cursor and opening the selected entry.
    window = x[25984:26470]
    start = (window[:, [5, 15, 25, 35]] == 124).all(1)
    label(window[start], 0.12, {1: 0.35, 5: 0.58, 4: 0.07})
    # Fit the quantity and cancellation rows visible during the last
    # successful inventory scroll. Some item names fall between grid rows.
    listing = (window[:, 5] == 124) & (window[:, 12] == 124) & (window[:, 60] != 124)
    sub = listing & (window[:, 58] == 146)
    end = (window[:, 38] == 247) & (window[:, 48] != 247) & (window[:, 28] != 247)
    label(window[listing & ~sub & ~end], 0.12, {5: 0.92, 1: 0.08})
    label(window[listing & ~sub & end], 0.11, {1: 0.57, 4: 0.29, 5: 0.14})
    label(window[sub], 0.09, {1: 0.96, 4: 0.04})
    label(
        window[(window[:, 0] == 237) | (window[:, 0] == 236)], 0.09, {1: 0.97, 5: 0.03}
    )
    label(window[(window[:, 60] == 124)], 0.08, {1: 1.0})
    # Unproductive dex and status page visits in the demonstration.
    label(x[25989:26179], 0.06, {2: 1.0})
    label(x[26292:26305], 0.03, {2: 1.0})
    return np.vstack(batches)


if __name__ == "__main__":
    from .ship import train

    train(
        "item",
        "deck1400",
        4000,
        ["deckP_hold22", "deckB_hold18"],
        ["cabinP_hold22", "cabinB_hold18"],
    )
