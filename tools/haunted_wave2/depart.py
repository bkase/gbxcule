"""Test whether a visible teaching prompt can disambiguate the return trip."""

import itertools

import numpy as np

from tools.haunted_wave1.critic import dynamics, location, modal

from . import ROOT
from .bridge import features
from .data import Graph
from .model import encode


def fit_prompt(t):
    """Match the original nurse response up to the captain, then also hit a menu.

    Retain the original trit count and instruction size so that timing before
    the first new positive stays matched. The map is a training label only.
    """
    yes, no, post = [], [], []
    for name in ("cutB_hold18", "cutP_hold22", "cutP_18", "cutP_clean", "cutB_select"):
        r = np.load(ROOT / (name + ".npy"))
        obs = r[:, 8:146].astype("u1")
        dock = np.flatnonzero(r[:, 1] == 101)
        end = dock[0] if len(dock) else len(obs)
        response = encode(t, obs)[:, 121] > 0
        yes.append(obs[response, :110])
        no.append(obs[:end, :110][~response[:end]])
        if len(dock):
            post.append(obs[end:, :110])

    def project(x):
        return t["embed"][0, np.unique(x, axis=0)].astype(np.int16)

    pos = project(np.vstack(yes))
    neg = project(np.vstack(no))
    later = [project(x) for x in post]
    consistent = np.flatnonzero((pos.min(0) > 30) | (pos.max(0) < -30))
    for cols in itertools.combinations(consistent, 5):
        if np.any(np.diff(cols) == 1):
            continue
        weights = np.sign(pos[0, list(cols)])
        if min((q[:, cols] @ weights).max() for q in later) <= 254:
            continue
        if (pos[:, cols] @ weights).min() <= 254 or (
            neg[:, cols] @ weights
        ).max() >= 254:
            continue
        t["enc"][121, :110] = 0
        t["enc"][121, list(cols)] = weights
        return [int(v) for v in cols]
    raise ValueError("No timing-compatible prompt")


def direction(t):
    x, s, a, _ = np.load(ROOT / "hist.npz").values()
    k = location(s)
    pool = []

    def directions(i, j, target, weight):
        edges = dynamics(s[i:j], a[i : j - 1])
        actions = Graph(edges, {}).actions(k[target])
        y = np.array([actions.get(g, 0) for g in k[i:j]])
        # Exclude the menu location, where both Start and talking to the
        # captain must remain available. Keep the ordinary dialogue corpus.
        use = (y >= 4) & ~modal(x[i:j]) & (s[i:j, 4] == 0) & (k[i:j] != k[25820])
        ids = i + np.flatnonzero(use)
        view = x[ids]
        labels = y[use]
        _, ix = np.unique(view, axis=0, return_index=True)
        z = features(t, view[ix], 11, 1)
        z[:, 112] = encode(t, view[ix])[:, 112]
        pool.append(
            np.column_stack(
                (z, np.eye(8)[labels[ix]], np.full(len(ix), weight / len(ix)))
            )
        )

    directions(25900, 26750, 26730, 0.42)
    directions(26852, 27420, 27412, 0.16)
    return np.vstack(pool).astype("f4")


def dismiss(t, name):
    """Collect stuck teaching menus well after a successful move update."""
    r = np.load(ROOT / (name + ".npy"))
    cut = np.flatnonzero((r[:, 153:157] == 15).any(1))[0]
    obs = r[cut + 200 :, 8:146].astype("u1")
    menu = modal(obs) | np.isin(obs[:, 0], [236, 237])
    x = np.unique(obs[menu], axis=0)
    z = features(t, x, 11, 1)
    z[:, 112] = encode(t, x)[:, 112]
    # Give B a chance to leave a repeated confirmation while retaining A
    # for dialogues that have no cancel action.
    target = np.zeros((len(z), 8))
    target[:, 2] = 0.85
    target[:, 1] = 0.15
    return np.column_stack((z, target, np.full(len(z), 0.15 / len(z)))).astype("f4")


if __name__ == "__main__":
    from .ship import train

    train(
        "shore",
        "deck1400",
        5200,
        ["deckP_hold22", "deckB_hold18"],
        ["cabinP_hold22", "cabinB_hold18"],
        returning=True,
    )
