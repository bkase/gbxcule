"""Sparse ternary threshold experts trained by greedy supervised splits.

For each tree one binary path neuron fires. Its incoming weights on
[x_i < t] features are +1 for left turns and -1 for right turns, bias
minus the number of left turns. Ties fire. A sparse signed readout sums
the active columns across trees. Traversal skips inactive subtrees.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class Leaf:
    plus: int
    minus: int = -1


@dataclass(frozen=True)
class Split:
    column: int
    threshold: int
    left: Node
    right: Node


Node = Split | Leaf
Expert = tuple[Node, ...]


def predict(expert: Expert, x: bytes) -> np.ndarray:
    scores = np.zeros(8, "<i2")
    for tree in expert:
        while isinstance(tree, Split):
            tree = tree.left if x[tree.column] < tree.threshold else tree.right
        scores[tree.plus] += 1
        if tree.minus != -1:
            scores[tree.minus] -= 1
    return scores


def fit(
    x: np.ndarray, y: np.ndarray, seed: int = 42, trees: int = 3, max_depth: int = 26
) -> Expert:
    """Train using only local observations. Resolve label ties in action order."""
    assert x.ndim == 2 and len(y) == len(x) and len(y) > 0
    rng = np.random.default_rng(seed)

    def grow(ids: np.ndarray, depth: int) -> Node:
        counts = np.bincount(y[ids], minlength=8)
        best = int(counts.argmax())
        if counts[best] == len(ids):
            return Leaf(best)
        negative = int(np.flatnonzero(counts == counts[counts > 0].min())[-1])
        leaf = Leaf(best, negative if negative != best else -1)
        if depth == max_depth:
            return leaf
        # CART Gini reduction. Random subspaces decorrelate mistakes on
        # unseen patches. Include every varying feature in small nodes.
        sub = x[ids]
        columns = np.flatnonzero(sub.min(0) != sub.max(0))
        if not columns.size:
            return leaf
        rng.shuffle(columns)
        columns = columns[:22]
        data = sub[:, columns]
        order = data.argsort(axis=0, kind="stable")
        ordered = np.take_along_axis(data, order, axis=0)
        left = np.arange(1, len(ids), dtype=float)[:, None]
        gain = np.zeros((len(ids) - 1, len(columns)))
        labels = y[ids][order]
        for label in np.flatnonzero(counts):
            hist = np.cumsum(labels == label, axis=0)[:-1]
            gain += hist**2 / left + (counts[label] - hist) ** 2 / (len(ids) - left)
        gain[ordered[1:] == ordered[:-1]] = -1
        i, j = np.unravel_index(gain.argmax(), gain.shape)
        mask = data[:, j] < ordered[i + 1, j]
        return Split(
            int(columns[j]),
            int(ordered[i + 1, j]),
            grow(ids[mask], depth + 1),
            grow(ids[~mask], depth + 1),
        )

    return tuple(grow(np.arange(len(x)), 0) for _ in range(trees))
