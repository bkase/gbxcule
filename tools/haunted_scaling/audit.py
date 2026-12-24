"""Empirical action conflict and one-step counterfactual audits. CPU only."""

import json

import numpy as np

from .forks import archive
from .replay import OUT
from .screen import observe, ppu


def groups(x):
    flat = np.ascontiguousarray(x).reshape(len(x), -1)
    key = flat.view(np.dtype((np.void, flat.strides[0]))).ravel()
    return np.unique(key, return_inverse=True)[1]


def score(keys, actions, matches):
    """Best fixed action per key for label agreement and next-screen agreement."""
    ids = groups(keys)
    counts = np.zeros((int(ids.max()) + 1, 8), np.int32)
    np.add.at(counts, (ids, actions), 1)
    coverage = np.zeros_like(counts)
    np.add.at(coverage, ids, matches)
    n = counts.sum(1)
    disagree = (counts > 0).sum(1) > 1
    divergent = coverage.max(1) < n
    return dict(
        n=len(actions),
        unique=len(counts),
        conflicting=int(disagree.sum()),
        affected=int(n[disagree].sum()),
        action_errors=int((n - counts.max(1)).sum()),
        disjoint=int(divergent.sum()),
        screen_errors=int((n - coverage.max(1)).sum()),
    )


def history(labels, k):
    return np.column_stack(
        [np.pad(labels + 1, (i, 0))[: len(labels)] for i in range(k)]
    )


def bands(grid, shifts=(1, 2, 3, 4)):
    """32 signed EMA bytes, updating a projected tile feature in each band."""
    # Eight even-spaced grid samples, centered on zero, fixed projection.
    source = grid[:, ::12].astype(np.int32) - 128
    state = np.zeros((4, 8), np.int32)
    shift = np.asarray(shifts)[:, None]
    out = np.empty((len(grid), 32), np.int8)
    for i, x in enumerate(source):
        # Q8 internal precision. Round to nearest before the SRAM readout.
        state += ((x << 8) - state) >> shift
        out[i] = ((state + 128) >> 8).ravel()
    return out


def inputs(ram, previous, version):
    return np.vstack(
        [
            observe(ppu(ram[i : i + 2048]), previous[i : i + 2048], 0, version=version)
            for i in range(0, len(ram), 2048)
        ]
    )


def run():
    a = archive("actions")
    ram = archive("ram")[:-1]
    matches = archive("matches")
    assert matches[np.arange(len(a)), a].all()
    prev = np.r_[np.uint8(0), a[:-1]]
    v1 = inputs(ram, prev, "v1")
    v2 = inputs(ram, prev, "v2")
    full = inputs(ram, prev, "full")
    assert np.array_equal(v1[:, 90:110], v1[:, 60:80])
    labels = groups(v2)
    delta = np.packbits(v2[:, :110] != np.vstack([v2[:1, :110], v2[:-1, :110]]), axis=1)
    compact = inputs(ram, prev, "compact")
    slow = bands(v2[:, :90], (1, 3, 5, 7))
    variants = {
        "no_prev": np.delete(v1, 134, axis=1),
        "v1": v1,
        "hud_only": np.column_stack((v2[:, :110], v1[:, 110:])),
        "oam_only": np.column_stack((v1[:, :110], v2[:, 110:])),
        "odd_columns": inputs(ram, prev, "odd"),
        "even_rows": inputs(ram, prev, "rows"),
        "v2": v2,
        "full": full,
        "v2_delta": np.column_stack((v2, delta)),
        "v2_mt4": np.column_stack((v2, bands(v2[:, :90]))),
        "v2_slow": np.column_stack((v2, slow)),
        "compact_slow": np.column_stack((compact, slow)),
        "compact_scroll": np.column_stack((compact, ppu(ram).registers[:, [2, 3]])),
        "compact_slow_delta": np.column_stack((compact, slow, delta)),
        **{
            f"compact_slow_a{k}": np.column_stack((compact, slow, history(prev, k)))
            for k in (4, 8, 16, 32, 64)
        },
        **{
            f"compact_slow_obs{k}": np.column_stack((slow, history(groups(compact), k)))
            for k in (4, 8, 16, 32)
        },
        **{f"v2_history{k}": history(labels, k) for k in (2, 4, 8, 16, 32)},
    }
    # Training/evaluation metadata only. No part of this goes into the features.
    w = ram[:, 8192:16384]
    m = w[:, 0x135E]
    fight = w[:, 0x1057] != 0
    pp = w[:, 0x102D:0x1031] & 63
    missing = (pp == 0) & (w[:, 0x101C:0x1020] != 0)
    area = {
        "battle": fight,
        "outside_battle": ~fight,
        "empty_pp": fight & missing.any(1),
        "centers": np.isin(m, [41, 58, 64, 68, 81, 89, 133, 141, 154, 171, 174, 182]),
        "rock_tunnel": np.isin(m, [82, 232]),
        "silph": np.isin(m, [181, *range(207, 214), 233, 234, 235]),
        "moon": np.isin(m, [59, 60, 61]),
        "anne": np.isin(m, np.arange(95, 105)),
        **{f"badges_{i}": w[:, 0x1356] == (1 << i) - 1 for i in range(9)},
    }
    report = dict(
        matches=np.bincount(matches.sum(1), minlength=9).tolist(),
        global_scores={k: score(x, a, matches) for k, x in variants.items()},
        areas={
            k: {
                name: score(variants[name][keep], a[keep], matches[keep])
                for name in ("v1", "v2", "v2_delta", "v2_slow")
            }
            for k, keep in area.items()
        },
    )
    for key in ("v1", "v2", "v2_delta", "v2_slow"):
        ids = groups(variants[key])
        order = np.argsort(ids, kind="stable")
        shift = order[1:]
        first = order[:-1]
        same = ids[first] == ids[shift]
        diff = ~(matches[shift] & matches[first]).any(1)
        examples = {}
        for name, cond in {
            "any": True,
            "tunnel": area["rock_tunnel"][first],
            "silph": area["silph"][first],
            "center": area["centers"][first],
            "empty_pp": area["empty_pp"][first],
            "cross_map": m[first] != m[shift],
            "cross_badge": w[first, 0x1356] != w[shift, 0x1356],
        }.items():
            ix = np.flatnonzero(same & diff & cond)
            examples[name] = [[int(first[i]), int(shift[i])] for i in ix[:4]]
        report.setdefault("examples", {})[key] = examples
    (OUT / "audit.json").write_text(json.dumps(report, indent=2) + "\n")
    np.save(OUT / "obs.npy", v2)
    print(json.dumps(report["global_scores"], indent=2))


if __name__ == "__main__":
    run()
