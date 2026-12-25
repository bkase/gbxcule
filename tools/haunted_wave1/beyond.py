"""Experimental student for exploration following the second badge."""

from dataclasses import replace

import numpy as np
import torch

from gbxcule.rl.haunted_spec import load_checkpoint, save_checkpoint

from . import ROOT, log
from .critic import Value, dynamics, history, location, modal
from .dagger import compress, menus
from .student import Experts, features, update

# Fitted by cues.search on the last 40 archive and 30 native dialogue screens
# before the award versus all earlier screens (seed 831, 1,000 batches).
AWARD = ((1, 4, 59, 60, 70, 91, 93, 105), (22, 47, 51, 53, 58, 62, 94, 95, 109), 3)
# Same positive windows plus northEval and cascadeShift negatives, seed 832.
REFIT = ((3, 5, 11, 59, 91, 105), (58, 65, 97, 102), 2)


def append_expert(checkpoint, refit=False):
    cfg, t = load_checkpoint(checkpoint)
    if not cfg.compact or cfg.n_experts != 6:
        raise ValueError("Expected the six-expert Cascade model")
    for k in ("up", "down", "up_scale", "down_scale", "router"):
        t[k] = np.concatenate((t[k], np.zeros_like(t[k][:, :1])), 1)
    # Two channels are zero until the visual detector fires. Subtract the
    # constant on channel 115 after the write. Channel 112 holds the latch.
    pos, neg, threshold = REFIT if refit else AWARD
    t["enc"][115, list(pos)] = -1
    t["enc"][115, list(neg)] = 1
    t["enc"][115, 135 : 135 + threshold] = 1
    t["enc_scale"][115] = 32512
    t["state_in"][115, 107] = 1
    t["state_in"][123, [107, 115]] = [1, -1]
    t["state_in_scale"][[115, 123]] = 256
    t["state_out"][115, 115] = t["state_out"][112, 123] = -1
    t["state_out_scale"][[115, 112]] = 4096
    t["router"][0, 6] = t["router"][0, 0]
    t["router"][0, 6, 112] = -1
    return replace(cfg, n_experts=7), t


def depleted_moves(names):
    """Relabel depleted move menus encountered by the seventh expert."""
    selected = []
    for name in names:
        for path in sorted(ROOT.glob(f"{name}_*.npy")):
            rows = np.load(path, mmap_mode="r")
            x = rows[(rows[:, 7] == 6) & (rows[:, 4] != 0), 8:]
            menu = (x[:, 62] == 124) & (x[:, 72] == 124)
            selected.append(x[menu & (x[:, 95:99] == 237).any(1)])
    if not selected:
        raise ValueError("Record native trials first")
    x = np.vstack(selected).astype(np.uint8)
    if not len(x):
        raise ValueError("No late expert move menus found")
    slot = (x[:, 95:99] == 237).argmax(1)
    empty = (x[:, 53] == 246) & (x[:, 94] == 127)
    advance = empty | ~np.isin(slot, [0, 2])
    labels = np.where(advance, 5, 1)
    # Balance the move menus with counterfactual cursor positions. Keep
    # the PP digits only on the original examples and on other empty slots.
    views = [x]
    actions = [labels]
    weights = [np.where(empty, 2.0, 1.0)]
    for j in (1, 2, 3):
        moved = x[empty].copy()
        moved[:, 95:99] = 127
        moved[:, 95 + j] = 237
        views.append(moved)
        actions.append(np.full(len(moved), 5))
        weights.append(np.full(len(moved), 0.5))
    return compress(
        (np.vstack(views), np.concatenate(actions), np.concatenate(weights))
    )


def prepare(t, aggregate, native):
    x, s, a, goals = history(3)
    start = goals[2]
    # Maximize discounted first arrival at the third newly discovered map.
    # Require an actual incoming transition to reject stale warp coordinates.
    _, first = np.unique(s[:, 0], return_index=True)
    end = np.sort(first[first > start])[2]
    walks = [np.load(ROOT / f"{name}.npz") for name in ["latewalk", *aggregate]]
    transitions = [dynamics(s[start:], a[start:])]
    extra = []
    blocked = []
    for data in walks:
        states = data["s"]
        observations = data["obs"]
        actions = data["act"]
        transitions.append(dynamics(states, actions))
        keep = (states[:-1, :, 4] == 0) & (data["ids"][None, :] < end)
        if "active" in data:
            keep &= data["active"] & (states[:-1, :, 5].astype(int) & 2 != 0)
            keys = location(states)
            stuck = keep & (keys[:-1] == keys[1:]) & (actions >= 4)
            stuck &= ~modal(observations.reshape(-1, 138)).reshape(keep.shape)
            blocked.append(np.column_stack((keys[:-1][stuck], actions[stuck])))
        extra.append((observations[keep], states[:-1][keep]))
    edges = np.vstack(transitions)
    keys = location(s)
    arrivals = np.flatnonzero(np.isin(keys[end : end + 5], edges[:, 2]))
    costly = None
    if blocked:
        pairs, counts = np.unique(np.vstack(blocked), axis=0, return_counts=True)
        costly = pairs[counts >= 20]
    critic = Value(edges, keys[end + arrivals[0]], costly)

    def movement(obs, states):
        q = critic.labels(location(states))
        use = ~modal(obs) & (states[:, 4] == 0) & (q.max(1) > 0)
        return compress((obs[use], q[use].argmax(1), np.ones(use.sum())))

    main = movement(x[start:end], s[start:end])
    assert critic.labels(keys[start : start + 1]).max() > 0
    groups = [main, *(movement(*part) for part in extra)]
    weights = (
        [0.45, 0.24]
        if not aggregate
        else [0.34, 0.15, *([0.2 / len(aggregate)] * len(aggregate))]
    )
    combat = s[start:end, 4] != 0
    later = x[start:end]
    dialogue = (later[:, 60] == 124) & ~combat
    text = later[dialogue]
    groups += [
        compress(menus(later, 2)),
        compress((text, np.ones(len(text), np.int64), np.ones(len(text)))),
    ]
    weights += [0.16, 0.07]
    # Live fire-starter battles, including Rage, supplement the archive's
    # different move set. Alternate attacks when the selected move has no PP.
    records = np.load(ROOT / "r8seed61_hold18.npy")
    rows = records[records[:, 4] != 0, 8:].astype(np.uint8)
    mark = rows[:, 95:99] == 237
    use = mark.any(1) & (rows[:, 62] == 124) & (rows[:, 72] == 124)
    slot = mark[use].argmax(1)
    empty = (rows[use, 53] == 246) & (rows[use, 94] == 127)
    move = np.where(np.isin(slot, [0, 2]) & ~empty, 1, 5)
    groups.append(compress((rows[use], move, np.ones(len(move)))))
    weights.append(0.08)
    if native:
        groups.append(depleted_moves(native))
        weights = [v * 0.94 for v in weights] + [0.06]
    z = features(t, np.vstack([p[0] for p in groups]), 2)
    z[:, 112] = -127
    z[:, 115] = np.maximum(z[:, 115] - 127, -127)
    y = np.concatenate([p[1] for p in groups])
    w = np.concatenate(
        [k * part[2] / part[2].sum() for k, part in zip(weights, groups, strict=True)]
    )
    return [(z, y, w)], dict(
        goal=int(end), rows=[len(g[1]) for g in groups], mix=weights, edges=len(edges)
    )


@torch.enable_grad()
def train(args, lease):
    torch.manual_seed(args.seed)
    with lease.offline():
        cfg, t = append_expert(args.checkpoint, args.refit)
        data, stats = prepare(t, args.aggregate, args.native)
        net = Experts(count=1)
        if args.resume:
            net.load_state_dict(
                torch.load(
                    ROOT / f"{args.resume}.pt", map_location="cpu", weights_only=True
                )
            )
    net = net.cuda()
    lease.tick(True)
    start = lease.seconds
    lr, warm = (0.002, 0) if args.resume else (0.009, 0.32)
    match = update(
        net, data, lease, args.updates, lr, args.seed, int(warm * args.updates)
    )
    elapsed = lease.seconds - start
    net.tensors(t, (6,))
    state = {k: v.cpu() for k, v in net.state_dict().items()}
    with lease.offline():
        save_checkpoint(ROOT / args.name, cfg, t)
        torch.save(state, ROOT / f"{args.name}.pt")
        log(
            name=args.name,
            hypothesis="Move the cursor off depleted attacks on new trainer screens"
            if args.native
            else "Learn new map arrivals after the Cascade dialogue",
            seed=args.seed,
            checkpoint=str(args.checkpoint),
            aggregate=args.aggregate,
            native=args.native,
            refit=args.refit,
            resume=args.resume,
            updates=args.updates,
            optimizer="AdamW",
            lr=lr,
            warmup=warm,
            batch=512,
            hard_match=match,
            peak_hold=lease.longest,
            train_examples_per_second=round(args.updates * 512 / elapsed),
            active_seconds=elapsed,
            **stats,
        )
