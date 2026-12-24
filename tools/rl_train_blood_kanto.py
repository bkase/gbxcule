"""Explore live Kanto from a self-trained parcel policy, then distill elites."""

from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path

import numpy as np
import torch

from gbxcule.rl.blood_cuda import sample_logprob
from gbxcule.rl.blood_dyna import KantoDyna
from gbxcule.rl.blood_kanto_env import (
    ROM_SHA,
    START_SHA,
    Frontier,
    KantoEnv,
    check_bank,
    share_gpu,
)
from gbxcule.rl.blood_kanto_policy import Scout
from gbxcule.rl.blood_parcel_eval import CHECKPOINT
from gbxcule.rl.blood_ppo import FastDualLobeActorCritic

ROOT = Path("target/kanto")


def parcel_policy():
    ckpt = torch.load(CHECKPOINT, map_location="cpu", weights_only=True)
    model = FastDualLobeActorCritic(dyna=True)
    model.load_state_dict(ckpt["model"])
    return model.cuda().eval()


@torch.no_grad()
def bootstrap():
    n = 512
    torch.manual_seed(6742)
    env = KantoEnv(n)
    net = parcel_policy()
    rng = torch.randint(1, 2**31 - 1, (n,), device="cuda", dtype=torch.int32)
    actions = torch.empty((544, n), device="cuda", dtype=torch.uint8)
    obs = torch.empty((545, n, 160), device="cuda")
    logp = torch.empty(n, device="cuda")
    value = torch.empty_like(logp)
    torch.cuda.set_sync_debug_mode("error")
    for i, a in enumerate(actions):
        obs[i].copy_(env.senses)
        s = env.senses[:, :48].contiguous()
        s[:, 11] = env.senses[:, 85] / 1536
        head, _ = net(env.pixels, s)
        sample_logprob(head, rng, a, logp, value)
        env.step(a)
        if i % 128 == 127:
            torch.cuda.set_sync_debug_mode("default")
            print(
                i + 1,
                env.senses[:, 9].sum().item(),
                env.senses[:, 51:54].amax(0).tolist(),
                flush=True,
            )
            share_gpu()
            torch.cuda.set_sync_debug_mode("error")
    torch.cuda.set_sync_debug_mode("default")
    obs[-1].copy_(env.senses)
    assert not env.live.trapped.item()
    print(
        "delivery",
        env.senses[:, 9].sum().item(),
        "dex",
        env.senses[:, 131].sum().item(),
    )
    torch.save(
        dict(
            observations=obs,
            actions=actions,
            machines=env.buffers(),
            root=START_SHA,
            rom=ROM_SHA,
            policy=hashlib.sha256(Path(CHECKPOINT).read_bytes()).hexdigest(),
        ),
        ROOT / "seed.pt",
    )


T = 16
N = 512
FIXED = 128
CAP = 2048
KEEP = 64


def to_gpu(x):
    return torch.as_tensor(x, device="cuda", dtype=torch.long)


def maps(s):
    return (s[..., 0] * 255).round().astype(np.int32)


def tiles(s):
    m, x, y = (s[..., :3] * 255).round().astype(np.int64).T
    return (s[:, 48].astype(np.int64) << 24) + (m << 16) + (x << 8) + y


def archive_score(s):
    # Only applied at training branch boundaries. No navigation targets.
    return (
        s[:, 48] * 8
        + s[:, 50] * 30
        + s[:, 157] * 1.5
        + s[:, 156]
        + s[:, 82] * 1.5
        + s[:, 51] * 0.15
        - 0.004 * s[:, 85]
        - s[:, 87] * 8
    )


def fitness(s, focus):
    if focus == "explore":
        return archive_score(s)
    m = maps(s)
    # Change the *sampling objective*, never an action or emulator state.
    # Progress and survival dominate exploration when leveling.
    fight = s[:, 3]
    hp = np.where(fight > 0, np.minimum(s[:, 54], s[:, 60]), s[:, 54])
    healthy = np.clip(hp / np.maximum(1, s[:, 55]), 0, 1)
    exp = np.cbrt(s[:, 158].clip(0, 1000000))
    damage = s[:, 80]
    region = np.isin(m, [13, 50, 51, 47, 2, 54, 58]) * 10.0
    score = (
        s[:, 48] * 10
        + s[:, 50] * 100
        + s[:, 157] * 1.4
        + exp * 4
        + healthy * 4
        + s[:, 82] * 3
        + s[:, 51] * 0.2
        - 0.001 * s[:, 85]
        - s[:, 87] * 15
        + region
    )
    if focus == "cascade":
        return (
            score
            - region
            # The active-move buffer still describes the previous encounter
            # during a trainer introduction. Gate on PP only outside battle.
            + 45 * ((s[:, 76:80].sum(1) > 15) | (fight > 0))
            + np.isin(m, [3, 65]) * 18
            + (m == 65) * 28
            + 0.65 * damage
            + 16 * (s[:, 56] == 2)
            + 26 * s[:, 82]
            + 7 * healthy
            + 1.5 * s[:, 38]
            - 70 * (hp == 0)
        )
    if focus in ("exit", "daylight"):
        # Condition the new region objective on the acquired fossil. The
        # eastern and western halves of Route 4 share a single map ID.
        return (
            score
            - region
            + s[:, 120] * 160
            + (m == 60) * 16 * (focus == "exit")
            + (m == 15) * 55
            + np.isin(m, [3, 64, 65]) * 90
            + (m == 64) * 18
            + 0.6 * s[:, 76]
            + 6 * healthy
            + 2 * s[:, 38]
            - 5 * fight
        )
    if focus in ("fossil", "sustain", "attrition", "pressure"):
        if focus == "pressure":
            # Dispense with the conservation objective when it prevents
            # even the first turn against the next enemy.
            score += 1.5 * damage + 1.3 * s[:, 63]
        if focus == "sustain":
            active = np.where(fight > 0, s[:, 60], s[:, 54])
            healthy = 3 * np.clip(active / np.maximum(1, s[:, 55]), 0, 1)
        if focus == "attrition":
            # Accept an HP trade when it gets damage started. Scarce PP
            # still matters over a multi-opponent battle.
            score += 1.6 * damage + 2.8 * np.log1p(s[:, 76:80]).sum(1)
        return (
            score
            - region
            + (m == 61) * 45
            + (m == 3) * 150
            + s[:, 120] * 130
            + s[:, 55] * 0.5
            + 6 * healthy
            + 20 * s[:, 82]
            + 0.48 * damage
            + 11 * (s[:, 56] == 2)
            - 6 * (s[:, 56] == 1)
            - 70 * (hp == 0)
            - 5 * (s[:, 146] != 0)
        )
    if focus == "maze":
        # Returning to any floor is useful when its accessible component
        # differs from the one reached previously via another staircase.
        return (
            score
            - region
            + np.isin(m, [59, 60, 61, 3]) * 46
            + (m == 3) * 100
            + s[:, 120] * 120
            + s[:, 55]
            + 7 * healthy
            + 6 * s[:, 82]
            - 3 * fight
            - 70 * (hp == 0)
        )
    if focus == "depths":
        # Explore between battles. A max-HP increase at evolution counts even
        # when level and accumulated experience have not changed.
        return (
            score
            - region
            + np.isin(m, [59, 60, 61, 3]) * 45
            + np.isin(m, [60, 61, 3]) * 48
            + np.isin(m, [61, 3]) * 48
            + (m == 3) * 90
            + s[:, 120] * 100
            + s[:, 55] * 0.9
            + 8 * healthy
            + 7 * s[:, 82]
            - 6 * fight
            - 70 * (hp == 0)
        )
    if focus == "caves":
        # Preserve PP and credit new floors, encounters and fossil progress.
        # Only the parent/offspring selection sees these scores.
        return (
            score
            - region
            + np.isin(m, [15, 68, 59, 60, 61, 3]) * 60
            + (m == 68) * 5
            + np.isin(m, [59, 60, 61, 3]) * 24
            + np.isin(m, [60, 61, 3]) * 32
            + np.isin(m, [61, 3]) * 30
            + (m == 3) * 90
            + s[:, 120] * 100
            + s[:, 76] * 0.35
            + 6 * healthy
            + 0.16 * damage
            + 8 * (s[:, 56] == 2)
            - 5 * (s[:, 56] == 1)
            - 70 * (hp == 0)
        )
    if focus == "passage":
        # Conserve restored resources and favor region diversity over battles.
        return (
            score
            - region
            + np.isin(m, [2, 14, 15, 68, 59, 60, 61, 3]) * 10
            + np.isin(m, [14, 15, 68, 59, 60, 61, 3]) * 12
            + np.isin(m, [15, 68, 59, 60, 61, 3]) * 30
            + np.isin(m, [59, 60, 61, 3]) * 25
            + (m == 3) * 50
            + s[:, 76] * 0.95
            + s[:, 82] * 9
            - 3 * fight
        )
    if focus == "expedition":
        # Broad region rewards during branch selection. No tile targets or
        # map transitions supplied to either network.
        return (
            score
            - region
            + np.isin(m, [2, 14, 15, 68, 59, 60, 61, 3]) * 12
            + np.isin(m, [14, 15, 68, 59, 60, 61, 3]) * 22
            + np.isin(m, [15, 68, 59, 60, 61, 3]) * 23
            + np.isin(m, [59, 60, 61, 3]) * 25
            + (m == 3) * 50
            + 20 * s[:, 82]
            + 0.33 * damage
            + healthy * 6
            + 12 * (s[:, 56] == 2)
            - 5 * (s[:, 56] == 1)
            - 70 * (hp == 0)
            - 7 * (s[:, 146] != 0)
            + 0.15 * s[:, 76]
        )
    if focus in ("rest", "refuel"):
        return (
            score
            + (focus == "refuel") * 15 * s[:, 82]
            + 12 * (m == 2)
            + 25 * (m == 58)
            + 0.8 * s[:, 76]
            + healthy * 5
            - 4 * fight
            + 2 * s[:, 38]
        )
    if focus in ("leader", "tactics"):
        return (
            score
            + 70 * s[:, 83]
            + 15 * (m == 2)
            + 23 * (m == 54)
            + 22 * (s[:, 56] == 2)
            + 0.8 * damage
            + 7 * healthy
            + 30 * s[:, 82]
            + s[:, 38]
            - 70 * (hp == 0)
        )
    if focus == "duel":
        # Battle PP is stale during the opening animation. Don't compare it
        # against party PP, which changes during healing.
        trainer = s[:, 56] == 2
        return (
            score
            + np.isin(m, [2, 54]) * 12
            + (m == 54) * 15
            + s[:, 82] * 24
            + healthy * 6
            + trainer * 18
            + 0.65 * damage
            + s[:, 38] * 1.5
            - 50 * (hp == 0)
            - 3 * (s[:, 146] != 0)
        )
    if focus == "gym":
        trainer = s[:, 56] == 2
        return (
            score
            + np.isin(m, [2, 54]) * 12
            + (m == 54) * 15
            + s[:, 82] * 20
            + s[:, 76] * 0.24
            + healthy * 6
            + trainer * 14
            - 18 * (s[:, 76] < 15)
            + 0.6 * damage
            + 2 * s[:, 38]
            - 50 * (hp == 0)
            - 3 * (s[:, 146] != 0)
        )
    if focus in ("recover", "care"):
        return (
            score
            + np.isin(m, [47, 13, 2, 54, 58]) * 22
            + np.isin(m, [13, 2, 54, 58]) * 10
            + np.isin(m, [2, 54, 58]) * 12
            + (m == 58) * 12
            + s[:, 82] * 15
            + s[:, 76] * 0.7
            + healthy * 5
            - 4 * fight
            + 3 * s[:, 38] * (focus == "care")
        )
    if focus == "challenge":
        # Prefer challenging opponents in training and healthy survivors.
        trainer = s[:, 56] == 2
        return (
            score
            + np.isin(m, [51, 47, 2, 54, 58]) * 10
            + np.isin(m, [47, 2, 54, 58]) * 25
            + np.isin(m, [2, 54, 58]) * 35
            + s[:, 82] * 30
            + s[:, 76] * 0.45
            - 3 * (s[:, 56] == 1)
            + trainer * (3 + s[:, 59] * 2.4)
            + 0.45 * damage
            + 5 * healthy
            - 40 * (hp == 0)
            - (s[:, 146] != 0) * 3
        )
    if focus == "trainers":
        # Training-only objective, distinguish trainers from wild encounters.
        return (
            score
            + np.isin(m, [51, 47, 2, 54, 58]) * 10
            + np.isin(m, [47, 2, 54, 58]) * 18
            + np.isin(m, [2, 54, 58]) * 14
            + s[:, 82] * 14
            + s[:, 76] * 0.12
            - 3 * (s[:, 56] == 1)
            + 10 * (s[:, 56] == 2)
            + 0.28 * damage
            + 4 * healthy
            - 20 * (hp == 0)
            - (s[:, 146] != 0) * 3
        )
    if focus == "forest":
        # Incentivize new areas, preserve PP for trainers.
        return (
            score
            + np.isin(m, [50, 51, 47, 2, 54, 58]) * 12
            + np.isin(m, [51, 47, 2, 54, 58]) * 12
            + np.isin(m, [47, 2, 54, 58]) * 14
            + np.isin(m, [2, 54, 58]) * 14
            + s[:, 76] * 0.22
            - 2.5 * fight
            + 4 * (s[:, 56] == 2)
            - (s[:, 146] != 0) * 6
        )
    if focus == "combat":
        return (
            score
            + damage * 0.22
            + fight * 2.5
            + np.isin(m, [51, 47, 2, 54, 58]) * 4.0
            + s[:, 86] * 2
            - (s[:, 146] != 0) * 2
        )
    return score


def log_row(g, s, elite, ids) -> dict:
    f = s[-1]
    m = maps(f)
    j = elite[0]
    return dict(
        gen=g,
        steps=(g + 1) * T * N + N * 544,
        maps={str(int(k)): int((m == k).sum()) for k in np.unique(m)},
        peak=dict(
            zip(
                (
                    "stage",
                    "badges",
                    "events",
                    "party_level",
                    "damage",
                    "wins",
                    "trainers",
                    "kos",
                    "lead",
                    "xp",
                ),
                f[:, [48, 50, 51, 53, 80, 81, 82, 86, 157, 158]]
                .max(0)
                .astype(int)
                .tolist(),
                strict=True,
            )
        ),
        best=int(ids[0]),
        elite=[
            int(m[j]),
            *(f[j, 1:3] * 255).round().astype(int).tolist(),
            *f[j, [56, 54, 57, 58, 157, 158, 85]].astype(int).tolist(),
        ],
    )


def hindsight(
    path: Path,
    start: int,
    goal: int | None,
    healing: bool,
    stable: bool = False,
    transfer_map: int | None = None,
):
    """Priority for branching near previously discovered inter-map transitions.

    Only live observations from this run are eligible. Never passed to the
    actor. Include several frames before a warp because map and position WRAM
    updates can straddle the decision boundary.
    """
    entries = Counter()
    if goal is not None:
        for g in reversed(range(start)):
            data = torch.load(
                path / f"lineage-{g:05}.pt", map_location="cpu", weights_only=True
            )
            obs = data["obs"].numpy()
            m = maps(obs)
            changes = (m[1:] == goal) & (m[:-1] != goal)
            if healing:
                # Discover healing interactions from prior HP/PP restoration.
                changes = (
                    (m[1:] == goal)
                    & (obs[1:, :, 54] > obs[:-1, :, 54])
                    & (obs[1:, :, 54] == obs[1:, :, 55])
                )
            for t, lane in zip(*np.where(changes), strict=True):
                for i in range(max(0, t - 2), t + 1):
                    entries[tuple(np.rint(obs[i, lane, :3] * 255).astype(int))] += 1
            if not stable and len(entries) >= 5:
                break
    if stable:
        # Isolated, torn coordinate reads get less support than actual
        # entrances. Keep the modal approach for each observed source map.
        modes = {}
        for key, _ in entries.most_common():
            modes.setdefault(key[0], key)
        entries = Counter(modes.values())
    print("Learned warp contexts", len(entries), flush=True)

    def priority(s):
        if goal is None or not entries:
            return 0
        m, x, y = np.rint(s[:, :3] * 255).astype(int).T
        value = np.zeros_like(x) if healing else (m == goal) * 14.0
        for source, px, py in entries:
            if healing and transfer_map is not None:
                # Test whether a prior self-discovered healing context also
                # predicts an interaction in another Center.
                source = transfer_map
            distance = abs(x - px) + abs(y - py)
            value = np.maximum(
                value,
                (m == source)
                * np.maximum(0, 11.0 - distance * (2.0 if healing else 0.45)),
            )
        return value

    return priority


def dispersal(path, start):
    """Explore beyond previously observed entry points, without target tiles."""
    entries = {}
    for g in range(start):
        part = torch.load(
            path / f"lineage-{g:05}.pt", map_location="cpu", weights_only=True
        )
        loc = np.rint(part["obs"].numpy()[:, :, :3] * 255).astype(int)
        for t, i in zip(*np.where(loc[1:, :, 0] != loc[:-1, :, 0]), strict=True):
            # Ignore coordinates while the game updates the map header.
            if t + 4 < len(loc) and loc[t + 4, i, 0] == loc[t + 1, i, 0]:
                m, x, y = loc[t + 4, i]
                entries.setdefault(m, (x, y))
    centers = np.zeros((256, 2), dtype=int)
    known = np.zeros(256, dtype=bool)
    for m, xy in entries.items():
        centers[m] = xy
        known[m] = True

    def score(s):
        coords = np.rint(s[:, :3] * 255).astype(int)
        m = coords[:, 0]
        distance = np.abs(coords[:, 1:] - centers[m]).sum(1)
        return np.minimum(distance, 80) * 0.55 * known[m]

    return score


def train(args):
    torch.manual_seed(7654)
    rng = np.random.default_rng(581)
    env = KantoEnv(N)
    bank = Frontier(env, CAP)
    model = Scout().cuda()
    opt = torch.optim.AdamW(model.parameters(), lr=0.0005, fused=True)
    step_rng = torch.randint(1, 2**31 - 1, (N,), device="cuda", dtype=torch.int32)
    logp = torch.empty(N, device="cuda")
    value = torch.empty_like(logp)
    path = ROOT / args.name
    path.mkdir(exist_ok=True, parents=True)
    latest = path / "frontier.pt"
    if not latest.exists():
        data = torch.load(ROOT / "seed.pt", map_location="cuda", weights_only=True)
        assert data["root"] == START_SHA and data["rom"] == ROM_SHA
        model.pretrain(data["observations"], data["actions"])
        for k, v in env.buffers().items():
            v.copy_(data["machines"][k])
        init = np.where(env.senses[:, 9].cpu().numpy() > 0)[0][:KEEP]
        if len(init) != KEEP:
            raise RuntimeError("Insufficient deliveries")
        bank.save(to_gpu(np.arange(KEEP)), to_gpu(init), to_gpu(init + 1))
        meta = np.zeros((CAP, 160), np.float32)
        meta[:KEEP] = env.senses.cpu().numpy()[init]
        births = np.full(CAP, -1)
        visits = {}
        start = 0
        del data
    else:
        state = torch.load(latest, map_location="cuda", weights_only=True)
        check_bank(path, state, seeds=N, keep=KEEP)
        for k, v in bank.data.items():
            v.copy_(state["bank"][k])
        bank.ids.copy_(state["ids"])
        for k, v in env.buffers().items():
            v[:FIXED].copy_(state["roots"][k])
        births = state["births"].cpu().numpy()
        visits = state["visits"]
        meta = bank.data["senses"].cpu().numpy()
        model.load_state_dict(state["model"])
        opt.load_state_dict(state["opt"])
        start = state["gen"]
        torch.cuda.set_rng_state(state["rng"].cpu())
        rng.bit_generator.state = state["numpy"]
        step_rng.copy_(state["step_rng"])
        del state
    if args.revisit:
        # Reuse an earlier generation's self-generated frontier with the
        # current actor. Never rewind the node ID or the continuous lanes.
        previous = torch.load(args.revisit, map_location="cuda", weights_only=True)
        if previous["gen"] > start or previous["gen"] < CAP // KEEP:
            raise ValueError("Expected a full bank from an earlier checkpoint")
        check_bank(path, previous, seeds=N, keep=KEEP)
        for k, v in bank.data.items():
            v.copy_(previous["bank"][k])
        bank.ids.copy_(previous["ids"])
        births = previous["births"].cpu().numpy() + start - previous["gen"]
        meta = bank.data["senses"].cpu().numpy()
        del previous
    priority = hindsight(
        path, start, args.return_map, args.restore_hp, args.stable, args.transfer_map
    )
    if args.focus in ("rest", "refuel") and args.return_map is not None:
        arrival = hindsight(path, start, args.return_map, False, args.stable)
        heal = hindsight(path, start, args.return_map, True)

        def rest_priority(s):
            return arrival(s) + heal(s)

        priority = rest_priority

    dyna = KantoDyna() if args.dyna else None
    # Encourage trying more than one move against resistant opponents.
    # Discover the PP baseline by move ID from this bank, independent of slot.
    if args.focus in ("tactics", "sustain", "pressure"):
        base_pp = np.zeros(256, dtype=np.float32)
        np.maximum.at(base_pp, meta[:, 72:76].astype(int), meta[:, 76:80])

        def priority(s):
            pp = s[:, 76:80]
            spent = np.maximum(base_pp[s[:, 72:76].astype(int)] - pp, 0)
            diversity = 4.5 * (spent > 0).sum(1) - 0.2 * spent.sum(1)
            if args.focus == "sustain":
                # Marginal value increases when a move is close to depletion.
                # No move choice, PP restoration, or legal-action mask.
                diversity += 3.2 * np.log1p(pp).sum(1)
            return diversity

    if args.spread:
        priority = dispersal(path, start)
    if args.focus == "maze":
        # Distance to *any* well-explored tile on each floor in the prior
        # experiment. A step onto a new floor can otherwise be overvalued
        # indefinitely if the agent keeps revisiting a dead end.
        field = np.full((256, 256, 256), 6, dtype=np.uint8)
        indices = np.array([k for k, v in visits.items() if v >= 3], dtype=np.int64)
        field.reshape(-1)[indices & 0xFFFFFF] = 0
        for m in np.unique(indices >> 16 & 255):
            grid = field[m]
            for _ in range(6):
                np.minimum(grid[1:], grid[:-1] + 1, out=grid[1:])
                np.minimum(grid[:-1], grid[1:] + 1, out=grid[:-1])
                np.minimum(grid[:, 1:], grid[:, :-1] + 1, out=grid[:, 1:])
                np.minimum(grid[:, :-1], grid[:, 1:] + 1, out=grid[:, :-1])

        def component_novelty(s):
            m, x, y = np.rint(s[:, :3] * 255).astype(int).T
            unseen = field[m, x, y].astype(float)
            return unseen * (1.0 + 2 * (m == 60) + 4 * (m == 61))

        priority = component_novelty

    terminal = torch.zeros(T, N, dtype=torch.bool, device="cuda")
    obs = torch.empty((T + 1, N, 160), device="cuda")
    act = torch.empty((T, N), device="cuda", dtype=torch.uint8)
    lanes = to_gpu(np.arange(FIXED, N))
    for g in range(start, start + args.generations):
        filled = min((g + 1) * KEEP, CAP)
        b = meta[:filled]
        count = np.array([visits.get(int(k), 0) for k in tiles(b)])
        age = g - births[:filled]
        rank = (
            fitness(b, args.focus)
            + priority(b)
            + 3 / (1 + count / 8)
            - np.log1p(age) * 1.2
        )
        if args.focus == "explore":
            rank -= 1.8 * b[:, 3]
        else:
            rank += 2.0 * (age == 1)
        parents = np.concatenate(
            [
                np.argmax(rank + rng.gumbel(size=(n, len(rank))) * temp, axis=1)
                for n, temp in [(256, 0.65), (128, 1.7)]
            ]
        )
        indices = to_gpu(parents)
        torch.cuda.set_sync_debug_mode("error")
        bank.branch(indices, lanes)
        with torch.no_grad():
            noise = torch.randn((N, 2, 8), device="cuda")
            scale = torch.rand((N, 1), device="cuda")
            for t, a in enumerate(act):
                s = env.senses
                obs[t].copy_(s)
                logits = model(s)
                if args.focus in (
                    "care",
                    "tactics",
                    "sustain",
                    "attrition",
                    "pressure",
                    "rest",
                    "refuel",
                ):
                    logits = logits * 0.58
                if args.focus in ("gym", "duel", "leader"):
                    logits = logits * 0.78
                if dyna is not None:
                    logits += dyna.model(s).clamp(-3, 3) * 0.4
                perturb = torch.where(
                    s[:, 3:4].bool(),
                    noise[:, 1] * (1 + 3 * scale),
                    noise[:, 0] * (0.3 + 2.8 * scale),
                )
                head = torch.cat((logits + perturb, s[:, 3:4]), 1)
                sample_logprob(head, step_rng, a, logp, value)
                env.step(a)
                terminal[t].copy_(env.done)
            obs[-1].copy_(env.senses)
        # Positive reinforcement for useful combat, including multi-turn credits.
        good = (obs[-1, :, 80] - obs[0, :, 80]).clamp(0, 1) + 2 * (
            obs[-1, :, 81] - obs[0, :, 81]
        )
        w = obs[:-1, :, 3] * good
        model.learn(opt, obs[:-1].flatten(0, 1), act.flatten(), w.flatten())
        if dyna is not None:
            dyna.update(obs, act, terminal)
        torch.cuda.set_sync_debug_mode("default")
        if env.live.trapped.item():
            raise RuntimeError("Emulator trapped")
        finished = terminal.any().item()
        s = obs[:, FIXED:].cpu().numpy()
        f = s[-1]
        key = tiles(f)
        novelty = np.array([visits.get(int(k), 0) for k in key])
        score = (
            fitness(f, args.focus)
            + priority(f)
            + 4 / (1 + novelty / 4)
            + 0.06 * s[1:, :, 37].sum(0)
            + rng.gumbel(size=len(f)) * 0.4
        )
        if finished:
            # Retain a winning branch even if it ends mid-segment. Do not
            # start another generation or pass a reset edge to Dyna.
            score += (s[:, :, 141].max(0) > 0) * 1e6
        # Spread offspring across distinct tiles. Preserve some variants in battles.
        order = np.argsort(-score)
        _, first = np.unique(
            key[order] + (f[order, 56].astype(np.int64) << 32), return_index=True
        )
        elite = order[np.sort(first)[:KEEP]]
        if args.focus != "explore":
            # Preserve multiple policy variants at the same combat tile.
            elite = np.r_[order[:24], elite[~np.isin(elite, order[:24])]][:KEEP]
        if len(elite) < KEEP:
            elite = np.r_[elite, order[~np.isin(order, elite)][: KEEP - len(elite)]]
        for k in key:
            visits[int(k)] = visits.get(int(k), 0) + 1
        slots = ((g + 1) * KEEP + np.arange(KEEP)) % CAP
        ids = N + 1 + g * KEEP + np.arange(KEEP)
        parent_ids = bank.parents[to_gpu(elite + FIXED)].cpu()
        bank.save(to_gpu(slots), to_gpu(elite + FIXED), to_gpu(ids))
        births[slots] = g
        meta[slots] = f[elite]
        torch.save(
            dict(
                ids=torch.from_numpy(ids),
                parents=parent_ids,
                obs=torch.from_numpy(s[:, elite].copy()),
                actions=act[:, to_gpu(elite + FIXED)].cpu(),
            ),
            path / f"lineage-{g:05}.pt",
        )
        row = log_row(g, s, elite, ids)
        row["focus"] = args.focus
        if g == start:
            row["settings"] = {
                k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()
            }
        if dyna is not None:
            row["dyna"] = dyna.stats[:3].cpu().tolist()
            if row["dyna"][0]:
                raise RuntimeError("Kanto transition table full")
        print(json.dumps(row), flush=True)
        with (path / "train.jsonl").open("a") as out:
            print(json.dumps(row), file=out)
        if finished or g % 12 == 11 or g + 1 == start + args.generations:
            torch.save(
                dict(
                    gen=g + 1,
                    bank=bank.data,
                    ids=bank.ids,
                    roots={k: v[:FIXED].clone() for k, v in env.buffers().items()},
                    births=torch.from_numpy(births),
                    visits=visits,
                    model=model.state_dict(),
                    opt=opt.state_dict(),
                    rng=torch.cuda.get_rng_state(),
                    numpy=rng.bit_generator.state,
                    step_rng=step_rng,
                ),
                latest.with_suffix(".tmp"),
            )
            latest.with_suffix(".tmp").replace(latest)
        if finished:
            print(
                "Terminal segment at generation",
                g,
                "Hall of Fame lanes",
                torch.where(obs[:, :, 141].amax(0) > 0)[0].tolist(),
            )
            break
        if g % 12 == 11 and (path / "pause").exists():
            (path / "pause").unlink()
            break
        if g % 10 == 9 and g + 1 < start + args.generations:
            share_gpu()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--spread",
        action="store_true",
        help="Favor distance from the first observed map entry",
    )
    parser.add_argument(
        "--stable",
        action="store_true",
        help="Use modal transition contexts across the archive",
    )
    parser.add_argument(
        "--restore-hp",
        action="store_true",
        help="Use healing contexts instead of map transitions",
    )
    parser.add_argument(
        "--return-map",
        type=int,
        help="Reweight training parents near prior visits to this map",
    )
    parser.add_argument(
        "--transfer-map",
        type=int,
        help="Test previously observed healing contexts in another Center",
    )
    parser.add_argument(
        "--revisit",
        type=Path,
        help="Reuse a prior bank with the current actor and continuous lanes",
    )
    parser.add_argument(
        "--dyna",
        action="store_true",
        help="Fit a fresh empirical model and auxiliary neural head",
    )
    parser.add_argument(
        "--focus",
        default="explore",
        choices=(
            "explore",
            "combat",
            "forest",
            "trainers",
            "challenge",
            "recover",
            "care",
            "gym",
            "duel",
            "leader",
            "tactics",
            "rest",
            "refuel",
            "passage",
            "expedition",
            "caves",
            "depths",
            "maze",
            "fossil",
            "sustain",
            "attrition",
            "pressure",
            "exit",
            "daylight",
            "cascade",
        ),
    )
    parser.add_argument(
        "--bootstrap",
        action="store_true",
        help="Generate seed.pt from live parcel-policy rollouts and exit",
    )
    parser.add_argument("--name", default="scout")
    parser.add_argument("--generations", type=int, default=60)
    args = parser.parse_args()
    ROOT.mkdir(exist_ok=True, parents=True)
    if args.bootstrap:
        bootstrap()
    else:
        train(args)
