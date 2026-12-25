"""Paired live Blood CUDA rollouts, independent RNG and private memory per lane."""

import numpy as np
import torch

from gbxcule.rl.blood_haunted_env import HauntedEnv
from gbxcule.rl.haunted_model import IntegerPolicy, integer_sample
from gbxcule.rl.haunted_spec import gumbel_table, load_checkpoint
from gbxcule.rl.haunted_training import advance
from tools.haunted_scaling.forks import archive
from tools.haunted_wave1.learn import COLUMNS
from tools.haunted_wave1.run import PROFILES, Swarm, branch, check_seeds

from . import ROOT, log

COLUMNS = (*COLUMNS, 97, 104, 109, 76, 77, 78, 79)


@torch.no_grad()
def rollout(args, lease):
    walk = args.mode == "walk"
    memory = None
    policy = h = seeds = table = new = new_seeds = None
    with lease.offline():
        if walk:
            w = archive("ram")[:, 8192:16384]
            badges = np.flatnonzero(np.diff(w[:, 0x1356].astype(int)) > 0) + 1
            low, high = 455, badges[3]
            valid = low + np.flatnonzero(w[low:high, 0x1057] == 0)
            rng = np.random.default_rng(args.seed)
            # Balance the occupancy of navigation and interaction screens.
            indices = np.sort(rng.choice(valid, size=args.trials))
        else:
            from .model import replay_state

            _, t = load_checkpoint(args.checkpoint)
            indices = np.repeat(args.starts, args.trials)
            check_seeds(args.seed, len(indices))
            memory = replay_state(t, indices)
        ids = np.tile(indices, 3)
    n = len(ids)
    torch.manual_seed(args.seed)
    lease.tick(True)
    env = HauntedEnv(
        n,
        seed=args.seed,
        goal="kanto",
        compact=True,
        auto_reset=False,
        limit=args.horizon,
        capture=20,
    )
    lease.tick(True)
    env.noise.cohorts(list(PROFILES.values()), args.seed)
    lease.tick(True)
    branch(env, ids)
    lease.tick(True)
    action = torch.randint(4, 8, (n,), device="cuda", dtype=torch.uint8)
    expert = torch.full_like(action, 255)
    if not walk:
        assert memory is not None
        policy = IntegerPolicy.load(args.checkpoint)
        lease.tick(True)
        h = torch.from_numpy(memory).cuda().repeat(3, 1)
        seeds = torch.arange(
            args.seed, args.seed + len(indices), device="cuda", dtype=torch.int32
        ).repeat(3)
        table = torch.tensor(
            gumbel_table(args.scale), device="cuda", dtype=torch.int32
        ).expand(n, -1)
    swarm = Swarm(n)
    samples = []
    lease.tick(True)
    start = lease.seconds
    for i in range(args.horizon):
        obs = env.obs
        if walk:
            action = torch.where(
                torch.rand(n, device="cuda") < 0.55,
                action,
                torch.randint_like(action, 4, 8),
            )
            proposed = torch.where(
                torch.rand(n, device="cuda") < 0.84,
                action,
                torch.randint_like(action, 1, 3),
            )
        else:
            assert (
                policy is not None
                and h is not None
                and seeds is not None
                and table is not None
            )
            logits, new, routes = policy(obs, h)
            proposed, new_seeds = integer_sample(logits, seeds, table)
            expert = routes[:, 0]
        s = env.critic[:, COLUMNS]
        env.step(proposed)
        c = env.noise
        if not walk:
            assert (
                h is not None
                and new is not None
                and seeds is not None
                and new_seeds is not None
            )
            h = advance(h, new, env)
            seeds = torch.where(c.human.bool(), seeds, new_seeds)
        samples.append(
            (
                obs,
                s,
                c.action.clone(),
                expert,
                ~c.human.bool(),
                c.sticky.clone(),
                env.reward.clone(),
                c.select.clone(),
            )
        )
        if i % 4 == 0:
            swarm.sample(i + 1, env, expert.int() if not walk else expert.int() - 256)
        lease.tick()
        if i % 128 == 127:
            print(i + 1, round((i + 1) * n / (lease.seconds - start)), flush=True)
    lease.tick(True)
    elapsed = lease.seconds - start
    assert not env.machine.live.trapped.item()
    trace = swarm.save(args.name, lease)
    arrays = []
    for col in zip(*samples, strict=True):
        arrays.append(torch.stack(col).cpu().numpy())
        lease.tick()
    end = env.critic[:, COLUMNS].cpu().numpy()
    with lease.offline():
        obs, s, act, route, active, sticky, reward, select = arrays
        s = np.concatenate((s, end[None]))
        np.savez(
            ROOT / f"{args.name}.npz",
            ids=ids,
            obs=obs,
            s=s,
            act=act,
            route=route,
            active=active,
            sticky=sticky,
            reward=reward,
            select=select,
        )
        results = {}
        for name, cols in zip(PROFILES, np.split(np.arange(n), 3), strict=True):
            summary = {}
            for idx in np.split(cols, 1 if walk else len(args.starts)):
                z = s[:, idx]
                maps = np.rint(z[:, :, 0] * 255).astype(int)
                mask = z[:, :, 5].astype(int)
                heals = (
                    (z[1:, :, 7] > z[:-1, :, 7])
                    & (z[1:, :, 7] == z[1:, :, 8])
                    & (z[1:, :, 8] == z[:-1, :, 8])
                    & (z[1:, :, 4] == 0)
                )
                restored = (
                    heals
                    & (maps[1:] == maps[:-1])
                    & (z[1:, :, 24:28].sum(2) > z[:-1, :, 24:28].sum(2))
                )
                menu = obs[:, idx]
                empty = (
                    (menu[:, :, 62] == 124)
                    & (menu[:, :, 72] == 124)
                    & (menu[:, :, 95:99] == 237).any(2)
                    & (menu[:, :, 53] == 246)
                    & (menu[:, :, 94] == 127)
                    & active[:, idx]
                )
                summary["all" if walk else str(ids[idx[0]])] = dict(
                    center={
                        int(m): int((restored & (maps[1:] == m)).any(0).sum())
                        for m in [58, 64, 89]
                    },
                    empty=int(empty.sum()),
                    on_empty=np.bincount(act[:, idx][empty], minlength=8).tolist(),
                    reach={
                        int(k): int((maps == k).any(0).sum()) for k in np.unique(maps)
                    },
                    badges=[
                        int(((mask & b > 0).any(0) & (mask[0] & b == 0)).sum())
                        for b in (1, 2, 4, 8)
                    ],
                    heals=int(heals.any(0).sum()),
                    acquired=[
                        int(((z[:, :, i] > 0).any(0) & (z[0, :, i] == 0)).sum())
                        for i in (21, 22, 23)
                    ],
                    wins=int((z[-1, :, 9] > 0).sum()),
                    mean_return=float(reward[:, idx].sum(0).mean()),
                )
            results[name] = summary
        log(
            name=args.name,
            kind=args.mode,
            hypothesis="Explore off-policy transitions through four badges"
            if walk
            else "Measure integer recovery under stickiness and takeover",
            config=vars(args),
            sps=n * args.horizon / elapsed,
            steps=n * args.horizon,
            peak_hold=lease.longest,
            trace=trace,
            rates=results,
            experts=np.bincount(route[active]).tolist() if not walk else None,
            human=int((~active).sum()),
            sticky=int(sticky.sum()),
            select=int(select.sum()),
        )
