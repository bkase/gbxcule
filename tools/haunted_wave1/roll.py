"""Integer-only rollouts from independent RL archive curriculum starts."""

import numpy as np
import torch

from gbxcule.rl.blood_haunted_env import HauntedEnv
from gbxcule.rl.haunted_model import IntegerPolicy, integer_sample
from gbxcule.rl.haunted_spec import gumbel_table, load_checkpoint
from gbxcule.rl.haunted_training import advance

from . import ROOT, log
from .critic import history
from .learn import COLUMNS
from .run import PROFILES, Swarm, branch, check_seeds
from .student import features

STARTS = (460, 894, 1762, 2357, 2467, 2905, 4297, 4559, 5696, 8641, 12766)
LATE_STARTS = (
    12766,
    13224,
    13263,
    13271,
    13591,
    14665,
    16815,
    17722,
    17802,
    18570,
    20384,
)


def private(t, x):
    # Reconstruct the memory writes from the preceding screens.
    z = features(t, x, -1)
    hits = z[:, [108, 109, 120, 121, 122]] > -127
    if t["enc_scale"][115]:
        hits = np.column_stack((hits, z[:, 115] < 127))
    return np.maximum.accumulate(hits, axis=0)


@torch.no_grad()
def evaluate(args, lease):
    with lease.offline():
        cfg, t = load_checkpoint(args.checkpoint)
        assert cfg.compact
        starts = LATE_STARTS if args.late else STARTS
        check_seeds(args.seed, len(starts) * args.trials)
        x, _, _, _ = history(3 if args.late else 2)
        latches = private(t, x)
        ids = np.tile(np.repeat(starts, args.trials), len(PROFILES))
        print(
            "start gates",
            latches[np.array(starts) - 1].astype(int).tolist(),
            flush=True,
        )
    n = len(ids)
    env = HauntedEnv(
        n,
        seed=args.seed,
        goal="kanto",
        compact=True,
        auto_reset=False,
        limit=args.horizon,
        capture=args.capture,
    )
    env.noise.cohorts(list(PROFILES.values()), args.seed)
    lease.tick(True)
    branch(env, ids)
    lease.tick()
    policy = IntegerPolicy.load(args.checkpoint)
    h = policy.initial(n)
    h[:, 118 : 118 + latches.shape[1]] = torch.tensor(
        latches[ids - 1] * 8, dtype=torch.int8, device="cuda"
    )
    rng = torch.arange(
        args.seed, args.seed + n // 3, device="cuda", dtype=torch.int32
    ).repeat(3)
    table = torch.tensor(
        gumbel_table(args.scale), dtype=torch.int32, device="cuda"
    ).expand(n, -1)
    swarm = Swarm(n)
    samples = []
    lease.tick(True)
    start = lease.seconds
    for step in range(args.horizon):
        obs = env.obs
        raw, new, routes = policy(obs, h)
        a, seed = integer_sample(raw, rng, table)
        s = env.critic[:, COLUMNS]
        env.step(a)
        h = advance(h, new, env)
        c = env.noise
        rng = torch.where(c.human.bool(), rng, seed)
        samples.append(
            (
                obs,
                s,
                c.action.clone(),
                routes[:, 0],
                ~c.human.bool(),
                c.sticky.clone(),
                env.reward.clone(),
            )
        )
        if step % args.period == 0:
            swarm.sample(step + 1, env, routes[:, 0])
        lease.tick()
        if step % 128 == 127:
            print(
                "step",
                step + 1,
                "SPS",
                round((step + 1) * n / (lease.seconds - start)),
                flush=True,
            )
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
        obs, s, act, route, active, sticky, reward = arrays
        s = np.concatenate((s, end[None]))
        np.savez_compressed(
            ROOT / f"{args.name}.npz",
            ids=ids,
            obs=obs,
            s=s,
            act=act,
            route=route,
            active=active,
            sticky=sticky,
            reward=reward,
        )
        maps = (s[:, :, 0] * 255).round().astype(int)
        results = {}
        for profile, block in zip(PROFILES, np.split(np.arange(n), 3), strict=True):
            summary = {}
            for idx in np.split(block, len(starts)):
                m = maps[:, idx]
                score = s[:, idx]
                badge = score[:, :, 5].astype(int)
                summary[str(ids[idx[0]])] = dict(
                    reach={
                        k: int((m == k).any(0).sum())
                        for k in (
                            13,
                            51,
                            2,
                            58,
                            54,
                            14,
                            15,
                            59,
                            60,
                            61,
                            3,
                            64,
                            65,
                            35,
                            36,
                            88,
                        )
                        if (m == k).any()
                    },
                    gains=[
                        int(
                            (((badge & bit) > 0).any(0) & ((badge[0] & bit) == 0)).sum()
                        )
                        for bit in (1, 2)
                    ],
                    max_level=int(score[:, :, 6].max()),
                    wins=int((score[-1, :, 9] > 0).sum()),
                    heals=int((score[-1, :, 10] > 0).sum()),
                    kos=int(score[-1, :, 11].sum()),
                    mean_return=round(float(reward[:, idx].sum(0).mean()), 3),
                )
            results[profile] = summary
        counts = np.bincount(route[active], minlength=cfg.n_experts)
        log(
            name=args.name,
            hypothesis="Measure integer recovery after perturbation",
            config=vars(args) | {"checkpoint": str(args.checkpoint)},
            trace=trace,
            steps=n * args.horizon,
            sps=round(n * args.horizon / elapsed),
            max_hold=lease.longest,
            expert_share=(counts / counts.sum()).round(5).tolist(),
            rates=results,
            human=int((~active).sum()),
            sticky=int(sticky.sum()),
        )
