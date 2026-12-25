"""Explore real transitions off the successful RL distribution."""

import numpy as np
import torch

from gbxcule.rl.blood_haunted_env import HauntedEnv
from tools.haunted_scaling.forks import archive

from . import ROOT, log
from .run import Swarm, branch

COLUMNS = (
    0,
    1,
    2,
    32,
    56,
    49,
    53,
    54,
    55,
    81,
    83,
    86,
    51,
    37,
    40,
    38,
    41,
    72,
    73,
    74,
    75,
)


def collect(args, lease):
    n = args.trials
    with lease.offline():
        w = archive("ram")[:, 8192:16384]
        badges = np.flatnonzero(np.diff(w[:, 0x1356].astype(int)) > 0) + 1
        lo, hi = (badges[1], badges[2]) if args.late else (455, badges[1])
        ids = lo + np.flatnonzero(w[lo : hi + 1, 0x1057] == 0)
        rng = np.random.default_rng(args.seed)
        ids = rng.choice(ids, size=n, replace=True)
        ids.sort()
    env = HauntedEnv(
        n,
        seed=args.seed,
        goal="kanto",
        compact=True,
        auto_reset=False,
        limit=args.horizon,
    )
    lease.tick(True)
    branch(env, ids)
    lease.tick()
    start = lease.seconds
    samples = []
    swarm = Swarm(n)
    torch.manual_seed(args.seed)
    d = torch.randint(4, 8, (n,), device="cuda", dtype=torch.uint8)
    for i in range(args.horizon):
        x, s = env.obs, env.critic[:, COLUMNS]
        d = torch.where(
            torch.rand(n, device="cuda") < 0.55, d, torch.randint_like(d, 4, 8)
        )
        a = torch.where(
            torch.rand(n, device="cuda") < 0.84, d, torch.randint_like(d, 1, 3)
        )
        env.step(a)
        samples.append((x, s, env.noise.action.clone(), env.reward.clone()))
        if i % args.period == 0:
            swarm.sample(i + 1, env, torch.full_like(d, -1, dtype=torch.int))
        lease.tick()
    elapsed = lease.seconds - start
    assert not env.machine.live.trapped.item()
    trace = swarm.save(args.name, lease)
    x, s, a, r = [torch.stack(c).cpu().numpy() for c in zip(*samples, strict=True)]
    end = env.critic[:, COLUMNS].cpu().numpy()
    with lease.offline():
        s = np.concatenate((s, end[None]))
        np.savez_compressed(
            ROOT / f"{args.name}.npz", ids=ids, obs=x, s=s, act=a, reward=r
        )
        log(
            name=args.name,
            hypothesis="Sticky random walks expand archive coverage",
            steps=n * args.horizon,
            sps=round(n * args.horizon / elapsed),
            seed=args.seed,
            interval=[int(lo), int(hi)],
            lanes=n,
            horizon=args.horizon,
            trace=trace,
            max_hold=lease.longest,
            persist=0.55,
            walk=0.84,
            sticky=0.15,
            locations=len(np.unique(s[:, :, :3].reshape(-1, 3), axis=0)),
            maps=np.unique(np.rint(s[:, :, 0] * 255).astype(int)).tolist(),
            total_return=float(r.sum()),
        )


def rollout(args, lease):
    if args.mode == "collect":
        collect(args, lease)
    else:
        from .student import train

        train(args, lease)
