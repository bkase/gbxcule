"""Batched emulator experiments, seeded stickiness and physical takeovers."""

import argparse
from pathlib import Path

import numpy as np
import torch

from gbxcule.rl.blood_haunted_env import WAVE_NOISE, HauntedEnv, Noise, observe
from gbxcule.rl.haunted_model import IntegerPolicy, integer_sample
from gbxcule.rl.haunted_spec import gumbel_table
from gbxcule.rl.haunted_training import advance
from tools.haunted_scaling.forks import restore

from . import ROOT, S4, log

PROFILES = {
    "clean": Noise(0, (0, 0)),
    "sticky": Noise(0.15, (0, 0)),
    "sabotage": WAVE_NOISE,
}
# Counterfactual episodes begin on genuine decision-boundary snapshots.
# Neither the index nor the scorer's state is passed to the actor.
BATTLES = (1047, 2047, 2905, 4559, 12766)
FIELDS = (
    "step",
    "map",
    "x",
    "y",
    "badges",
    "events",
    "expert_id",
    "sabotage_active",
    "action",
    "select",
    "sticky",
    "levels",
    "wins",
    "kos",
    "damage",
)


def arguments():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "mode", choices=("s4", "bandit", "train", "eval", "collect", "beyond")
    )
    p.add_argument("--name", required=True)
    p.add_argument("--seed", type=int, default=6801)
    p.add_argument("--trials", type=int, default=32)
    p.add_argument("--horizon", type=int, default=384)
    p.add_argument("--period", type=int, default=4)
    p.add_argument("--scale", type=float, default=0.016)
    p.add_argument("--checkpoint", type=Path, default=S4)
    p.add_argument("--capture", type=int, default=24)
    p.add_argument("--updates", type=int, default=3600)
    p.add_argument("--aggregate", nargs="*", default=[])
    p.add_argument("--native", nargs="*", default=[])
    p.add_argument("--resume")
    p.add_argument("--freeze-first", action="store_true")
    p.add_argument("--east", action="store_true")
    p.add_argument("--flee", action="store_true")
    p.add_argument("--conserve", action="store_true")
    p.add_argument("--refit", action="store_true")
    p.add_argument("--collisions", nargs="+", help="Limit refit to these recorded runs")
    p.add_argument("--rest", action="store_true")
    p.add_argument("--rage", action="store_true")
    p.add_argument("--detours", action="store_true")
    p.add_argument("--late", action="store_true", help="After the second badge")
    return p.parse_args()


def check_seeds(first, count):
    if not 1 <= first <= 65536 - count or count <= 0:
        raise ValueError("Every cartridge lane needs a nonzero 16-bit seed")


def branch(env, ids):
    m = env.machine
    restore(m.base, ids)
    m.history.zero_()
    m.snow.zero_()
    m.reward.zero_()
    m.done.fill_(True)
    env._post(None, m.done)
    m.done.zero_()
    env.first.fill_(True)
    env.noise.prev.zero_()
    env.noise.released.zero_()
    env.obs = env.latest = env._obs()


class Swarm:
    def __init__(self, n):
        self.lanes = torch.linspace(0, n - 1, min(n, 64), device="cuda").round().long()
        self.frames = []

    def sample(self, step, env, expert):
        s = env.last
        c = env.noise
        row = torch.stack(
            [
                torch.full_like(s[:, 0], step),
                *(s[:, :3] * 255).unbind(1),
                s[:, 49],
                s[:, 51],
                torch.where(c.human.bool(), -1, expert.int()),
                c.human,
                c.action,
                c.select,
                c.sticky,
                s[:, 53],
                s[:, 81],
                s[:, 86],
                s[:, 80],
            ],
            1,
        )
        self.frames.append(row[self.lanes].round().int())

    def save(self, name, lease):
        data = torch.stack(self.frames).cpu().numpy()
        lanes = self.lanes.cpu().numpy()
        file = ROOT / f"swarm_trace_{name}.npz"
        with lease.offline():
            with file.with_suffix(".tmp").open("wb") as f:
                np.savez_compressed(
                    f,
                    lane=lanes,
                    **dict(zip(FIELDS, data.transpose(2, 0, 1), strict=True)),
                )
            file.with_suffix(".tmp").replace(file)
        return str(file)


def battle(args, lease):
    from .tactics import Tactics

    bandit = args.mode == "bandit"
    arms = 4 if bandit else 1
    per = len(BATTLES) * arms * args.trials
    if not bandit:
        check_seeds(args.seed, per)
    n = per * len(PROFILES)
    ids = np.tile(np.repeat(BATTLES, args.trials * arms), len(PROFILES))
    env = HauntedEnv(
        n,
        seed=args.seed,
        compact=bandit,
        capture=args.capture,
        goal="kanto",
        auto_reset=False,
        limit=args.horizon,
    )
    env.noise.cohorts(list(PROFILES.values()), args.seed)
    lease.tick()
    branch(env, ids)
    rng = torch.arange(
        args.seed, args.seed + per, device="cuda", dtype=torch.int32
    ).repeat(3)
    table = torch.tensor(
        gumbel_table(args.scale), dtype=torch.int32, device="cuda"
    ).expand(n, -1)
    policy = IntegerPolicy.load(args.checkpoint) if not bandit else None
    teacher = Tactics(n)
    h = torch.empty(0, device="cuda")
    if policy:
        h = policy.initial(n)
        # Saturated teacher stage cells after the parcel gates have fired.
        h[:, -policy.cfg.d_model // 4 :] = 8
    arm = torch.arange(n, device="cuda") // args.trials % arms
    swarm = Swarm(n)
    lease.tick(True)
    start = lease.seconds
    samples = []
    active = torch.ones(n, device="cuda", dtype=torch.bool)
    score = env.critic.clone()
    returns = torch.zeros(n, device="cuda")
    for step in range(args.horizon):
        x = env.obs
        new, next_seed, diagnostic = h, rng, x
        if policy:
            raw, new, experts = policy(x, h)
            proposal, next_seed = integer_sample(raw, rng, table)
            expert = experts[:, 0]
        else:
            proposal = teacher.act(x, arm)
            expert = arm
        if not bandit:
            diagnostic = observe(
                env.machine.live.ram, env.noise.prev, env.noise.released, compact=True
            )
        env.step(proposal)
        c = env.noise
        if policy:
            h = advance(h, new, env)
            rng = torch.where(c.human.bool(), rng, next_seed)
        if step % args.period == 0:
            swarm.sample(step + 1, env, expert)
        samples.append(
            (
                diagnostic,
                c.action.clone(),
                expert,
                active & ~c.human.bool(),
                c.sticky.clone(),
            )
        )
        score = torch.where(active[:, None], env.last, score)
        returns += active * env.reward
        active = active & (score[:, 56] > 0)
        lease.tick()
    elapsed = lease.seconds - start
    assert not env.machine.live.trapped.item()
    path = swarm.save(args.name, lease)
    data = [torch.stack(col).cpu().numpy() for col in zip(*samples, strict=True)]
    score = score.cpu().numpy()
    rewards = returns.cpu().numpy()
    with lease.offline():
        obs, act, routes, valid, sticky = data
        if bandit:
            np.savez_compressed(
                ROOT / f"{args.name}.npz",
                obs=obs,
                act=act,
                arm=routes[0],
                valid=valid & ~sticky.astype(bool),
                returns=rewards,
                ids=ids,
            )
        result = {}
        for j, profile in enumerate(PROFILES):
            group = {}
            for i, anchor in enumerate(BATTLES):
                values = []
                for a in range(arms):
                    k = per * j + args.trials * (i * arms + a)
                    sl = slice(k, k + args.trials)
                    v = score[sl]
                    xx = obs[:, sl]
                    menus = (xx[:, :, 105] == 133) & (xx[:, :, 106] == 136)
                    moves = (xx[:, :, 95:99] == 237).any(2) & (xx[:, :, 62] == 124)
                    mask = valid[:, sl] & menus
                    values.append(
                        dict(
                            wins=int((v[:, 81] > 0).sum()),
                            max_level=int(v[:, 53].max()),
                            kos=int(v[:, 86].sum()),
                            damage=round(float(v[:, 80].mean()), 2),
                            return_mean=round(float(rewards[sl].mean()), 3),
                            move_buttons=np.bincount(
                                act[:, sl][moves & valid[:, sl]], minlength=8
                            ).tolist(),
                            fight_buttons=np.bincount(
                                act[:, sl][mask], minlength=8
                            ).tolist(),
                        )
                    )
                group[str(anchor)] = values
            result[profile] = group
        counts = np.bincount(routes[valid])
        log(
            name=args.name,
            mode=args.mode,
            config=vars(args) | {"checkpoint": str(args.checkpoint)},
            hypothesis="Cursor control and move choice improve battle returns"
            if bandit
            else "S4 avoids Fight or cannot confirm a damaging move",
            steps=n * args.horizon,
            sps=round(n * args.horizon / elapsed),
            max_hold=lease.longest,
            trace=path,
            rates=result,
            expert_share=(counts / counts.sum()).round(5).tolist() if policy else None,
        )


@torch.no_grad()
def run(args, lease):
    ROOT.mkdir(exist_ok=True, parents=True)
    if args.mode in ("s4", "bandit"):
        battle(args, lease)
    elif args.mode == "beyond":
        from .beyond import train

        train(args, lease)
    else:
        from .learn import rollout

        rollout(args, lease)
