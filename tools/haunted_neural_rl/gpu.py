"""Cooperatively scheduled live C.1 experience collection."""

import argparse
import fcntl
import os
import time
from contextlib import contextmanager
from pathlib import Path

import numpy as np
import torch

from gbxcule.rl import blood_cuda
from gbxcule.rl.blood_haunted_env import HauntedEnv
from gbxcule.rl.haunted_model import integer_sample
from gbxcule.rl.haunted_spec import gumbel_table, load_checkpoint
from tools.haunted_wave1.run import PROFILES
from tools.haunted_wave2 import DEFAULT
from tools.haunted_wave2.rollout import COLUMNS

from . import CHECKPOINT, HERE, ROOT, log
from .model import Memory, Policy, forward, recall, unpack

LOCK = Path("/tmp/t3-gb10-gpu.lock")
DATA = Path(os.getenv("WAVE1_DATA", "target")) / "haunted_h3"


class Lease:
    def __init__(self):
        self.peak = 0.0
        self.total = 0.0
        self.holds = 0

    @contextmanager
    def slice(self):
        with LOCK.open("a") as fd:
            fcntl.flock(fd, fcntl.LOCK_EX)
            self.start = time.monotonic()
            try:
                yield
            finally:
                try:
                    if torch.cuda.is_initialized():
                        torch.cuda.synchronize()
                finally:
                    elapsed = time.monotonic() - self.start
                    fcntl.flock(fd, fcntl.LOCK_UN)
                    self.total += elapsed
                    self.holds += 1
                    self.peak = max(self.peak, elapsed)
        if elapsed > 3:
            raise RuntimeError(f"GPU hold exceeded 3s: {elapsed}")
        time.sleep(0.025)

    def due(self):
        torch.cuda.synchronize()
        return time.monotonic() - self.start >= 0.16


@contextmanager
def experiment(name, hypothesis):
    lease = Lease()
    result = {}
    started = time.monotonic()
    try:
        with lease.slice():
            torch.cuda.init()
        yield lease, result
    except BaseException as exc:
        result.update(error=repr(exc))
        raise
    finally:
        log(
            name,
            hypothesis,
            peak_hold=lease.peak,
            holds=lease.holds,
            gpu_seconds=lease.total,
            wall_seconds=time.monotonic() - started,
            **result,
        )


def snapshots(ids):
    return {
        k: torch.from_numpy(np.load(DATA / f"{k}.npy", mmap_mode="r")[ids])
        for k in ("planes", "serial", "cart", "ram")
    }


def reset(lease, inputs, seed, horizon):
    blood_cuda.LIBRARY = Path("target/haunted_wave2_rl.so").resolve()
    with lease.slice():
        torch.manual_seed(seed)
        env = HauntedEnv(
            len(inputs["ram"]),
            seed=seed,
            goal="kanto",
            compact=True,
            auto_reset=False,
            limit=horizon,
            capture=20,
        )
    with lease.slice():
        env.noise.cohorts(list(PROFILES.values()), seed)
        m = env.machine
        for key, v in inputs.items():
            getattr(m.live, key).copy_(v.T if key == "planes" else v)
        m.base.keys.zero_()
        m.history.zero_()
        m.snow.zero_()
        m.reward.zero_()
        m.done.fill_(True)
        env._post(None, m.done)
        m.done.zero_()
        env.obs = env.latest = env._obs()
    return env


class Cabin(torch.nn.Module):
    """Run both the frozen prefix and the extension after a latch intervention."""

    def __init__(self, t, w):
        super().__init__()
        self.policy = Policy(t, w)

    def forward(self, x, bits):
        y, expert, state = self.policy(x, bits.to(torch.int8))
        return y, state, expert


@torch.no_grad()
def rollout(args):
    rng = np.random.default_rng(args.seed)
    if args.starts:
        anchors = np.repeat(args.starts, args.trials)
    else:
        anchors = np.sort(rng.integers(args.low, args.high, args.trials))
    ids = np.tile(anchors, 3)
    inputs = snapshots(ids)
    n = len(ids)
    hypothesis = "Sample empirical transitions around Cut, port and gym on GB10"
    model = init = probs = bias = None
    seeds = bits = table = draw = new = combat = proposals = None
    if args.population and not args.policy:
        raise ValueError("Population search requires a trained policy")
    if args.cabin:
        if args.policy or args.freeze_bits:
            raise ValueError("Cabin interventions use the full release policy")
        # Replay the same native teaching observation in both arms. Erase
        # just two bytes in the control. Future writes remain enabled.
        t = load_checkpoint(DEFAULT)[1]
        w = dict(np.load(CHECKPOINT / "memory.npz"))
        w.update(np.load(CHECKPOINT / "gates.npz"))
        z = np.load(HERE / "probes.npz")
        h = forward(t, w, z["captain"][0], z["old"])[2]
        assert h[:2].any()
        if args.cabin == "erase":
            h[:2] = 0
        model = Cabin(t, w)
        init = np.repeat(h[None], n, axis=0)
        hypothesis = (
            f"Paired post-Cut cabin intervention, {args.cabin} the two latch bytes"
        )
    elif args.policy:
        path = (
            CHECKPOINT / "memory.npz"
            if args.policy == "release"
            else ROOT / f"{args.policy}.npz"
        )
        w = dict(np.load(path))
        model = Memory(w)
        hypothesis = "Evaluate associative recall and collect on-policy corrections"
        # Restore the private code exclusively by replaying past screens.
        x = np.load(Path(os.environ["W2"]) / "hist.npz")["x"]
        code = int(w["initial"])
        codes = {}
        for i in range(26426, int(ids.max()) + 1):
            codes[i] = code
            code = recall(w, x[i], unpack(code))[2]
        init = unpack([codes[i] for i in ids])
        if args.freeze_bits:
            hypothesis = "Hold the initial memory fixed during a paired live rollout"
    if args.population:
        # Parameter-space exploration around the current combat head. Pair
        # all candidates across the same three physical noise distributions.
        probs = rng.dirichlet(
            [1.1, 4, 0.3, 0.001, 1, 0.4, 0.05, 0.001], size=len(anchors)
        )
        bias = np.log(probs.clip(1e-6)) * (1 / 0.17)
        hypothesis = "Cross-entropy RL on the gym reward under three noise profiles"
    with experiment(args.name, hypothesis) as (lease, result):
        env = reset(lease, inputs, args.seed, args.horizon)
        with lease.slice():
            if model is not None:
                assert init is not None
                model.cuda()
                if bias is not None:
                    proposals = torch.tensor(bias, device="cuda").float().repeat(3, 1)
                bits = torch.tensor(init, device="cuda", dtype=torch.float32)
                seeds = torch.arange(
                    args.seed,
                    args.seed + len(anchors),
                    device="cuda",
                    dtype=torch.int32,
                ).repeat(3)
                table = torch.tensor(
                    gumbel_table(0.17), device="cuda", dtype=torch.int32
                ).expand(n, -1)
            direction = torch.randint(4, 8, (n,), dtype=torch.uint8, device="cuda")
            if args.population:
                combat = torch.tensor(args.population, device="cuda")
        start = lease.total
        samples = []
        while len(samples) < args.horizon:
            with lease.slice():
                while len(samples) < args.horizon:
                    x, s = env.obs, env.critic[:, COLUMNS]
                    direction = torch.where(
                        torch.rand(n, device="cuda") < 0.45,
                        direction,
                        torch.randint_like(direction, 4, 8),
                    )
                    a = torch.where(
                        torch.rand(n, device="cuda") < 0.75,
                        direction,
                        torch.randint_like(direction, 1, 3),
                    )
                    if model is not None:
                        assert (
                            seeds is not None and table is not None and bits is not None
                        )
                        y, new, expert = model(x, bits)
                        if proposals is not None:
                            assert combat is not None
                            mask = torch.isin(expert, combat)
                            y = torch.where(mask[:, None], proposals, y)
                        a, draw = integer_sample(y, seeds, table)
                    aux = env.machine.live.ram[:, 8192 + 0x1773].clone()
                    env.step(a)
                    c = env.noise
                    if model is not None:
                        assert (
                            bits is not None
                            and seeds is not None
                            and draw is not None
                            and new is not None
                        )
                        seeds = torch.where(c.human.bool(), seeds, draw)
                        if not args.freeze_bits:
                            bits = torch.where(c.human.bool()[:, None], bits, new)
                    samples.append(
                        (
                            x,
                            s,
                            c.action.clone(),
                            env.reward.clone(),
                            c.human.clone(),
                            c.sticky.clone(),
                            c.select.clone(),
                            aux,
                        )
                    )
                    if lease.due():
                        break
        elapsed = lease.total - start
        result.update(
            sps=n * len(samples) / elapsed, steps=n * len(samples), config=vars(args)
        )
        with lease.slice():
            assert not env.machine.live.trapped.item()
            end = env.critic[:, COLUMNS].cpu().numpy()
        arrays = {}
        for name, col in zip(
            ("obs", "s", "act", "reward", "human", "sticky", "select", "gym"),
            zip(*samples, strict=True),
            strict=True,
        ):
            with lease.slice():
                arrays[name] = torch.stack(col).cpu().numpy()
        arrays["s"] = np.concatenate((arrays["s"], end[None]))
        ROOT.mkdir(parents=True, exist_ok=True)
        if probs is not None:
            arrays["probabilities"] = np.tile(probs, (3, 1))
        np.savez(ROOT / f"{args.name}.npz", ids=ids, **arrays)
        maps = np.rint(arrays["s"][:, :, 0] * 255).astype(int)
        result.update(
            reached={int(m): int((maps == m).any(0).sum()) for m in np.unique(maps)},
            human=int(arrays["human"].sum()),
            select=int(arrays["select"].sum()),
            switched=int((arrays["gym"] & 1).any(0).sum()),
            thunder=int((arrays["s"][:, :, 5].astype(int) & 4).any(0).sum()),
            returns=float(arrays["reward"].sum(0).mean()),
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("name")
    p.add_argument("--policy")
    p.add_argument("--cabin", choices=["retain", "erase"])
    p.add_argument("--freeze-bits", action="store_true")
    p.add_argument("--population", type=int, nargs="+")
    p.add_argument("--seed", type=int, default=5471)
    p.add_argument("--starts", nargs="+", type=int)
    p.add_argument("--low", type=int, default=26426)
    p.add_argument("--high", type=int, default=27843)
    p.add_argument("--trials", type=int, default=192)
    p.add_argument("--horizon", type=int, default=192)
    rollout(p.parse_args())
