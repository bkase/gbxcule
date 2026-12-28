"""Export fixtures, check a native update, or measure the graphed PyTorch control.

Only the control and reference subcommands use CUDA. The Blood trainer does
not import this module or require its fixtures for regular training.
"""

from __future__ import annotations

import argparse
import importlib.metadata
import json
import os
import resource
import shutil
import signal
import time
from pathlib import Path

import numpy as np
import torch
from rl_train_blood_parcel import SharedGPU

from gbxcule.rl.blood_cuda import fused_gae, launch, ppo_gradient, sample_logprob
from gbxcule.rl.blood_parcel_env import BloodPokeredParcelEnv
from gbxcule.rl.blood_ppo import PPO, BloodPPO, FastDualLobeActorCritic

ROOT = Path("target")
WEIGHTS = ROOT / "ppo_weights.bin"
FIXTURE = ROOT / "ppo_batch.bin"
EXPECTED = ROOT / "ppo_reference.bin"
ACTUAL = ROOT / "ppo_native.bin"
SNAPSHOT = ROOT / "ppo_diverged.bin"
BATCH = 16384
SEED = 1234
STATE = "states/rl_oak_parcel/start.state"


class BenchmarkGPU(SharedGPU):
    """Bound each GPU turn in the benchmark, including the final drain."""

    def __init__(self):
        super().__init__()
        self.guarded = "GB_PPO_GUARD" in os.environ
        if self.guarded:
            signal.alarm(3)

    def pause(self):
        if not self.guarded:
            return super().pause()
        mode = torch.cuda.get_sync_debug_mode()
        try:
            torch.cuda.set_sync_debug_mode(0)
            torch.cuda.synchronize()
            signal.alarm(0)
            super().pause()
            signal.alarm(3)
        finally:
            torch.cuda.set_sync_debug_mode(mode)


def write(path, *tensors):
    with path.open("wb") as out:
        for t in tensors:
            t.detach().cpu().contiguous().numpy().tofile(out)


def prepare():
    ROOT.mkdir(exist_ok=True)
    # Stage only the two NVIDIA libraries. This keeps native runs free of
    # Python and avoids different BF16 split-K heuristics across toolkits.
    vendor = importlib.metadata.distribution("nvidia-cublas")
    libs = ROOT / "cublas-13.0"
    libs.mkdir(exist_ok=True)
    for name in ("libcublas.so.13", "libcublasLt.so.13"):
        src = Path(str(vendor.locate_file("nvidia/cu13/lib"))) / name
        shutil.copyfile(src, libs / name)
    torch.manual_seed(SEED)
    model = FastDualLobeActorCritic()
    write(WEIGHTS, *model.parameters())
    snapshot = ROOT / "blood_diverged.pt"
    if snapshot.exists():
        vectors = torch.load(snapshot, map_location="cpu", weights_only=True, mmap=True)
        for key, width in (
            ("planes", 60),
            ("ram", 16896),
            ("cart", 32768),
            ("serial", 1024),
        ):
            v = vectors[key]
            assert v.shape == (32768, width)
            assert v.dtype == (torch.int32 if key == "planes" else torch.uint8)
        write(SNAPSHOT, *(vectors[k] for k in ("planes", "ram", "cart", "serial")))


def mixed_batch(model):
    """Exercise both heads, terminals, saturated ratios and gradient clipping."""
    n = BATCH
    pixels = torch.randint(256, (n, 1, 72, 20), device="cuda", dtype=torch.uint8)
    senses = torch.rand((n, 48), device="cuda")
    senses[:, 39].round_()
    head, _ = model(pixels, senses)
    actions = torch.empty(n, device="cuda", dtype=torch.uint8)
    logp = torch.empty(n, device="cuda")
    values = torch.empty_like(logp)
    rng = torch.randint(1, 2**31, (n,), device="cuda", dtype=torch.int32)
    sample_logprob(head.detach(), rng, actions, logp, values)
    logp.add_(torch.linspace(-0.6, 0.6, n, device="cuda"))
    rewards = torch.randn(16, n // 16, device="cuda") + 0.5
    done = torch.rand_like(rewards) < 0.1
    return (
        pixels,
        senses,
        actions,
        logp,
        rewards,
        values.view_as(rewards),
        done,
        values[-rewards.shape[1] :],
        head,
    )


def reference(live=False):
    gpu = BenchmarkGPU()
    torch.manual_seed(SEED)
    cfg = PPO(steps=16)
    if live:
        env = BloodPokeredParcelEnv("red.gb", STATE, BATCH // cfg.steps)
        ppo = BloodPPO(env, cfg)
        set_rng(ppo)
        ppo.capture()
        gpu.pause()
        assert ppo.rollout_graph is not None
        ppo.rollout_graph.replay()
        assert not env.live.trapped.item()
        model, opt = ppo.model, ppo.optimizer
        opt.zero_grad(set_to_none=True)
        pixels, senses = ppo.pixels[:-1].flatten(0, 1), ppo.senses[:-1].flatten(0, 1)
        actions, logp = ppo.actions.flatten(), ppo.logp.flatten()
        rewards, values, done = ppo.rewards, ppo.values, ppo.dones
        adv, ret = ppo.adv, ppo.returns
        with torch.no_grad():
            final, _ = model(ppo.pixels[-1], ppo.senses[-1])
            bootstrap = final[:, 8].contiguous()
        head, _ = model(pixels, senses)
    else:
        model = FastDualLobeActorCritic().cuda()
        opt = torch.optim.AdamW(
            model.parameters(), lr=cfg.lr, weight_decay=0, fused=True, capturable=True
        )
        gpu.pause()
        pixels, senses, actions, logp, rewards, values, done, bootstrap, head = (
            mixed_batch(model)
        )
        adv, ret = fused_gae(rewards, values, done, bootstrap)
    write(WEIGHTS, *model.parameters())
    write(FIXTURE, pixels, senses, actions, logp, rewards, values, done, bootstrap)
    stats = torch.zeros(5, device="cuda")
    grad = ppo_gradient(
        head,
        actions,
        logp,
        adv.flatten(),
        ret.flatten(),
        stats,
        clip=cfg.clip,
        value_coef=cfg.value_coef,
        entropy_coef=cfg.entropy_coef,
    )
    head.backward(grad)
    params = list(model.parameters())
    grads = [p.grad for p in params if p.grad is not None]
    assert len(grads) == len(params)
    raw = torch.cat([g.flatten() for g in grads])
    norm = torch.nn.utils.clip_grad_norm_(params, cfg.grad_clip, foreach=True)
    if not live:
        assert norm.item() > cfg.grad_clip and 0 < stats[3].item() < 1
    opt.step()
    write(EXPECTED, adv, ret, head, stats, raw, *grads, *params)
    print(json.dumps(dict(grad_norm=norm.item(), losses=stats.tolist())))


def compare():
    count = WEIGHTS.stat().st_size // 4
    sizes = [BATCH, BATCH, BATCH * 9, 5, count, count, count]

    def read(path):
        data = np.fromfile(path, np.float32)
        assert len(data) == sum(sizes) and np.isfinite(data).all()
        return np.split(data, np.cumsum(sizes)[:-1])

    ref, got = read(EXPECTED), read(ACTUAL)
    delta = [np.abs(a - b) for a, b in zip(got, ref, strict=True)]
    adv, ret, *delta = delta
    head = delta[0].reshape(BATCH, 9)
    errors = dict(
        advantages=adv.max(),
        returns=ret.max(),
        logits=head[:, :8].max(),
        values=head[:, 8].max(),
        policy=delta[1][0],
        value=delta[1][1],
        entropy=delta[1][2],
        clip_fraction=delta[1][3],
        kl=delta[1][4],
        raw_grad=delta[2].max(),
        clipped_grad=delta[3].max(),
        weights=delta[4].max(),
    )
    print(json.dumps(errors, default=float))
    assert adv.max() <= 1e-6 and ret.max() <= 1e-6
    assert np.max(head) <= 1e-5
    assert np.max(delta[1]) <= 2e-5
    assert np.max(delta[2]) <= 1e-5 and np.max(delta[3]) <= 1e-5
    assert np.max(delta[4]) <= 2e-6


def restore(ppo):
    env, n = ppo.env, ppo.n
    with SNAPSHOT.open("rb") as f:
        for dst in (env.live.planes.T, env.ram, env.live.cart, env.live.serial):
            size = dst.element_size() * dst.shape[1]
            for j in range(0, n, 1024):
                block = dst[j : j + 1024]
                raw = bytearray(f.read(size * len(block)))
                block.copy_(torch.frombuffer(raw, dtype=dst.dtype).view_as(block))
            f.seek((32768 - n) * size, 1)
    # One untimed post-only observation refresh, with NOOP and no emulation.
    p, s = ppo.pixels[0], ppo.senses[0]
    a, r, d = ppo.actions[0].zero_(), ppo.rewards[0], ppo.dones[0]
    launch("render", env.live.handle, p)
    launch(
        "post",
        env.cfg,
        env.ram,
        env.start.ram,
        env.episodes,
        env.snow,
        a,
        s,
        r,
        d,
        env.stats,
        env.total_reward,
        env.last,
    )
    launch("restore", env.live.handle, env.start.handle, p, env.initial_pixels, d)


class FrozenObservationEnv(BloodPokeredParcelEnv):
    def step(self, *args, **kwargs):
        # Sampling and GAE still run. Prepopulated transitions stay in place.
        pass


def set_rng(ppo):
    ppo.rng.copy_((torch.arange(ppo.n, device="cuda") + SEED) * 2654435761)


def control(args):
    start = int(os.environ["GB_PPO_START_NS"])
    gpu = BenchmarkGPU()
    torch.manual_seed(SEED)
    torch.set_num_threads(1)
    torch.cuda.init()
    n, t = args.num_envs, args.steps
    cls = FrozenObservationEnv if args.isolated else BloodPokeredParcelEnv
    env = cls("red.gb", STATE, n)
    ppo = BloodPPO(env, PPO(steps=t))
    set_rng(ppo)
    if args.diverged:
        gpu.pause()
        restore(ppo)
    if args.isolated:
        # Leave inputs, deterministic rewards and terminal flags in place.
        ppo.pixels[1:].copy_(ppo.pixels[0])
        ppo.senses[1:].copy_(ppo.senses[0])
        i = torch.arange(t * n, device="cuda").view(t, n)
        ppo.rewards.copy_((i % 13 - 6).float() / 128)
        del i
    ppo.capture(segment_steps=args.segment_steps or None)
    profile = "GB_PPO_PROFILE" in os.environ
    first = None
    last_yield = 0
    for j in range(args.iterations + args.warmup):
        # The entire four-replay isolated case fits in one short GPU turn.
        if not args.isolated or time.monotonic() - last_yield > 1.8:
            gpu.pause()
            last_yield = time.monotonic()
        wait = gpu.wait
        torch.cuda.set_sync_debug_mode("error")
        begin = time.perf_counter_ns()
        if profile:
            torch.cuda.nvtx.range_push("torch PPO enqueue")
        metrics = ppo.iteration(between_segments=gpu.pause)
        if profile:
            torch.cuda.nvtx.range_pop()
        torch.cuda.set_sync_debug_mode(0)
        data = metrics.cpu().tolist()
        active = time.perf_counter_ns() - begin - round(1e9 * (gpu.wait - wait))
        if first is None:
            first = time.time_ns() - start - round(1e9 * gpu.wait)
        assert data[-1] == 0 and np.isfinite(data).all()
        if j < args.warmup:
            continue
        sps = n * t * 1e9 / active
        row = dict(
            engine="torch",
            n=n,
            steps=t,
            iteration=j,
            isolated=args.isolated,
            diverged=args.diverged,
            active_ns=active,
            first_ns=first,
            sps=sps,
            fps=sps * (0 if args.isolated else 24),
            gpu_bytes=torch.cuda.max_memory_allocated(),
            reserved=torch.cuda.max_memory_reserved(),
            rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
            trapped=data[-1],
            resets=data[7],
            reward=data[4],
            policy=data[0],
            value=data[1],
            entropy=data[2],
            explained=data[-4],
        )
        print(json.dumps(row), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=["prepare", "reference", "compare", "control"])
    parser.add_argument("--num-envs", type=int, default=1024)
    parser.add_argument("--steps", type=int, default=16)
    parser.add_argument("--iterations", type=int, default=1)
    parser.add_argument("--warmup", type=int, default=0)
    parser.add_argument("--segment-steps", type=int, default=0)
    parser.add_argument("--isolated", action="store_true")
    parser.add_argument("--diverged", action="store_true")
    parser.add_argument(
        "--live", action="store_true", help="verify a full live rollout"
    )
    options = parser.parse_args()
    if options.live:
        FIXTURE = ROOT / "ppo_live_batch.bin"
        EXPECTED = ROOT / "ppo_live_reference.bin"
        ACTUAL = ROOT / "ppo_live_native.bin"
    if options.mode == "control":
        control(options)
    elif options.mode == "reference":
        reference(options.live)
    else:
        {"prepare": prepare, "compare": compare}[options.mode]()
    if "GB_PPO_GUARD" in os.environ:
        signal.alarm(0)
