"""C.1 observations and human takeover for the live Blood CUDA machines."""

from __future__ import annotations

import ctypes as ct
import random
import time
from contextlib import contextmanager
from dataclasses import dataclass
from functools import cache

import torch
from torch import Tensor

from gbxcule.rl.blood_cuda import _lib, check, launch
from gbxcule.rl.blood_kanto_env import KantoEnv, cpu_phase, share_gpu
from gbxcule.rl.haunted_spec import OBS_SIZE


class GpuLease:
    """Drain the current queue at bounded intervals and yield the inherited lock."""

    def __init__(self):
        share_gpu()
        self.start = self.acquired = time.monotonic()
        self.wait = self.longest = 0.0

    def tick(self, force: bool = False):
        torch.cuda.synchronize()
        now = time.monotonic()
        held = now - self.acquired
        self.longest = max(held, self.longest)
        if force or held >= 1.5:
            share_gpu()
            self.acquired = time.monotonic()
            self.wait += self.acquired - now

    @contextmanager
    def offline(self):
        self.tick()
        start = time.monotonic()
        with cpu_phase():
            yield
        self.acquired = time.monotonic()
        self.wait += self.acquired - start

    @property
    def seconds(self):
        return time.monotonic() - self.start - self.wait


@cache
def _register_kernels():
    # Keep the optional Wave 1 entry points local to the haunted extension.
    p, u = ct.c_void_p, ct.c_uint32
    lib = _lib()
    lib.rl_haunted_v2c.argtypes = [p, u, p, p, p, p]
    lib.rl_haunted_reward.argtypes = [p, u, u, p, p, p, p, p, u]


def observe(
    ram: Tensor, prev: Tensor, released: Tensor, *, compact: bool = False
) -> Tensor:
    """Extract OBS_V1 or OBS_V2c from live memory on the current CUDA stream."""
    n = len(ram)
    check(ram, torch.uint8, (n, 16896))
    check(prev, torch.uint8, (n,))
    check(released, torch.uint8, (n,))
    out = ram.new_empty((n, OBS_SIZE))
    _register_kernels()
    launch("haunted_v2c" if compact else "haunted_obs", n, ram, prev, released, out)
    return out


@dataclass(frozen=True)
class Noise:
    sticky: float = 0.15
    gap: tuple[int, int] = (100, 300)
    length: tuple[int, int] = (10, 40)
    takeover: bool = False

    def __post_init__(self):
        if not 0 <= self.sticky <= 1:
            raise ValueError("Invalid sticky probability")
        if self.gap != (0, 0) and not 1 <= self.gap[0] <= self.gap[1] < 2**31:
            raise ValueError("Use positive inclusive gap bounds or (0,0)")
        if not 1 <= self.length[0] <= self.length[1] < 2**31:
            raise ValueError("Use positive inclusive length bounds")


DEFAULT_NOISE = Noise()
WAVE_NOISE = Noise(length=(10, 45), takeover=True)


class _Noise(ct.Structure):
    _fields_ = [
        *((name, ct.c_uint32) for name in ("min_gap", "max_gap", "min_len", "max_len")),
        ("sticky", ct.c_float),
        ("takeover", ct.c_uint32),
    ]


def lane_rng(seed: int, n: int) -> Tensor:
    return torch.tensor(
        [random.Random(seed + i).randrange(1, 2**31) for i in range(n)],
        dtype=torch.int32,
        device="cuda",
    )


class Injector:
    """One independent RNG stream and override state per machine."""

    def __init__(self, n: int, noise: Noise, seed: int):
        self.config = [
            (
                slice(None),
                ct.byref(
                    _Noise(*noise.gap, *noise.length, noise.sticky, noise.takeover)
                ),
            )
        ]
        self.state = torch.zeros((n, 7), dtype=torch.int32, device="cuda")
        self.state[:, 0] = lane_rng(seed, n)
        self.select = self.state[:, 6]
        self.prev, self.released, self.human, self.sticky, self.action = torch.zeros(
            (5, n), dtype=torch.uint8, device="cuda"
        ).unbind()

    def cohorts(self, profiles: list[Noise], seed: int):
        """Pair the same seed interval across equal-sized evaluation groups."""
        n, rem = divmod(len(self.state), len(profiles))
        if rem or not n:
            raise ValueError("Profiles must evenly partition the machines")
        self.config = [
            (
                slice(i * n, (i + 1) * n),
                ct.byref(_Noise(*p.gap, *p.length, p.sticky, p.takeover)),
            )
            for i, p in enumerate(profiles)
        ]
        self.state[:, 0] = lane_rng(seed, n).repeat(len(profiles))

    def apply(self, proposed: Tensor, reset: Tensor) -> Tensor:
        n = len(self.state)
        check(proposed, torch.uint8, (n,))
        check(reset, torch.bool, (n,))
        for idx, cfg in self.config:
            launch(
                "haunted_inject",
                len(self.state[idx]),
                cfg,
                self.state[idx],
                reset[idx],
                proposed[idx],
                self.prev[idx],
                self.released[idx],
                self.human[idx],
                self.sticky[idx],
                self.action[idx],
            )
        return self.action


class HauntedEnv:
    """Only obs goes to actors. Critic inputs and terminal telemetry stay separate.

    Rollouts may auto-reset completed lanes. Evaluation retains physical RAM
    and never restores. Human bursts pause the ghost's decision clock.
    """

    def __init__(
        self,
        n: int,
        *,
        seed: int,
        noise: Noise = DEFAULT_NOISE,
        limit: int = 2048,
        goal: str = "parcel",
        auto_reset: bool = True,
        rom: str = "red.gb",
        capture: int = 24,
        compact: bool = False,
    ):
        if not 1 <= capture <= 24:
            raise ValueError("Capture frame must be in [1,24]")
        self.capture, self.compact = capture, compact
        if goal not in ("parcel", "badge", "open", "kanto"):
            raise ValueError("Invalid goal")
        self.goal, self.auto_reset, self.n = goal, auto_reset, n
        self.machine = m = KantoEnv(n, max_steps=limit, rom=rom)
        self.noise = Injector(n, noise, seed)
        self.first = torch.ones_like(m.done)
        self.capture_at_end = torch.zeros_like(m.done)
        self.done, self.reward, self.critic = m.done, m.reward, m.senses
        self.last = torch.empty_like(self.critic)
        self.obs = self.latest = self._obs()
        if goal == "kanto":
            self.progress = m.history.new_zeros((n, 19))
            self.visited = torch.zeros_like(m.snow)
            self._post(None)

    def _obs(self) -> Tensor:
        return observe(
            self.machine.live.ram,
            self.noise.prev,
            self.noise.released,
            compact=self.compact,
        )

    def _post(self, action: Tensor | None, reset: Tensor | None = None):
        m = self.machine
        launch(
            "haunted_post",
            self.n,
            m.slots,
            m.limit,
            m.live.ram,
            m.base.start.ram,
            m.history,
            m.snow,
            action,
            m.senses,
            m.reward,
            m.done,
            reset,
        )

        if self.goal == "kanto":
            if reset is not None:
                self.progress.masked_fill_(reset[:, None], 0)
                self.visited.masked_fill_(reset[:, None], 0)
            launch(
                "haunted_reward",
                self.n,
                m.slots,
                self.progress,
                self.visited,
                m.senses,
                m.reward,
                reset,
                int(action is not None),
            )

    def step(self, proposed: Tensor):
        m, c = self.machine, self.noise
        action = c.apply(proposed, self.first)
        early = None
        if self.capture < 24:
            # Approximate the pipelined ROM scheduler. Continue holding the
            # same physical input across the split through frame eight.
            launch(
                "emulate",
                m.live.handle,
                action,
                None,
                self.capture,
                min(self.capture, 8),
            )
            early = self._obs()
            launch(
                "emulate",
                m.live.handle,
                action,
                None,
                24 - self.capture,
                max(0, 8 - self.capture),
            )
        else:
            m.base._emulate(action)
        self._post(action)
        self.last.copy_(m.senses)
        if self.goal == "parcel":
            m.done.logical_or_(m.senses[:, 9] > 0)
        elif self.goal == "badge":
            m.done.logical_or_((m.senses[:, 49].int() & 1) != 0)
        if self.auto_reset:
            self.first.copy_(m.done)
            launch(
                "restore",
                m.live.handle,
                m.base.start.handle,
                m.pixels,
                m.base.initial_pixels,
                m.done,
            )
            m.history.masked_fill_(m.done[:, None], 0)
            m.snow.masked_fill_(m.done[:, None], 0)
            c.prev.masked_fill_(m.done, 0)
            c.released.masked_fill_(m.done, 0)
            self._post(None, m.done)
        else:
            self.first.zero_()
        self.obs = self.latest = self._obs()
        if early is not None:
            # Human release and initial states bypass the pipelined sample.
            fresh = self.first | c.released.bool() | self.capture_at_end
            self.obs = torch.where(fresh[:, None], self.obs, early)
