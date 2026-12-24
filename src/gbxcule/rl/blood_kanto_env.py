"""Persistent, stream-ordered Red machines for exploration and evaluation."""

from __future__ import annotations

import fcntl
import hashlib
import time
from contextlib import contextmanager
from pathlib import Path

import torch
from torch import Tensor

from gbxcule.rl.blood_cuda import check, launch
from gbxcule.rl.blood_parcel_env import (
    FEATURES as PARCEL_FEATURES,
)
from gbxcule.rl.blood_parcel_env import PIXELS, BloodPokeredParcelEnv
from gbxcule.rl.blood_parcel_eval import START

ITEMS = (
    "parcel",
    "ticket",
    "scope",
    "flute",
    "teeth",
    "card_key",
    "secret_key",
    "fossil",
    "hm01",
    "hm02",
    "hm03",
    "hm04",
    "hm05",
)
SKILLS = ("cut", "surf", "strength", "flash")
STORY = (
    *ITEMS,
    *SKILLS,
    "delivery",
    "pokedex",
    "snorlax12",
    "snorlax16",
    "silph_giovanni",
    "lorelei",
    "bruno",
    "agatha",
    "lance",
    "champion",
    "hall_of_fame",
)
FEATURES = (
    *PARCEL_FEATURES[:39],
    "picked",
    *PARCEL_FEATURES[40:],
    "stage",
    "badge_mask",
    "badges",
    "events",
    "party",
    "levels",
    "party_hp",
    "party_max",
    "battle_type",
    "enemy_hp",
    "enemy_max",
    "enemy_level",
    "active_hp",
    "active_max",
    "active_level",
    "turns",
    "wJoyIgnore",
    "wTextBoxID",
    "menu_item",
    "max_menu",
    "top_menu",
    "scroll",
    "cfbe",
    "cf94",
    *(f"move_{i}" for i in range(4)),
    *(f"pp_{i}" for i in range(4)),
    "damage",
    "wins",
    "trainers",
    "heals",
    "return",
    "steps",
    "kos",
    "faints",
    *(f"badge_{i}" for i in range(8)),
    *(f"bag_{k}" for k in ITEMS),
    *(f"knows_{k}" for k in SKILLS),
    *(f"ever_{k}" for k in STORY),
    "hof_teams",
    "species",
    "enemy_species",
    "lead_hp",
    "lead_max",
    "status",
    "move_index",
    "battle_cursor",
    "menu_x",
    "trainer_class",
    "trainer_id",
    "result",
    "active_status",
    "enemy_status",
    "selected",
    "party_ratio",
    "lead_level",
    "exp",
    "hit",
)
SENSES = len(FEATURES)
assert SENSES == 160
START_SHA = "c152482e04c9032df7830f62d0e5635b586c03777a06a14c4a78ed472d003dfe"
ROM_SHA = "5ca7ba01642a3b27b0cc0b5349b52792795b62d3ed977e98a09390659af96b7b"


@contextmanager
def cpu_phase():
    """Return the inherited GPU lock while doing CPU-only work."""
    torch.cuda.synchronize()
    for f in Path("/proc/self/fd").iterdir():
        if f.resolve() == Path("/tmp/t3-gb10-gpu.lock"):
            fd = int(f.name)
            fcntl.flock(fd, fcntl.LOCK_UN)
            try:
                yield
            finally:
                fcntl.flock(fd, fcntl.LOCK_EX)
            return
    raise RuntimeError("Launch with flock --no-fork /tmp/t3-gb10-gpu.lock")


def share_gpu():
    """Yield the inherited flock after a completed segment, retaining CUDA state."""
    with cpu_phase():
        time.sleep(0.05)


class KantoEnv:
    """No auto-reset. Done marks a true ending or the requested horizon.

    Branches include the physical machine, exploration memory and observations.
    No external save states or mutation of the live trajectory at evaluation.
    """

    def __init__(
        self,
        n: int,
        *,
        max_steps: int | None = None,
        snow_size: int = 8192,
        rom="red.gb",
    ):
        for file, sha in ((START, START_SHA), (rom, ROM_SHA)):
            if hashlib.sha256(Path(file).read_bytes()).hexdigest() != sha:
                raise ValueError(f"Unexpected Kanto input {file}")
        if snow_size < 2:
            raise ValueError("At least two novelty slots required")
        # The base supplies the emulator. Its episode logic is not used.
        # In the Kanto kernel, zero means play through the Hall of Fame.
        self.base = BloodPokeredParcelEnv(
            rom,
            START,
            n,
            max_steps=100_000 if max_steps is None else max_steps,
            snow_size=snow_size,
            group=n > 1024,
        )
        self.n, self.slots, self.limit = n, snow_size, max_steps or 0
        self.live, self.wram, self.events = (
            self.base.live,
            self.base.wram,
            self.base.events,
        )
        self.pixels = torch.empty((n, *PIXELS), dtype=torch.uint8, device="cuda")
        self.senses = torch.empty((n, SENSES), device="cuda")
        self.reward = torch.zeros(n, device="cuda")
        self.done = torch.zeros(n, dtype=torch.bool, device="cuda")
        self.history = torch.zeros((n, 128), device="cuda", dtype=torch.int32)
        self.snow = torch.zeros((n, snow_size), device="cuda", dtype=torch.uint8)
        self.reset()

    def reset(self):
        b = self.base
        b.keys.zero_()
        self.history.zero_()
        self.snow.zero_()
        self.reward.zero_()
        self.done.zero_()
        self.live.trapped.zero_()
        launch(
            "restore",
            self.live.handle,
            b.start.handle,
            self.pixels,
            b.initial_pixels,
            None,
        )
        b._ready = True
        self.observe(None)

    def observe(self, actions: Tensor | None):
        if actions is not None:
            check(actions, torch.uint8, (self.n,))
        launch(
            "kanto",
            self.n,
            self.slots,
            self.limit,
            self.live.ram,
            self.base.start.ram,
            self.history,
            self.snow,
            actions,
            self.senses,
            self.reward,
            self.done,
        )

    def step(self, actions: Tensor, *, record: Tensor | None = None):
        check(actions, torch.uint8, (self.n,))
        if record is None:
            self.base._emulate(actions)
        else:
            self.base._record(actions, record)
        launch("render", self.live.handle, self.pixels)
        self.observe(actions)

    def buffers(self):
        v = self.live
        return dict(
            ram=v.ram,
            cart=v.cart,
            serial=v.serial,
            planes=v.planes.T,
            # Per-lane work from the last grouped emulation. It must follow
            # the restored parent rather than the overwritten child lane.
            work=self.base.keys,
            history=self.history,
            snow=self.snow,
            senses=self.senses,
            pixels=self.pixels,
            reward=self.reward,
            done=self.done,
        )


def restore_buffers(destination, saved, lanes=slice(None)):
    """Restore pre-scheduler archives with a cold per-lane work estimate."""
    for key, buf in destination.items():
        if key == "work" and key not in saved:
            buf[lanes].zero_()
        else:
            buf[lanes].copy_(saved[key])


class Frontier:
    """GPU snapshot bank. Parent IDs are immutable even after slot reuse."""

    def __init__(self, env: KantoEnv, capacity: int):
        self.env = env
        self.data = {
            k: v.new_zeros((capacity, *v.shape[1:])) for k, v in env.buffers().items()
        }
        self.ids = torch.full((capacity,), -1, dtype=torch.int64, device="cuda")
        self.parents = torch.zeros(env.n, dtype=torch.int64, device="cuda")

    def save(self, slots: Tensor, lanes: Tensor, ids: Tensor):
        for k, v in self.env.buffers().items():
            self.data[k].index_copy_(0, slots, v.index_select(0, lanes))
        self.ids.index_copy_(0, slots, ids)

    def branch(self, slots: Tensor, lanes: Tensor):
        for k, v in self.env.buffers().items():
            v.index_copy_(0, lanes, self.data[k].index_select(0, slots))
        self.parents.index_copy_(0, lanes, self.ids.index_select(0, slots))


def check_bank(path: Path, state, *, seeds: int, keep: int):
    """Check the ancestry and endpoint of every occupied non-seed slot."""
    capacity = len(state["ids"])
    end = state["gen"]
    ids = state["ids"].cpu()
    senses = state["bank"]["senses"].cpu()
    # A revisit can legitimately leave older generations in the ring until
    # each slot has been reused. The immutable ID records the original birth.
    for slot in range(0, capacity, keep):
        batch = slice(slot, slot + keep)
        node = int(ids[slot])
        if node <= seeds:
            if end >= capacity // keep:
                raise ValueError("Missing generation in a full archive")
            continue
        g = (node - seeds - 1) // keep
        if not 0 <= g < end or (g + 1) * keep % capacity != slot:
            raise ValueError(f"Invalid archive node {node}")
        part = torch.load(
            path / f"lineage-{g:05}.pt", map_location="cpu", weights_only=True
        )
        if not torch.equal(ids[batch], part["ids"]) or not torch.equal(
            senses[batch], part["obs"][-1]
        ):
            raise ValueError(f"Snapshot does not match the run's generation {g}")
