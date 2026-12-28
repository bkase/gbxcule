"""One-decision counterfactuals and matched GPU state restoration."""

import numpy as np
import torch

from gbxcule.rl.blood_kanto_env import cpu_phase
from gbxcule.rl.blood_parcel_env import BloodPokeredParcelEnv
from gbxcule.rl.blood_parcel_eval import START

from .replay import OUT
from .screen import Screen, observe, ppu


def machines(n):
    return BloodPokeredParcelEnv("red.gb", START, n, snow_size=1, group=n > 1024)


def archive(name):
    return np.load(OUT / f"{name}.npy", mmap_mode="r")


def restore(env, indices):
    image = env.live
    for name in ("planes", "ram", "serial", "cart"):
        dest = getattr(image, name)
        if name == "planes":
            dest = dest.T
        source = archive(name)
        for i in range(0, len(indices), 1024):
            block = slice(i, i + 1024)
            dest[block].copy_(torch.from_numpy(source[indices[block]]))
    env.keys.zero_()


def read_screen(env) -> Screen:
    return ppu(env.live.ram, transfer=lambda x: x.cpu().numpy())


def main(pause):
    n = 1024
    env = machines(n * 8)
    pause()
    a = archive("actions")
    ram = archive("ram")
    buttons = torch.arange(8, dtype=torch.uint8, device="cuda").repeat(n)
    match = []
    for t in range(0, len(a), n):
        ids = np.minimum(np.arange(t, t + n), len(a) - 1)
        restore(env, np.repeat(ids, 8))
        env._emulate(buttons)
        if env.live.trapped.item():
            raise RuntimeError("trap during counterfactual")
        raw = read_screen(env)
        choice = np.arange(n) * 8 + a[ids]
        chosen = env.live.ram[torch.from_numpy(choice).cuda()].cpu().numpy()
        pause()
        with cpu_phase():
            if not np.array_equal(chosen, ram[ids + 1]):
                raise RuntimeError(f"CPU/GPU mismatch at block {t}")
            screens = observe(raw, 0, 0, version="full")
            hit = (screens.reshape(n, 8, -1) == screens[choice, None, :]).all(2)
            match.append(hit)
        pause()
        if not t % 8192:
            print("forks", t, flush=True)
    np.save(OUT / "matches.npy", np.vstack(match)[: len(a)])
