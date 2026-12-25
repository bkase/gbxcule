"""Measure the active compact path from FF SRAM, including real SELECT holds."""

import hashlib
import json

import numpy as np
import torch

from gbxcule.rl import haunted_sm83 as hw
from gbxcule.rl.haunted_spec import ACTION_MASKS, sample_action
from gbxcule.rl.haunted_verify import blank_sram, word
from tools.haunted_arch.bench import challenge, stats
from tools.haunted_wave2.native import patches

from .guard import RUNNER, instrument
from .link import RING, compile_cart
from .model import EPISODE, SLOTS, WRITE, benchmark, step
from .torch_model import CompactPolicy, Sampler
from .verify import blood, pyboy


def measure(net, cart, backend, frames=4800, fill="ff", runner=RUNNER) -> dict:
    """Check every publish and every physical poll, including the unwritten slots."""
    masks = challenge(frames)
    if backend == "blood":
        assert fill == "ff"
        stream = blood(cart, masks, runner)
    else:
        assert backend == "pyboy"
        stream = pyboy(cart, masks, fill)
    h = np.zeros(128, "i1")
    offset = hw.SRAM_BANK * 8192 + RING - 0xA000
    ring = np.frombuffer(blank_sram(fill), "u1", 256, offset).reshape(SLOTS, EPISODE)
    last = write = releases = 0
    pending = False
    seed = cart.seed
    active, full, held, rows = [], [], [], []
    samples = []
    digest = hashlib.sha256()
    for frame, key, button, d, _, a, f, raw in stream:
        n = word(d, hw.DECISIONS)
        assert d[:2] == b"H1"
        if key:
            held.append(key)
            assert d[2] == hw.HUMAN and button == key & ~hw.SELECT_MASK
            assert d[12:14] == b"\x00\x01" and n == len(rows) % 65536
            pending = True
        else:
            assert n == (len(rows) + 1) % 65536
            assert tuple(d[-4:-2]) == (last, int(pending))
            releases += int(pending)
            pending = False
            x = np.frombuffer(d[256:], "u1")
            y, e, new, memory = step(net, x, h, ring)
            rows.append((x, h, ring, y, e, new, memory))
            h, ring = new, memory
            write += int(h[WRITE])
            active.append(a)
            full.append(f)
            start = seed
            last, seed = sample_action(y, seed, cart.sampling)
            samples.append((start, last, seed))
            assert d[3] == last and button == ACTION_MASKS[last] and d[12] == 23
            assert word(d, hw.EXPERT) == e and d[160:176] == y.tobytes()
            digest.update(frame.to_bytes(4, "little") + d[:14] + d[32:178] + d[256:])
        assert word(d, hw.RNG) == seed
        assert d[32:160] == h.tobytes() and raw == ring.tobytes()
    x, h, r, *expected = (np.stack(col) for col in zip(*rows, strict=True))
    with torch.inference_mode():
        model = CompactPolicy(net, frozen=True)
        actual = model(torch.from_numpy(x), torch.from_numpy(h), torch.from_numpy(r))
        for tensor, ref in zip(actual, expected, strict=True):
            np.testing.assert_array_equal(tensor.numpy(), ref)
        start, actions, seeds = torch.tensor(samples).T
        picked, next_seed = Sampler()(actual[0], start)
        assert torch.equal(actions, picked) and torch.equal(seeds, next_seed)
    assert {4, 20} <= set(held) and releases
    return dict(
        backend=backend,
        frames=frames,
        banks=cart.build.banks_used,
        experts=net.size,
        commits=len(rows),
        select=held.count(4),
        chord=held.count(20),
        releases=releases,
        routes=len(np.unique(expected[1])),
        writes=write,
        wraps=write // SLOTS,
        active=stats(active),
        full=stats(full),
        digest=digest.hexdigest(),
        rom=hashlib.sha256(cart.build.rom).hexdigest(),
    )


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Assertions required")
    net = benchmark()
    cart = compile_cart(net)
    patches(cart)
    instrument(cart.build.symbols)
    for backend in ("pyboy", "blood"):
        print(json.dumps(measure(net, cart, backend)))
