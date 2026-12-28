"""Paired counterfactuals on captured C.1 observations.

This isolated microbenchmark replaces only the captured input and private
state at the encoder boundary. Never install these hooks in a gameplay run.
"""

from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch

from gbxcule.rl import haunted_sm83 as hw
from gbxcule.rl.haunted_verify import boot, word
from tools.haunted_wave2 import HERE as WAVE2

from . import CHECKPOINT, HERE, log
from .extension import load_memory
from .link import compile_cart
from .model import BASE, Policy, expert_id, forward, pack


def frontier_probes():
    """Sample actual latch changes on both native runs for each extension."""
    yield from transition_probes("ascent", 438)
    yield from transition_probes("hof", 1854)


def transition_probes(stage, first):
    for suffix in ("P_hold22", "B_hold18"):
        with np.load(HERE / "traces" / f"{stage}{suffix}.npz") as trace:
            bits = trace["latches"]
            experts = trace["expert"]
            rows = np.flatnonzero((bits[1:] != bits[:-1]).any(1)) + 1
            rows = rows[experts[rows] >= first]
            ids = rows[np.linspace(0, len(rows) - 1, 16, dtype=int)]
            yield from zip(
                trace["obs"][ids], bits[ids - 1], bits[ids], experts[ids], strict=True
            )


def fixtures(cart):
    f = np.load(HERE / "probes.npz")
    w = cart.memory
    states = []
    screens = []

    def add(x, h):
        screens.append(x)
        states.append(h.copy())
        return forward(cart.tensors, w, x, h)[2]

    # Same observation twice, once with the latch erased. Derive the state
    # from actual earlier screens, including the completion and HP rewards.
    past = f["old"]
    ship = add(f["captain"][0], past)
    add(f["captain"][9], past)
    add(f["captain"][9], ship)
    clinic = f["heal"]
    add(clinic[0], ship)
    healed = add(clinic[12], ship)
    add(clinic[0], healed)
    add(clinic[-1], ship)
    add(clinic[-1], healed)
    # Independent early and late experts. Hard negatives vary only the
    # tens glyph in each of four held-out historical stall observations.
    data = np.load(WAVE2 / "traces/observations.npz")
    late = healed.copy()
    late[:2] = np.frombuffer(pack(w["context"][84 - BASE]).to_bytes(2, "little"), "i1")
    for h in (data["context"], late):
        for raw in data["pp"]:
            for tens in (127, 247, 248, 249):
                x = raw.copy()
                x[94] = tens
                add(x, h)
    # Held-out post-whiteout branch. Feed the next image with and without
    # the recalled context to isolate the changed routing decision.
    prior = f["before_loss_return"]
    restored = add(f["retry"][0], prior)
    add(f["retry"][1], prior)
    add(f["retry"][1], restored)
    # Same winning associative rows on premature and legitimate transitions.
    for screen in f["ambiguous"]:
        add(screen, f["gym"])
    with np.load(HERE / "late_probes.npz") as captured:
        for screen, prior in zip(captured["obs"], captured["prior"], strict=True):
            state = np.zeros(128, "i1")
            state[:2] = prior.view("i1")
            add(screen, state)
    for screen, prior, _, _ in frontier_probes():
        state = np.zeros(128, "i1")
        state[:2] = prior.view("i1")
        add(screen, state)
    return np.stack(screens), np.stack(states)


def reference(cart, x, h):
    values = [
        forward(cart.tensors, cart.memory, v, s) for v, s in zip(x, h, strict=True)
    ]
    return tuple(map(np.stack, zip(*values, strict=True)))


def tensor(model, x, h, device):
    output = model.to(device)(
        torch.tensor(x, device=device), torch.tensor(h, device=device)
    )
    return tuple(v.detach().cpu().numpy() for v in output)


def native(cart, x, h):
    # Keep injections within the early boot window. On a longer run the
    # game can interrupt a capture and restart the same input twice.
    batch_size = 16
    batches = [
        _native_batch(cart, x[i : i + batch_size], h[i : i + batch_size])
        for i in range(0, len(x), batch_size)
    ]
    return tuple(np.concatenate(z) for z in zip(*batches, strict=True))


def _native_batch(cart, x, h):
    g = boot(cart.build.rom, "ff")
    m = g.memory
    rows = []
    seen = []

    def inject(_):
        i = len(rows)
        if i < len(x):
            m[4, hw.OBS : hw.OBS + 138] = x[i].tolist()
            m[4, hw.STATE : hw.STATE + 128] = h[i].view("u1").tolist()
            seen.append(i)

    try:
        g.hook_register(hw.DRIVER, 0x6000, inject, None)
        for _ in range(3000 + len(x) * 100):
            g.tick(1, False, False)
            if m[4, hw.MAGIC] != 72:
                continue
            d = bytes(m[4, hw.MAGIC : hw.OBS + 138])
            count = word(d, hw.DECISIONS)
            if count == len(rows):
                continue
            assert count == len(rows) + 1 and d[256:] == x[len(rows)].tobytes()
            prior = int.from_bytes(h[len(rows), :2].tobytes(), "little")
            rows.append(
                (
                    np.frombuffer(d[160:176], "<i2"),
                    expert_id(cart.memory, d[4], prior),
                    np.frombuffer(d[32:160], "i1"),
                )
            )
            if len(rows) == len(x):
                break
        assert len(rows) == len(x) and seen == list(range(len(x))), (len(rows), seen)
    finally:
        g.stop(save=False)
    return tuple(map(np.stack, zip(*rows, strict=True)))


def compare(expected, actual):
    for ref, out in zip(expected, actual, strict=True):
        np.testing.assert_array_equal(ref, out)
    y, e, h = actual
    return dict(
        greedy=y.argmax(-1).tolist(),
        routes=e.tolist(),
        latches=h[:8, :2].view("u1").tolist(),
    )


def without_pp(root):
    # Remove the additional PP memory from the Hopfield competition.
    # All other weights, gates and observations are held constant.
    base = load_memory(CHECKPOINT)
    base["coarse"][84 - BASE].fill(0)
    np.savez(root / "memory.npz", **base)
    (root / "gates.npz").write_bytes((CHECKPOINT / "gates.npz").read_bytes())
    return compile_cart(root / "ablated.gb", root)


def run():
    with TemporaryDirectory() as d:
        root = Path(d)
        for cart in (compile_cart(root / "full.gb"), without_pp(root)):
            x, h = fixtures(cart)
            expected = reference(cart, x, h)
            compare(expected, tensor(Policy(cart.tensors, cart.memory), x, h, "cpu"))
            stats = compare(expected, native(cart, x, h))
            log(
                cart.path.stem,
                "SM83 memory interventions on held-out and paired observations",
                **stats,
            )


if __name__ == "__main__":
    run()
