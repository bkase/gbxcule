"""Cold boot both cartridges. Score only after a poll, outside the policy."""

import argparse
import hashlib
import json
import subprocess
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np
import torch

from gbxcule.rl import haunted_sm83 as hw
from gbxcule.rl.haunted_verify import boot, word
from tools.haunted_arch.bench import change, stats
from tools.haunted_neural_rl import HERE
from tools.haunted_neural_rl.link import compile_cart as unrolled
from tools.haunted_neural_rl.native import Check
from tools.haunted_wave1.native import inputs
from tools.haunted_wave1.verify import PollProbe

from . import OUT
from .guard import RUNNER
from .link import RING
from .model import benchmark
from .repack import compile_cart
from .torch_model import BadgePolicy


def blood(cart, masks, runner=RUNNER):
    with NamedTemporaryFile(dir=cart.path.parent) as path:
        path.write(masks)
        path.flush()
        cmd = [runner, cart.path, path.name]
        with subprocess.Popen(cmd, stdout=subprocess.PIPE) as proc:
            assert proc.stdout is not None
            for line in proc.stdout:
                frame, score, key, button, active, full, data = line.decode().split()
                record = bytes.fromhex(data)
                assert len(record) == hw.TELEMETRY_SIZE + 256
                yield (
                    int(frame),
                    int(key),
                    int(button),
                    record[: hw.TELEMETRY_SIZE],
                    bytes.fromhex(score),
                    int(active),
                    int(full),
                    record[hw.TELEMETRY_SIZE :],
                )
            if proc.wait():
                raise subprocess.CalledProcessError(proc.returncode, cmd)


def pyboy(cart, masks, fill="ff"):
    game = boot(cart.build.rom, fill)
    probe = PollProbe(game, cart)
    previous = last = 0
    try:
        for frame, key in enumerate(masks):
            if last != key:
                change(game, last, key)
                last = key
            game.tick(1, False, False)
            if probe.error:
                raise probe.error
            for data, button in probe.records:
                n = word(data, hw.DECISIONS)
                if n != previous or probe.physical:
                    m = game.memory
                    score = bytes(m[0xD356:0xD363]) + bytes(m[0xD173:0xD177])
                    yield (
                        frame,
                        probe.physical,
                        button,
                        data,
                        score,
                        probe.costs[-1] if n != previous else 0,
                        probe.full_costs[-1] if n != previous else 0,
                        bytes(m[4, RING : RING + 256]),
                    )
                    previous = n
            probe.records.clear()
    finally:
        game.stop(save=False)


@torch.inference_mode()
def release(backend, frames=None, original=False, extended=False):
    """Compare each native commit with the landed trace and two CPU oracles."""
    if original and extended:
        raise ValueError("Choose one release build")
    if not __debug__:
        raise RuntimeError("Assertions required")
    name = "confirmB_hold18" if backend == "blood" else "confirmP_hold22"
    with np.load(HERE / "traces" / f"{name}.npz") as trace:
        reference = dict(trace)
    profile = str(reference["profile"])
    frames = frames or len(reference["inputs"])
    actions = inputs(profile, backend, frames)
    assert actions[: len(reference["inputs"])] == reference["inputs"][:frames].tobytes()
    masks = actions.translate(bytes([0, 1, 2, 8, 64, 128, 32, 16, 4, 20]) + bytes(246))
    if original:
        cart = unrolled(OUT / f"unrolled-{backend}.gb")
    elif extended:
        cart = compile_cart(OUT / f"hybrid-{backend}.gb", extension=benchmark())
    else:
        cart = compile_cart(OUT / f"{backend}.gb")
    model = BadgePolicy(cart.tensors, cart.memory)
    batch = []

    def flush():
        if not batch:
            return
        obs, h, y, e, next_h = (np.stack(c) for c in zip(*batch, strict=True))
        actual = model(torch.from_numpy(obs), torch.from_numpy(h))
        for x, ref in zip(actual, (y, e, next_h), strict=True):
            np.testing.assert_array_equal(x.numpy(), ref)
        batch.clear()

    checker = Check(cart)
    stream = blood if backend == "blood" else pyboy
    marks = {}
    active, full = [], []
    digest = hashlib.sha256()
    for frame, key, button, d, score, a, f, _ in stream(cart, masks):
        old = checker.state
        checker.event(key, button, d)
        if key:
            continue
        batch.append(
            (
                np.frombuffer(d[256:], "u1"),
                old,
                np.frombuffer(d[160:176], "<i2"),
                word(d, hw.EXPERT),
                checker.state,
            )
        )
        if len(batch) == 128:
            flush()
        i = checker.count - 1
        assert i == len(active)
        active.append(a)
        full.append(f)
        digest.update(frame.to_bytes(4, "little") + d[:14] + d[32:178] + d[256:])
        if i < len(reference["frame"]):
            observed = (frame, d[3], d[4], word(d, hw.TICKS), d[-3], score[0], score[8])
            expected = tuple(
                int(reference[k][i])
                for k in (
                    "frame",
                    "action",
                    "expert",
                    "ticks",
                    "release",
                    "badges",
                    "area",
                )
            )
            assert observed == expected, (i, observed, expected)
            assert d[32:34] == reference["latches"][i].tobytes()
            assert score[11:13] == bytes((reference["y"][i], reference["x"][i]))
            assert score[13:] == reference["moves"][i].tobytes()
        if frame > 30000:
            for bit, badge in enumerate(("brock", "misty", "surge")):
                if score[0] & (1 << bit):
                    marks.setdefault(badge, frame)
            if 15 in score[13:]:
                marks.setdefault("cut", frame)
            if "surge" in marks and score[8] in (20, 21, 82):
                marks.setdefault(
                    {20: "route9", 21: "route10", 82: "rock_tunnel"}[score[8]], frame
                )
        if i % 10000 == 0:
            print(backend, frame, i, marks, score[8], max(full), flush=True)
    flush()
    covered = int(np.searchsorted(reference["frame"], frames))
    if frames <= len(reference["inputs"]):
        assert checker.count == covered
    else:
        assert checker.count >= covered
    return dict(
        backend=backend,
        profile=profile,
        frames=frames,
        commits=checker.count,
        marks=marks,
        select=checker.seen[4],
        chord=checker.seen[20],
        active=stats(active),
        full=stats(full),
        banks=cart.build.banks_used,
        digest=digest.hexdigest(),
        rom=hashlib.sha256(cart.build.rom).hexdigest(),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("backend", choices=("blood", "pyboy"))
    p.add_argument("--frames", type=int)
    p.add_argument("--original", action="store_true")
    p.add_argument("--extended", action="store_true")
    args = p.parse_args()
    if not __debug__:
        p.error("Assertions required")
    result = release(**vars(args))
    print(json.dumps(result))
    if args.frames is None:
        expected = json.loads(Path(__file__).with_name("measurements.json").read_text())
        variant = (
            "original" if args.original else "extended" if args.extended else "compact"
        )
        assert result == expected[variant][args.backend], "Release measurements changed"
