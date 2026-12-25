"""Train, compile and measure continuous C.1 campaigns and independent gym restarts."""

from __future__ import annotations

import argparse
import hashlib
import shutil
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

from gbxcule.rl import haunted_sm83 as hw
from gbxcule.rl.haunted_verify import Cartridge, apply_bps, apply_ips
from tools.haunted_coldboot.verify import INTRO

from .anchors import GYMS, anchor
from .bench import Trace, challenge, log, native, pyboy
from .blood import LAB, OUT, instrument
from .link import compile_policy, verify_policy
from .policy import RELEASE, VARIANTS, Policy, train


def inputs(start: str, frames: int, sabotage: bool, repeat: bool = False) -> bytes:
    """A fixed open-loop stress test. No feedback or access to game state."""
    keys = bytearray(frames)
    if sabotage:
        base = 0
        if start == "cold":
            for f, action, n in INTRO:
                i = f - 64
                if i + n <= frames:
                    keys[i : i + n] = bytes([hw.ACTION_MASKS[action]]) * n
            base = 22200
        if base + 600 > frames:
            raise ValueError("need enough frames to finish the physical intervention")
        keys[base : base + 600] = challenge(600)
        if repeat:
            for offset in range(95000, frames - 599, 100000):
                keys[offset : offset + 600] = challenge(600)
    return bytes(keys)


def progress(trace: Trace, start: str) -> dict:
    """Score only after the last emulated frame. Never count inherited badges."""
    initial = (1 << list(GYMS).index(start)) - 1 if start in GYMS else 0
    badges: dict[str, int] = {}
    milestones: dict[str, int] = {}
    maps: dict[int, int] = {}
    for frame, row in zip(trace.frames, trace.scores, strict=True):
        area, _, _, flags, hof, parcel = row[:6]
        maps.setdefault(area, frame)
        if start not in GYMS:
            items = row[11 : 11 + min(row[10], 20)]
            if area == 88 and 63 in items:
                milestones.setdefault("ticket", frame)
            if area == 101 and 196 in items:
                milestones.setdefault("hm01", frame)
            if "hm01" in milestones and 15 in row[31:35]:
                milestones.setdefault("learn_cut", frame)
            if area == 92 and "learn_cut" in milestones:
                milestones.setdefault("vermilion_gym", frame)
            if area == 42 and parcel == 2 and 70 in items:
                milestones.setdefault("pickup", frame)
            if area == 40 and parcel == 3 and 70 not in items:
                milestones.setdefault("delivery", frame)
        for i, name in enumerate(GYMS):
            if flags & ~initial & (1 << i):
                badges.setdefault(name, frame)
        if hof and flags == 255:
            milestones.setdefault("hall_of_fame", frame)
    if start in GYMS:
        assert trace.scores[0][3] == initial
    return dict(
        initial_mask=initial,
        final_mask=trace.scores[-1][3],
        badge_frames=badges,
        milestones=milestones,
        map_frames=maps,
        final_map=trace.scores[-1][0],
        final_level=trace.scores[-1][8],
    )


# Each process owns a separate emulator. Only the parent appends JSONL.
_policy: Policy
_cart: Cartridge


def _setup(policy: Policy, cart: Cartridge) -> None:
    global _policy, _cart
    _policy, _cart = policy, cart


def trial(
    start: str,
    state: Path | None,
    backend: str,
    sabotage: bool,
    frames: int,
    repeat: bool,
) -> dict:
    keys = inputs(start, frames, sabotage, repeat)
    trace = (
        native(_cart, keys, state)
        if backend == "blood"
        else pyboy(_cart, keys, state, audit=False)
    )
    verify_policy(_policy, trace.records)
    if sabotage:
        assert 4 in trace.physical and 20 in trace.physical
    result = trace.report(_cart)
    return dict(
        kind="gym_restart" if start in GYMS else "campaign",
        start=start,
        archive_index=GYMS.get(start),
        sabotage=sabotage,
        repeat=repeat,
        frames=frames,
        input_sha256=hashlib.sha256(keys).hexdigest(),
        expert_names=list(_policy.experts),
        **progress(trace, start),
        **result,
    )


def campaign(args: argparse.Namespace) -> None:
    policy = train(args.variant, args.radius)
    # The direct and bridge pilots predate the final battle specialists.
    revision = "-v2" if args.variant in ("direct", "bridge") else ""
    variant = f"{args.variant}{revision}-{args.radius}"
    cart = compile_policy(policy, OUT / f"{variant}.gb")
    red = Path("red.gb").read_bytes()
    for fmt, encode, apply in [
        ("bps", hw.bps_patch, apply_bps),
        ("ips", hw.ips_patch, apply_ips),
    ]:
        patch = encode(red, cart.build)
        assert apply(red, patch) == cart.build.rom
        cart.path.with_suffix("." + fmt).write_bytes(patch)
    instrument(cart.build.symbols)
    starts: dict[str, Path | None] = {}
    if not args.gyms_only:
        starts.update(cold=None, lab=LAB)
    if not args.campaign_only:
        starts.update({name: anchor(i) for name, i in GYMS.items()})
    with ProcessPoolExecutor(
        args.jobs, initializer=_setup, initargs=(policy, cart)
    ) as pool:
        jobs = [
            pool.submit(
                trial,
                start,
                state,
                backend,
                hit,
                args.gym_frames if start in GYMS else args.frames,
                args.repeat,
            )
            for start, state in starts.items()
            for backend in ("pyboy", "blood")
            for hit in ((True,) if args.repeat else (False, True))
        ]
        for job in as_completed(jobs):
            log(variant=variant, radius=args.radius, **job.result())
    if variant == f"{RELEASE}-1" and not args.gyms_only and not args.repeat:
        for suffix in (".gb", ".bps", ".ips"):
            shutil.copyfile(cart.path.with_suffix(suffix), OUT / f"kanto_cart{suffix}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--frames", type=int, default=1480000)
    parser.add_argument("--gym-frames", type=int, default=24000)
    parser.add_argument(
        "--repeat",
        action="store_true",
        help="Run only repeated interference, every 100k frames from frame 95k",
    )
    parser.add_argument("--jobs", type=int, default=4)
    parser.add_argument("--radius", type=int, choices=(0, 1, 2), default=1)
    parser.add_argument(
        "--variant",
        choices=VARIANTS,
        default=RELEASE,
        help="Direct omits the pre-Brock grass loop. Bridge stops at Bill’s door.",
    )
    subset = parser.add_mutually_exclusive_group()
    subset.add_argument("--gyms-only", action="store_true")
    subset.add_argument("--campaign-only", action="store_true")
    campaign(parser.parse_args())
