"""Cold power-on trials. Only the fixed schedule reaches the emulator's controls."""

import argparse
import hashlib
import time
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np

from gbxcule.rl import haunted_sm83 as hw
from gbxcule.rl.haunted_spec import ACTION_MASKS, forward_logits, sample_action
from gbxcule.rl.haunted_verify import apply_bps, apply_ips, boot, word
from tools.haunted_coldboot.verify import Progress
from tools.haunted_wave1.native import compile_cart, inputs, play
from tools.haunted_wave1.verify import PollProbe, blood_events

from . import DEFAULT, ROM, ROOT, log


def digest(data):
    return hashlib.sha256(data).hexdigest()


def patches(cart):
    red = Path("red.gb").read_bytes()
    for ext, create, apply in (
        (".bps", hw.bps_patch, apply_bps),
        (".ips", hw.ips_patch, apply_ips),
    ):
        patch = create(red, cart.build)
        assert apply(red, patch) == cart.build.rom
        cart.path.with_suffix(ext).write_bytes(patch)


def blood(cart, keys, path):
    path.write_bytes(keys)
    cmd = [
        "target/haunted_wave2_cpu",
        "verify-trace",
        "--backend",
        "cpu",
        "--timing",
        "sm83",
        "--rom",
        str(cart.path),
        "--sram-fill",
        "ff",
        "--steps",
        str(len(keys)),
        "--frames-per-step",
        "1",
        "--inputs",
        str(path),
        "--cart-region",
        "8000:818a",
        "--mem-region",
        "c000:c001",
        "--wram-region",
        "d057:d74f",
    ]
    yield from blood_events(cmd, len(keys), True)


def pyboy(cart, keys, probe_stats, verify, *, fill="ff", costs=None, capture=None):
    game = boot(cart.build.rom, fill)
    m = game.memory
    probe = PollProbe(game, cart) if verify else None
    previous = 0
    try:
        stride = capture[1] if capture else 0
        for frame, _ in play(game, keys, render_stride=stride):
            if capture and frame % stride == 0:
                capture[0].write(game.screen.ndarray[:, :, 0].tobytes())
            if probe:
                if probe.error is not None:
                    raise probe.error
                for data, button in probe.records:
                    if word(data, hw.DECISIONS) != previous or probe.physical:
                        previous = word(data, hw.DECISIONS)
                        yield (
                            frame,
                            probe.physical,
                            button,
                            data,
                            bytes(m[0xD057:0xD74F]),
                        )
                probe.records.clear()
            elif frame % 4 == 0 and m[4, hw.MAGIC] == 72:
                d = m[4, hw.DECISIONS] + 256 * m[4, hw.DECISIONS + 1]
                if d != previous:
                    previous = d
                    data = bytes(m[4, hw.MAGIC : hw.OBS + 138])
                    yield frame, 0, 0, data, bytes(m[0xD057:0xD74F])
        if probe:
            if costs is not None:
                np.save(costs, np.column_stack((probe.costs, probe.full_costs)))
            probe_stats.update(
                full_max=max(probe.full_costs),
                full_mean=float(np.mean(probe.full_costs)),
                active_max=max(probe.costs),
                active_mean=float(np.mean(probe.costs)),
                captures=probe.captures,
                register_checks=probe.slices,
            )
    finally:
        game.stop(save=False)


class Check:
    """Independent verifier. The cartridge counter wraps every 65,536 commits."""

    def __init__(self, cart):
        self.cart = cart
        self.state = np.zeros(cart.cfg.d_model, np.int8)
        self.seed = cart.seed
        self.prev = self.count = 0
        self.takeover = False
        self.observed = set()

    def event(self, key, button, data):
        assert data[:2] == b"H1"
        if key:
            self.observed.add(key)
            assert data[2] == hw.HUMAN and button == key & ~hw.SELECT_MASK
            assert data[12] == 0 and data[13]
            self.takeover = True
        count = word(data, hw.DECISIONS)
        if self.count % 65536 != count:
            self.count += 1
            assert self.count % 65536 == count
            obs = data[256:]
            assert tuple(obs[-4:-2]) == (self.prev, int(self.takeover))
            logits, routes, self.state = forward_logits(
                self.cart.cfg, self.cart.tensors, obs, self.state
            )
            self.prev, self.seed = sample_action(logits, self.seed, self.cart.sampling)
            assert data[160:176] == logits.tobytes()
            assert self.seed == word(data, hw.RNG)
            assert (data[3], data[4]) == (self.prev, routes[0])
            assert data[12] == 23 and button == ACTION_MASKS[self.prev]
            self.takeover = False
        assert data[32:160] == self.state.tobytes()


def trial(args, profile, cart) -> dict[str, Any]:
    base = ROOT / f"{args.name}_{profile}"
    keys = inputs(profile, args.backend, args.frames)
    stats = {}
    stream = (
        blood(cart, keys, base.with_suffix(".inputs"))
        if args.backend == "blood"
        else pyboy(cart, keys, stats, args.verify)
    )
    check = Check(cart)
    early = Progress()
    marks = early.milestones
    rows = []
    costs = []
    last = 0
    old = None
    held = 0
    for frame, key, button, data, w in stream:
        assert data is not None and w is not None
        if args.verify:
            check.event(key, button, data)
        held += int(bool(key & hw.SELECT_MASK))
        count = word(data, hw.DECISIONS)
        if count == last:
            continue
        assert count == (last + 1) % 65536
        last = count
        if "delivered" not in marks:
            early.update(frame, w)
        m, x, y, level, badges, face = (
            w[a - 0xD057] for a in (0xD35E, 0xD362, 0xD361, 0xD18C, 0xD356, 0xD109)
        )
        hp = int.from_bytes(w[0x115:0x117], "big")
        maximum = int.from_bytes(w[0x136:0x138], "big")
        pp = w[0x131:0x135]
        moves = w[0x11C:0x120]
        if "delivered" in marks:
            marks.setdefault(str(m), frame)
            for i, badge in enumerate(
                (
                    "brock",
                    "misty",
                    "surge",
                    "erika",
                    "koga",
                    "sabrina",
                    "blaine",
                    "giovanni",
                )
            ):
                if badges & (1 << i):
                    marks.setdefault(badge, frame)
            bag = w[0xD31D - 0xD057 : 0xD346 - 0xD057]
            for item, name in (
                (63, "ticket"),
                (196, "hm01"),
                (42, "fossil"),
                (41, "fossil"),
                (228, "dig"),
            ):
                if item in bag[1 : 1 + 2 * min(20, bag[0]) : 2]:
                    marks.setdefault(name, frame)
            if 15 in moves:
                marks.setdefault("cut", frame)
            if (
                old
                and old[0] == m
                and m in (58, 64, 89, 81, 141)
                and not w[0]
                and hp == maximum == old[2]
                and (hp > old[1] or sum(pp) > sum(old[3]))
            ):
                marks.setdefault(f"heal{m}", frame)
                if hp > old[1] and sum(pp) > sum(old[3]):
                    marks.setdefault(f"hp_pp{m}", frame)
        old = (m, hp, maximum, pp)
        rows.append(
            [
                frame,
                m,
                x,
                y,
                w[0],
                level,
                data[3],
                data[4],
                *data[256:],
                badges,
                hp,
                maximum,
                *pp,
                *moves,
                face >> 2 & 3,
                data[32 + 110],
            ]
        )
        costs.append(word(data, hw.TICKS) * 64)
        if len(rows) % 10000 == 0:
            print(profile, frame, m, x, y, level, badges, list(pp), data[4], flush=True)
    if args.verify:
        assert check.count == len(rows) > 0
        if 9 in keys:
            assert {4, 20} <= check.observed
    a = np.array(rows, np.int32)
    np.save(base.with_suffix(".npy"), a)
    obs = a[:, 8:146]
    empty = (
        (obs[:, 62] == 124)
        & (obs[:, 72] == 124)
        & (obs[:, 95:99] == 237).any(1)
        & (obs[:, 53] == 246)
        & (obs[:, 94] == 127)
    )
    metrics = dict(
        profile=profile,
        marks=marks,
        decisions=len(rows),
        verified=check.count,
        select_polls=held,
        releases=int(obs[:, 135].sum()),
        experts=np.bincount(a[:, 7], minlength=cart.cfg.n_experts).tolist(),
        last=a[-1, :8].tolist() + a[-1, 146:].tolist(),
        max_level=int(a[:, 5].max()),
        inputs_sha256=digest(keys),
        empty=int(empty.sum()),
        on_empty=np.bincount(a[empty, 6], minlength=8).tolist(),
        mcycles=dict(div_max=max(costs), div_mean=float(np.mean(costs)), **stats),
    )
    print(profile, marks, metrics["last"], metrics["on_empty"], stats, flush=True)
    if args.verify:
        np.savez_compressed(
            ROOT / f"poweron_{base.name}.npz",
            frame=a[:, 0],
            map=a[:, 1].astype("u1"),
            x=a[:, 2].astype("u1"),
            y=a[:, 3].astype("u1"),
            battle=a[:, 4].astype("u1"),
            first_level=a[:, 5].astype("u1"),
            action=a[:, 6].astype("u1"),
            expert_id=a[:, 7].astype("u1"),
            released=obs[:, 135].astype("u1"),
            badges=a[:, 146].astype("u1"),
            hp=a[:, 147:149].astype("u2"),
            pp=a[:, 149:153].astype("u1"),
            moves=a[:, 153:157].astype("u1"),
            physical=np.frombuffer(keys, np.uint8),
            rom_sha256=digest(cart.build.rom),
        )
    return metrics


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("name")
    p.add_argument("--checkpoint", type=Path, default=DEFAULT)
    p.add_argument("--out", type=Path)
    p.add_argument("--seed", type=int, default=61)
    p.add_argument("--scale", type=float, default=0.17)
    p.add_argument("--frames", type=int, default=280000)
    p.add_argument(
        "--profiles",
        nargs="+",
        default=["clean", "select", "hold6", "hold18", "hold22"],
    )
    p.add_argument("--backend", choices=["pyboy", "blood"], default="pyboy")
    p.add_argument("--verify", action="store_true")
    p.add_argument("--compile-only", action="store_true")
    p.add_argument("--patches", action="store_true")
    p.add_argument("--ship", action="store_true")
    p.add_argument("--port", action="store_true")
    p.add_argument("--fixed", action="store_true")
    p.add_argument("--thin", action="store_true")
    p.add_argument("--short", action="store_true")
    p.add_argument("--jobs", type=int, default=5)
    args = p.parse_args()
    if not __debug__:
        p.error("Assertions are required")
    ROOT.mkdir(exist_ok=True, parents=True)
    path = args.out or (
        ROM
        if args.checkpoint.resolve() == DEFAULT.resolve()
        else ROOT / f"{args.name}.gb"
    )
    if args.checkpoint.resolve() == DEFAULT.resolve() and not (
        args.thin or args.short or args.fixed or args.port
    ):
        args.ship = True
    compiler = compile_cart
    if args.short or args.thin or args.fixed or args.port or args.ship:
        from functools import partial

        from .link import compile_cart as optimized

        compiler = partial(
            optimized, thin=args.thin, fixed=args.fixed, port=args.port, ship=args.ship
        )
    cart = compiler(args.checkpoint, path, args.seed, args.scale, 20)
    if args.patches:
        patches(cart)
    if args.compile_only:
        print(cart.path, digest(cart.build.rom), cart.build.banks_used)
        return
    t0 = time.monotonic()
    with ProcessPoolExecutor(args.jobs) as pool:
        jobs = [pool.submit(trial, args, key, cart) for key in args.profiles]
        runs = [job.result() for job in jobs]
    seconds = time.monotonic() - t0
    n = sum(r["decisions"] for r in runs)
    log(
        name=args.name,
        kind=args.backend,
        hypothesis="Cold power-on progression and recovery after physical control",
        config=vars(args),
        sps=n / seconds,
        rates=dict(Counter(k for r in runs for k in r["marks"])),
        native=runs,
        mcycles=dict(
            div_mean=sum(r["mcycles"]["div_mean"] * r["decisions"] for r in runs) / n,
            div_max=max(r["mcycles"]["div_max"] for r in runs),
        ),
        rom=digest(cart.build.rom),
        banks=cart.build.banks_used,
    )


if __name__ == "__main__":
    main()
