"""CPU-only differential tests and throughput comparisons for the native CLI."""

import argparse
import hashlib
import importlib
import json
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from statistics import median
from typing import Any
from unittest.mock import patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from bench.harness import _frame_shades_from_backend, generate_actions, hash_memory
from gbxcule.backends.pyboy_single import PyBoySingleBackend
from gbxcule.core.action_codec import get_action_codec
from gbxcule.core.signatures import hash_cpu_state
from gbxcule.core.state_io import load_pyboy_state

ROM_DIR = Path("bench/roms/out")
GAMES = [
    (Path("tetris.gb"), Path("states/tetris_gameplay.state")),
    (Path("red.gb"), Path("states/rl_stage1_exit_oak/start.state")),
    (Path("red.gb"), Path("states/rl_oak_parcel/start.state")),
]
CODEC = get_action_codec("pokemonred_puffer_v1")


def init_cpu_only():
    # Warp 1.11's wp_init calls cuda_init even on a CPU-only launch. Its other
    # action is a version warning. Skip the device probe before runtime creation.
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    warp: Any = importlib.import_module("warp")
    from warp._src.context import Runtime

    load = Runtime.load_dll

    def cpu_library(runtime, path):
        dll: Any = load(runtime, path)
        if Path(path).name in {"warp.so", "libwarp.dylib", "warp.dll"}:
            dll.wp_init = lambda version: 0
            dll.wp_is_cuda_enabled = lambda: 0
            dll.wp_is_cuda_compatibility_enabled = lambda: 0
        return dll

    warp.config.quiet = True
    with patch.object(Runtime, "load_dll", cpu_library):
        warp.init()
    assert [str(device) for device in warp.get_devices()] == ["cpu"]


def native(args, mode, rom, state, *extra):
    cmd = [args.binary, mode, "--rom", str(rom)]
    if state:
        cmd.extend(["--state", str(state)])
    return json.loads(subprocess.check_output([*cmd, *extra]))


def warp_cpu(rom, state, count, frames, release, render=False, packed=False):
    from gbxcule.backends.warp_vec import WarpVecCpuBackend

    w = WarpVecCpuBackend(
        str(rom),
        num_envs=count,
        frames_per_step=frames,
        release_after_frames=release,
        stage="full_step",
        render_bg=render,
        render_pixels_packed=packed,
    )
    w.reset()
    if state:
        # PyBoy serializes a dummy RAM bank for ROM-only Tetris.
        snapshot = load_pyboy_state(
            state, expected_cart_ram_size=max(w._ram_byte_length, 8192)
        )
        for i in range(count):
            w.load_state(snapshot, i)
    return w


def verify(args, rom, state, model):
    name = rom.stem
    render = name.startswith(("BG_", "PPU_"))
    striped = name == "JOY_DIVERGE_PERSIST"
    count = 4 if striped else 1
    frames = (
        args.game_frames if state else (1 if render or name == "DMA_OAM_COPY" else 24)
    )
    release = min(frames, 8)
    gen = "striped" if striped else (args.game_actions if state else "noop")
    flags = ["--render-bg"] if render else []
    warp = model == "warp"
    if warp:
        flags.append("--render-packed")
    trace = native(
        args,
        "verify-trace",
        rom,
        state,
        "--steps",
        str(args.steps),
        "--num-envs",
        str(count),
        "--frames-per-step",
        str(frames),
        "--release-after-frames",
        str(release),
        "--action-gen",
        gen,
        "--timing",
        model,
        *flags,
    )
    assert trace["final"] == trace["steps"][-1] and len(trace["steps"]) == args.steps
    backends = []
    serial = [b"" for _ in range(count)]
    if warp:
        backends.append(warp_cpu(rom, state, count, frames, release, render, True))
    else:
        for _ in range(count):
            p = PyBoySingleBackend(
                str(rom),
                frames_per_step=frames,
                release_after_frames=release,
                render_frames=render,
            )
            p.reset()
            if state:
                with state.open("rb") as f:
                    p._pyboy.load_state(f)
            backends.append(p)
    failed = {}
    for step, row in enumerate(trace["steps"]):
        actions = generate_actions(step, count, 1234, gen, 8, list(CODEC.action_names))
        obs = packed = None
        assert len(row) == count
        if warp:
            obs = backends[0].step(actions)[0]
            packed = backends[0].pixels_packed_wp().numpy().reshape(count, -1)
        for i, actual in enumerate(row):
            ref = backends[0] if warp else backends[i]
            idx = i if warp else 0
            if not warp:
                ref.step(actions[i : i + 1])
                serial[i] += ref._pyboy._serial().encode("latin1")
            else:
                serial[i] = ref.read_serial(i)
            cpu = ref.get_cpu_state(idx)
            expected = {
                "action": int(actions[i]),
                "trap": False,
                "serial_hex": serial[i].hex(),
                "mem_hash": hash_memory(ref.read_memory(idx, 0xC000, 0xE000)),
                "oam_hash": hash_memory(ref.read_memory(idx, 0xFE00, 0xFEA0)),
                "cpu_hash": hash_cpu_state(cpu, include_counters=False),
            }
            if render and i == 0:
                expected["frame_hash"] = hash_memory(
                    _frame_shades_from_backend(ref).tobytes()
                )
            if warp:
                assert packed is not None and obs is not None
                expected["packed_hash"] = hash_memory(packed[i].tobytes())
                if not np.array_equal(
                    obs[i], np.asarray(actual["obs"], dtype=np.float32)
                ):
                    failed.setdefault("obs", (step, i))
                if ref._reward.numpy()[i] != np.float32(actual["reward"]):
                    failed.setdefault("reward", (step, i))
            for k, v in expected.items():
                if v != actual[k]:
                    failed.setdefault(k, (step, i, actual[k], v))
            for k, v in actual["cpu"].items():
                if cpu[k] is not None and cpu[k] != v:
                    failed.setdefault(k, (step, i, v, cpu[k]))
    for backend in backends:
        backend.close()
    print(model, state or name, failed or "OK", flush=True)
    return not failed


def benchmark(args):
    for rom, state in [(ROM_DIR / "ALU_LOOP.gb", None), *GAMES[:2]]:
        for packed in (False, True):
            for count in (1, 64):
                steps = args.bench_steps
                warmup = args.warmup
                flags = ["--render-packed"] if packed else []
                w = warp_cpu(rom, state, count, 24, 8, packed=packed)
                actions = np.zeros(count, np.int32)
                for _ in range(warmup):
                    w.step(actions)
                start = time.perf_counter()
                for _ in range(steps):
                    w.step(actions)
                duration = time.perf_counter() - start
                w.close()
                data = native(
                    args,
                    "bench",
                    rom,
                    state,
                    "--env-counts",
                    str(count),
                    "--steps",
                    str(steps),
                    "--warmup",
                    str(warmup),
                    "--json",
                    *flags,
                )[0]
                fps = steps * count * 24 / duration
                print(json.dumps(dict(rom=rom.stem, warp_fps=fps, **data)), flush=True)


def benchmark_renderer(args):
    """Time packed snapshots at a fixed state, without advancing the CPU."""
    for rom, state in GAMES[:2]:
        for count in (1, 64):
            backend = warp_cpu(rom, state, count, 0, 0, packed=True)
            for _ in range(3):
                backend.render_pixels_snapshot()
            samples = []
            for _ in range(3):
                steps = 500 if count == 1 else 30
                start = time.perf_counter()
                for _ in range(steps):
                    backend.render_pixels_snapshot()
                elapsed = time.perf_counter() - start
                warp_fps = count * steps / elapsed
                row = native(
                    args,
                    "bench",
                    rom,
                    state,
                    "--env-counts",
                    str(count),
                    "--steps",
                    "500",
                    "--warmup",
                    "10",
                    "--stage",
                    "emulate_only",
                    "--frames-per-step",
                    "0",
                    "--release-after-frames",
                    "0",
                    "--render-packed",
                    "--json",
                )[0]
                blood_fps = count * 500e9 / row["ns"]
                samples.append((warp_fps, blood_fps, blood_fps / warp_fps))
            backend.close()
            warp, blood, ratio = (median(x) for x in zip(*samples, strict=True))
            print(
                json.dumps(
                    dict(
                        rom=rom.stem,
                        num_envs=count,
                        warp_fps=warp,
                        blood_fps=blood,
                        speedup=ratio,
                    )
                ),
                flush=True,
            )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--binary", default="target/gbxcule")
    parser.add_argument("--model", choices=("warp", "pyboy", "both"), default="both")
    parser.add_argument("--steps", type=int, default=4)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--bench", action="store_true")
    modes.add_argument("--bench-renderer", action="store_true")
    parser.add_argument("--bench-steps", type=int, default=10)
    parser.add_argument("--warmup", type=int, default=2)
    parser.add_argument("--only", nargs="+")
    parser.add_argument("--game-frames", type=int, default=1)
    parser.add_argument(
        "--game-actions", choices=("noop", "seeded_random"), default="noop"
    )
    args = parser.parse_args()
    if args.model != "pyboy" or args.bench or args.bench_renderer:
        init_cpu_only()
    if args.bench_renderer:
        benchmark_renderer(args)
        return
    if args.bench:
        benchmark(args)
        return
    roms = sorted(ROM_DIR.glob("*.gb"))
    assert len(roms) == 23, "Run bench/roms/build_micro_rom.py first"
    with tempfile.TemporaryDirectory() as tmp:
        subprocess.run(
            [args.binary, "roms", "--out", tmp], check=True, stdout=subprocess.DEVNULL
        )
        for rom in roms:
            assert (
                hashlib.sha256(rom.read_bytes()).digest()
                == hashlib.sha256((Path(tmp) / rom.name).read_bytes()).digest()
            ), rom
    print("23/23 SHA-256 matches")
    runs = []
    for model in ("warp", "pyboy") if args.model == "both" else [args.model]:
        for rom, state in [(r, None) for r in roms] + GAMES:
            if not args.only or rom.stem in args.only:
                runs.append(verify(args, rom, state, model))
    print(f"{sum(runs)}/{len(runs)} traces matched")
    if not runs or not all(runs):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
