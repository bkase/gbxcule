"""Compare complete ABI v7 CPU and GB10 traces without locking CPU work."""

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

LOCK = ["flock", "/tmp/t3-gb10-gpu.lock"]
GAMES = [
    (Path("tetris.gb"), "states/tetris_gameplay.state"),
    (Path("tetris.gb"), ""),
    (Path("red.gb"), "states/rl_stage1_exit_oak/start.state"),
    (Path("red.gb"), "states/rl_oak_parcel/start.state"),
]


def warp_reference():
    """Invoked in the locked worker. Compare device outputs before teardown."""
    import importlib
    from typing import Any

    import numpy as np
    from verify_blood import (
        _frame_shades_from_backend,
        hash_cpu_state,
        hash_memory,
        load_pyboy_state,
    )

    from gbxcule.backends.warp_vec import WarpVecCudaBackend

    rom, state, frames, rows = json.load(sys.stdin)
    n = len(rows[0])
    wp: Any = importlib.import_module("warp")
    wp.config.quiet = True
    w = WarpVecCudaBackend(
        rom,
        num_envs=n,
        frames_per_step=frames,
        release_after_frames=min(8, frames),
        stage="full_step",
        render_bg=True,
        render_pixels_packed=True,
    )
    w.reset()
    try:
        if state:
            snapshot = load_pyboy_state(
                Path(state), expected_cart_ram_size=max(8192, w._ram_byte_length)
            )
            for i in range(n):
                w.load_state(snapshot, i)
        for step, row in enumerate(rows):
            actions = np.array([r["action"] for r in row], dtype=np.int32)
            obs = w.step(actions)[0]
            packed = w.pixels_packed_wp().numpy().reshape(n, -1)
            assert w._reward is not None
            reward = w._reward.numpy()
            for i, record in enumerate(row):
                cpu = w.get_cpu_state(i)
                ref = {
                    "cpu_hash": hash_cpu_state(cpu, include_counters=False),
                    "mem_hash": hash_memory(w.read_memory(i, 0xC000, 0xE000)),
                    "oam_hash": hash_memory(w.read_memory(i, 0xFE00, 0xFEA0)),
                    "serial_hex": w.read_serial(i).hex(),
                    "packed_hash": hash_memory(packed[i].tobytes()),
                }
                if i == 0:
                    ref["frame_hash"] = hash_memory(
                        _frame_shades_from_backend(w).tobytes()
                    )
                for key, expected in ref.items():
                    assert record[key] == expected, (rom, state, step, i, key)
                for key in ("instr_count", "cycle_count"):
                    assert cpu.get(key) == record["cpu"][key], (rom, step, i, key)
                assert np.array_equal(
                    obs[i], np.asarray(record["obs"], dtype=np.float32)
                )
                assert reward[i] == np.float32(record["reward"])
    finally:
        w.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--binary", default="target/gbxcule")
    parser.add_argument("--steps", type=int, default=5)
    parser.add_argument("--only", nargs="+")
    parser.add_argument("--mem-region", default="C000:E000")
    parser.add_argument(
        "--warp-cuda", action="store_true", help="also check Warp on the GB10"
    )
    args = parser.parse_args()
    if args.warp_cuda and args.mem_region != "C000:E000":
        parser.error("--warp-cuda checks the default WRAM region")
    roms = sorted(Path("bench/roms/out").glob("*.gb"))
    assert len(roms) == 23, "Run bench/roms/build_micro_rom.py first"
    matched = total = 0
    for rom, state in [(r, "") for r in roms] + GAMES:
        if args.only and rom.stem not in args.only:
            continue
        total += 1
        joy = rom.stem == "JOY_DIVERGE_PERSIST"
        frames = 1 if rom.stem.startswith(("PPU_", "BG_", "DMA_")) else 24
        cmd = [
            args.binary,
            "verify-trace",
            "--rom",
            str(rom),
            "--steps",
            str(args.steps),
            "--num-envs",
            "4" if joy or rom.stem in {"tetris", "red"} else "1",
            "--frames-per-step",
            str(frames),
            "--action-gen",
            "striped" if joy else "seeded_random",
            "--render-bg",
            "--render-packed",
            "--mem-region",
            args.mem_region,
        ]
        if state:
            cmd += ["--state", state]
        cpu = json.loads(
            subprocess.check_output([*cmd, "--backend", "cpu", "--timing", "warp"])
        )
        gpu = json.loads(subprocess.check_output([*LOCK, *cmd, "--backend", "cuda"]))
        failed = {}
        for t, (left, right) in enumerate(zip(cpu["steps"], gpu["steps"], strict=True)):
            for env, (a, b) in enumerate(zip(left, right, strict=True)):
                if a["trap"] or b["trap"]:
                    failed.setdefault("trap", (t, env))
                for key, val in a.items():
                    if val != b[key]:
                        failed.setdefault(key, (t, env, val, b[key]))
        if cpu != gpu and not failed:
            failed["metadata or final state"] = True
        if args.warp_cuda:
            # A fresh worker releases the lock between ROMs and keeps all
            # imports that might initialize CUDA inside the locked process.
            worker = "from verify_blood_cuda import warp_reference; warp_reference()"
            env = dict(
                os.environ,
                PYTHONPATH=str(Path(__file__).resolve().parent)
                + os.pathsep
                + os.environ.get("PYTHONPATH", ""),
            )
            check = subprocess.run(
                [*LOCK, sys.executable, "-c", worker],
                env=env,
                input=json.dumps([str(rom), state, frames, gpu["steps"]]),
                text=True,
            )
            if check.returncode:
                failed["warp-cuda"] = check.returncode
        print(state or rom.stem, failed or "OK", flush=True)
        matched += int(not failed)
    print(f"{matched}/{total} traces matched")
    if matched != total or total == 0:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
