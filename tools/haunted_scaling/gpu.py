"""GB10 runner. Use uv run flock --no-fork /tmp/t3-gb10-gpu.lock python -m ..."""

import fcntl
import sys
import time
from pathlib import Path


def run():
    lock = Path("/tmp/t3-gb10-gpu.lock")
    fd = next(
        (int(p.name) for p in Path("/proc/self/fd").iterdir() if p.resolve() == lock),
        None,
    )
    if fd is None:
        raise SystemExit(f"Run with flock --no-fork {lock}")
    # Don't occupy the GPU while importing Python modules and parsing arguments.
    fcntl.flock(fd, fcntl.LOCK_UN)
    import torch

    from gbxcule.rl.blood_kanto_env import share_gpu

    if sys.argv[1:] == ["forks"]:
        from .forks import main
    elif sys.argv[1:2] == ["nav"]:
        from .navigation import main
    else:
        from .experiment import main
    fcntl.flock(fd, fcntl.LOCK_EX)
    start = time.monotonic()
    peak = 0.0

    def pause(*, check=False, reset=False):
        nonlocal start, peak
        if reset:
            start = time.monotonic()
            return
        if check and time.monotonic() - start < 1.4:
            return
        torch.cuda.synchronize()
        peak = max(peak, time.monotonic() - start)
        share_gpu()
        start = time.monotonic()

    torch.cuda.init()
    pause()
    main(pause)
    pause()
    print("Longest timed GPU segment (s)", round(peak, 4))


if __name__ == "__main__":
    run()
