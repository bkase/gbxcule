"""Single GPU entry point. Run under flock --no-fork /tmp/t3-gb10-gpu.lock."""

import argparse
import fcntl
import os
import sys
import time
from pathlib import Path

from . import DEFAULT, LOCK, ROOT, SOURCE


def main():
    fd = next(
        (int(f.name) for f in Path("/proc/self/fd").iterdir() if f.resolve() == LOCK),
        None,
    )
    if fd is None:
        raise SystemExit(f"Use flock --no-fork {LOCK}")
    fcntl.flock(fd, fcntl.LOCK_UN)
    import torch

    from gbxcule.rl import blood_cuda
    from gbxcule.rl.blood_haunted_env import GpuLease
    from tools.haunted_scaling import forks
    from tools.haunted_wave1 import run

    blood_cuda.LIBRARY = Path("target/haunted_wave2_rl.so").absolute()
    forks.OUT = SOURCE / "haunted_h3"
    run.ROOT = ROOT
    ROOT.mkdir(exist_ok=True, parents=True)
    if sys.argv[1:2] == ["test"]:
        os.environ["GBXCULE_SKIP_WARP_WARMUP"] = "1"
        torch.optim.AdamW([torch.nn.Parameter(torch.zeros(()))])
        import pytest

        class Guard:
            def pytest_collection_finish(self):
                fcntl.flock(fd, fcntl.LOCK_EX)
                torch.cuda.init()

            def pytest_runtest_teardown(self):
                from gbxcule.rl.blood_kanto_env import share_gpu

                share_gpu()

        raise SystemExit(
            pytest.main(
                [
                    "-q",
                    "tests/test_haunted_rl.py",
                    "tests/test_haunted_wave2.py",
                    "-k",
                    "cuda",
                    *sys.argv[2:],
                ],
                plugins=[Guard()],
            )
        )
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode", choices=["walk", "train", "eval", "distill"])
    p.add_argument("name")
    p.add_argument("--seed", type=int, default=2131)
    p.add_argument("--checkpoint", type=Path, default=DEFAULT)
    p.add_argument("--updates", type=int, default=3200)
    p.add_argument("--resume")
    p.add_argument("--bridge")
    p.add_argument("--cave", action="store_true")
    p.add_argument("--data", default="examples")
    p.add_argument("--routes", type=int, nargs="+")
    p.add_argument("--trials", type=int, default=24)
    p.add_argument("--starts", type=int, nargs="+")
    p.add_argument("--horizon", type=int, default=768)
    p.add_argument("--scale", type=float, default=0.17)
    args = p.parse_args()
    if args.mode in ("train", "distill"):
        from .train import train as execute

        if args.mode == "distill":
            from .distill import train as execute
        # Materialize optimizer dependencies outside the lock.
        torch.optim.AdamW([torch.nn.Parameter(torch.zeros(()))])
    else:
        from .rollout import rollout as execute
    fcntl.flock(fd, fcntl.LOCK_EX)
    torch.cuda.init()

    class SharedLease(GpuLease):
        def tick(self, force=False):
            super().tick(force or time.monotonic() - self.acquired >= 0.2)

    lease = SharedLease()
    try:
        execute(args, lease)
    finally:
        lease.tick(True)
        print(f"peak {lease.longest:.3f}s waiting {lease.wait:.3f}s")
        fcntl.flock(fd, fcntl.LOCK_UN)


if __name__ == "__main__":
    main()
