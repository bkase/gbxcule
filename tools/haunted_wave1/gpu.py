"""Run under flock --no-fork. Release during imports and CPU-only work."""

import fcntl
import sys
from pathlib import Path


def main():
    path = Path("/tmp/t3-gb10-gpu.lock")
    fd = next(
        (int(f.name) for f in Path("/proc/self/fd").iterdir() if f.resolve() == path),
        None,
    )
    if fd is None:
        raise SystemExit(f"Launch with flock --no-fork {path}")
    fcntl.flock(fd, fcntl.LOCK_UN)
    import torch

    from gbxcule.rl.blood_haunted_env import GpuLease

    if sys.argv[1] == "test":
        import pytest

        # pytest runs CPU contracts separately, before acquiring the lease.
        class Lock:
            def pytest_collection_finish(self):
                fcntl.flock(fd, fcntl.LOCK_EX)

            def pytest_runtest_teardown(self):
                from gbxcule.rl.blood_kanto_env import share_gpu

                share_gpu()

        raise SystemExit(
            pytest.main(
                ["-q", "tests/test_haunted_rl.py", "-k", "cuda", *sys.argv[2:]],
                plugins=[Lock()],
            )
        )
    from .run import arguments, run

    args = arguments()
    fcntl.flock(fd, fcntl.LOCK_EX)
    torch.cuda.init()
    lease = GpuLease()
    try:
        run(args, lease)
    finally:
        lease.tick(True)
        print(f"Peak GPU segment {lease.longest:.3f}s, waiting {lease.wait:.2f}s")


if __name__ == "__main__":
    main()
