"""Stream-ordered Blood kernels. All allocations belong to PyTorch."""

from __future__ import annotations

import ctypes as ct
import hashlib
from functools import cache
from pathlib import Path

import torch
from torch import Tensor

LIBRARY = (
    Path(__file__).resolve().parents[3] / "blood/gbxcule_cuda/csrc/libgbxcule_rl.so"
)


@cache
def _lib() -> ct.CDLL:
    if not LIBRARY.exists():
        raise FileNotFoundError("Run blood/build_rl.sh before using Blood PPO")
    lib = ct.CDLL(str(LIBRARY))
    types = {"p": ct.c_void_p, "u": ct.c_uint, "f": ct.c_float}
    for name, signature in {
        "emulate": "pppuu",
        "emulate_grouped": "pppuup",
        "work_keys": "upppp",
        "render": "pp",
        "frame": "ppppuu",
        "restore": "ppppp",
        "post": "pppppppppppp",
        "keys": "upppp",
        "unpack": "uppu",
        "sample": "uppppp",
        "gae": "uuppppffpppu",
        "ppo": "upppppfffpp",
        "fit": "uupppppppppffff",
        "kanto_fit": "uupppppppppffff",
        "kanto": "uuupppppppp",
        "kanto_memory": "uppp",
        "haunted_post": "uuuppppppppp",
        "haunted_q": "upppp",
        "haunted_obs": "upppp",
        "haunted_forward": "upppppp",
        "haunted_inject": "uppppppppp",
    }.items():
        func = getattr(lib, "rl_" + name)
        func.argtypes = [ct.c_void_p, *(types[t] for t in signature)]
        func.restype = ct.c_int
    if hasattr(lib, "rl_red_sha256"):
        lib.rl_red_sha256.argtypes = []
        lib.rl_red_sha256.restype = ct.c_char_p
        lib.rl_emulate_red.argtypes = lib.rl_emulate_grouped.argtypes
        lib.rl_emulate_red.restype = ct.c_int
    return lib


def compiled_rom(data: bytearray) -> bool:
    """Verify exactly the bytes about to be uploaded. Old ABI v7 stays scalar."""
    lib = _lib()
    return (
        hasattr(lib, "rl_red_sha256")
        and len(data) == 1 << 20
        and hashlib.sha256(data).hexdigest().encode() == lib.rl_red_sha256()
    )


def launch(name: str, *args) -> None:
    stream = torch.cuda.current_stream().cuda_stream
    code = getattr(_lib(), "rl_" + name)(
        stream, *(a.data_ptr() if isinstance(a, Tensor) else a for a in args)
    )
    if code:
        raise RuntimeError(f"Blood CUDA {name} failed with CUDA error {code}")


def check(x: Tensor, dtype: torch.dtype, shape: tuple[int, ...]) -> None:
    if (
        x.dtype != dtype
        or x.shape != shape
        or not x.is_contiguous()
        or not x.is_cuda
        or x.device.index != torch.cuda.current_device()
        or x.numel() == 0
        or x.numel() > 0xFFFFFFFF
    ):
        raise ValueError(f"Expected contiguous {dtype} {shape} on current CUDA device")


def kanto_memory(x: Tensor, sign: Tensor) -> Tensor:
    """Distillation-only batch equivalent of Student.memory from a zero state."""
    check(x, torch.float32, (len(x), 512))
    check(sign, torch.float32, (512,))
    history = torch.empty_like(x)
    launch("kanto_memory", len(x), x, sign, history)
    return history


def packed2bpp_to_bf16(
    pixels: Tensor, *, pool: bool = False, patches: bool = False
) -> Tensor:
    """Decode to NCHW, pooled NCHW, or [N,9,10,64] for an 8x8 convolution."""
    n = pixels.shape[0]
    check(pixels, torch.uint8, (n, 1, 72, 20))
    if pixels.data_ptr() % 4:
        raise ValueError("Packed input must be 4-byte aligned")
    if patches and pool:
        raise ValueError("Choose pooling or patch layout")
    shape = (1, 18, 20) if pool else (9, 10, 64) if patches else (1, 72, 80)
    out = torch.empty((n, *shape), dtype=torch.bfloat16, device=pixels.device)
    launch("unpack", n * 360, pixels, out, 2 if patches else int(pool))
    return out


def sample_logprob(
    head: Tensor, rng: Tensor, actions: Tensor, logp: Tensor, values: Tensor
) -> None:
    """Sample the eight Puffer actions. Supply nonzero per-lane RNG states."""
    n = head.shape[0]
    check(head, torch.float32, (n, 9))
    check(rng, torch.int32, (n,))
    check(actions, torch.uint8, (n,))
    check(logp, torch.float32, (n,))
    check(values, torch.float32, (n,))
    launch("sample", n, head, rng, actions, logp, values)


def fused_gae(
    rewards: Tensor,
    values: Tensor,
    dones: Tensor,
    last: Tensor,
    *,
    gamma: float = 0.999,
    gae_lambda: float = 0.98,
    normalize: bool = True,
    out: tuple[Tensor, Tensor] | None = None,
) -> tuple[Tensor, Tensor]:
    t, n = rewards.shape
    check(rewards, torch.float32, (t, n))
    check(values, torch.float32, (t, n))
    check(dones, torch.bool, (t, n))
    check(last, torch.float32, (n,))
    if out is None:
        out = torch.empty_like(values), torch.empty_like(values)
    for buf in out:
        check(buf, torch.float32, (t, n))
    moments = torch.zeros(2, device=values.device, dtype=torch.float64)
    launch(
        "gae",
        n,
        t,
        rewards,
        values,
        dones,
        last,
        gamma,
        gamma * gae_lambda,
        *out,
        moments,
        normalize,
    )
    return out


def ppo_gradient(
    head: Tensor,
    actions: Tensor,
    old: Tensor,
    adv: Tensor,
    returns: Tensor,
    stats: Tensor,
    *,
    clip: float,
    value_coef: float,
    entropy_coef: float,
) -> Tensor:
    """Differentiate PPO at [logits | value] and add minibatch means to stats."""
    n = head.shape[0]
    check(head, torch.float32, (n, 9))
    check(actions, torch.uint8, (n,))
    for x in old, adv, returns:
        check(x, torch.float32, (n,))
    # Keep the original four-metric interface for existing callers.
    expanded = stats.numel() == 4
    check(stats, torch.float32, (4 if expanded else 5,))
    metrics = stats.new_zeros(5) if expanded else stats
    grad = torch.empty_like(head)
    launch(
        "ppo",
        n,
        head,
        actions,
        old,
        adv,
        returns,
        clip,
        value_coef,
        entropy_coef,
        grad,
        metrics,
    )
    if expanded:
        stats.add_(metrics[:4])
    return grad
