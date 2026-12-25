"""OBS_V1 / OBS_V2c, HAUNTED_NET_V1 and the haunted_ckpt.v1 wire format.

All inference values are integers. An activation q represents 8*q/127, including
the recurrent and residual streams. A projection accumulates a full signed dot
before scaling, never wrapping partial sums. All divisions round ties away from
zero except the explicit floor operations in RMS. Axis order is output, input.
"""

from __future__ import annotations

import hashlib
import json
import math
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import ArrayLike, NDArray

FORMAT = "haunted_ckpt.v1"
OBS_SIZE = 138
# OBS_V2c replaces only V1's duplicate samples, retaining all vector offsets.
HUD_V2C = (
    (0, 2),
    (0, 3),
    (0, 4),
    (0, 5),
    (11, 5),
    (13, 5),
    (14, 5),
    (15, 5),
    (16, 5),
    (14, 6),
    (16, 6),
    (14, 9),
    (14, 15),
    (16, 9),
    (16, 15),
    (14, 10),
    (16, 10),
    (14, 1),
    (14, 2),
    (16, 1),
)
GRID = tuple((r, c) for r in range(1, 18, 2) for c in range(0, 20, 2))
HUD_V1 = GRID[60:80]
ACT_RANGE = 8
QMAX = 127
MT4_DECAY_RAWS = (128, 192, 224, 240)
MT4_SLOW_RAWS = (128, 224, 248, 254)
ACTION_MASKS = (0, 1, 2, 8, 64, 128, 32, 16)
EMBED_GROUPS = (0,) * 110 + (1, 2, 3) * 8 + (4, 5, 6, 7)
BytesLike = Sequence[int] | bytes | NDArray[np.uint8]
Tensors = Mapping[str, NDArray[Any]]


def extract_obs(
    vram: BytesLike,
    oam: BytesLike,
    io_regs: BytesLike,
    prev_action: int = 0,
    sabotage_flag: int = 0,
    *,
    compact: bool = False,
) -> NDArray[np.uint8]:
    """Read only the hardware windows starting at $8000, $FE00 and $FF00."""
    if len(vram) < 8192 or len(oam) < 160 or len(io_regs) < 76:
        raise ValueError("incomplete VRAM/OAM/IO snapshot")
    if not 0 <= prev_action < 8 or sabotage_flag not in (0, 1):
        raise ValueError("invalid previous action or sabotage bit")
    lcdc, sy, sx, wy, wx = (int(io_regs[i]) for i in (0x40, 0x42, 0x43, 0x4A, 0x4B))
    wy >>= 3
    wx = max(0, (wx - 7) >> 3)
    sy >>= 3
    sx >>= 3
    bg = 0x1C00 if lcdc & 8 else 0x1800
    win = 0x1C00 if lcdc & 64 else 0x1800
    obs = np.zeros(OBS_SIZE, dtype=np.uint8)
    i = 0
    for row, col in GRID + (HUD_V2C if compact else HUD_V1):
        if lcdc & 32 and row >= wy and col >= wx:
            addr = win + 32 * (row - wy) + (col - wx)
        else:
            addr = bg + 32 * ((row + sy) & 31) + ((col + sx) & 31)
        obs[i] = vram[addr]
        i += 1
    for j in range(0, 160, 4):
        y, x, tile = int(oam[j]), int(oam[j + 1]), int(oam[j + 2])
        if 8 <= y < 152 and 8 <= x < 168:
            obs[i : i + 3] = y >> 3, x >> 3, tile
            i += 3
            if i == 134:
                break
    obs[134:] = prev_action, sabotage_flag, (lcdc >> 3) & 15, (sy & 1) | ((sx & 1) << 1)
    return obs


@dataclass(frozen=True)
class HauntedConfig:
    d_model: int = 64
    d_ff: int = 128
    n_experts: int = 8
    n_blocks: int = 1
    compact: bool = False
    mt4_decay_raws: tuple[int, int, int, int] = MT4_DECAY_RAWS

    def __post_init__(self) -> None:
        if type(self.compact) is not bool:
            raise ValueError("compact must be a boolean")
        if any(
            type(v) is not int
            for v in (self.d_model, self.d_ff, self.n_experts, self.n_blocks)
        ):
            raise ValueError("dimensions must be integers")
        rates = self.mt4_decay_raws
        if (
            not isinstance(rates, (list, tuple))
            or len(rates) != 4
            or any(type(rate) is not int or not 0 <= rate <= 255 for rate in rates)
        ):
            raise ValueError("expected four unsigned Q0.8 MT4 decay bytes")
        # Accept JSON arrays while keeping the frozen configuration hashable.
        object.__setattr__(self, "mt4_decay_raws", tuple(rates))
        if not 4 <= self.d_model <= 128 or self.d_model % 4:
            raise ValueError("d_model must be a multiple of four in [4,128]")
        if not 1 <= self.d_ff <= 256 or not 1 <= self.n_experts <= 128:
            raise ValueError("invalid FFN dimensions")
        if self.n_blocks not in (1, 2):
            raise ValueError("expected one or two blocks")


def tensor_shapes(cfg: HauntedConfig) -> dict[str, tuple[int, ...]]:
    d, f, e, b = cfg.d_model, cfg.d_ff, cfg.n_experts, cfg.n_blocks
    shapes: dict[str, tuple[int, ...]] = {
        "enc": (d, OBS_SIZE),
        "state_in": (d, d),
        "state_out": (d, d),
        "up": (b, e, f, d),
        "down": (b, e, d, f),
    }
    shapes.update({k + "_scale": v[:-1] for k, v in shapes.items()})
    return dict(shapes, embed=(8, 256), router=(b, e, d), head=(8, d))


def _dtype(name: str) -> np.dtype[Any]:
    return np.dtype("<u2" if name.endswith("_scale") else "i1")


def validate_checkpoint(cfg: HauntedConfig, tensors: Tensors) -> None:
    shapes = tensor_shapes(cfg)
    if set(shapes) != set(tensors):
        raise ValueError(f"unexpected or missing tensors: {set(shapes) ^ set(tensors)}")
    for name, shape in shapes.items():
        x = tensors[name]
        if x.shape != shape or x.dtype != _dtype(name):
            raise ValueError(f"{name} must be {_dtype(name)} {shape}")
        if (
            name != "embed"
            and not name.endswith("_scale")
            and (x.min() < -1 or x.max() > 1)
        ):
            raise ValueError(f"{name} is not ternary")


def save_checkpoint(path: str | Path, cfg: HauntedConfig, tensors: Tensors) -> None:
    validate_checkpoint(cfg, tensors)
    root = Path(path)
    root.mkdir(parents=True, exist_ok=True)
    entries = {}
    for name, x in tensors.items():
        data = x.tobytes(order="C")
        (root / f"{name}.bin").write_bytes(data)
        entries[name] = dict(
            file=f"{name}.bin",
            shape=list(x.shape),
            dtype=x.dtype.name,
            sha256=hashlib.sha256(data).hexdigest(),
        )
    config = asdict(cfg)
    if not cfg.compact:  # Keep the original V1 wire representation.
        config.pop("compact")
    if cfg.mt4_decay_raws == MT4_DECAY_RAWS:
        config.pop("mt4_decay_raws")
    manifest = dict(format=FORMAT, config=config, tensors=entries)
    (root / "manifest.json").write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n"
    )


def load_checkpoint(path: str | Path) -> tuple[HauntedConfig, dict[str, NDArray[Any]]]:
    root = Path(path)
    m = json.loads((root / "manifest.json").read_text())
    if m.get("format") != FORMAT:
        raise ValueError("unsupported checkpoint format")
    cfg = HauntedConfig(**m["config"])
    shapes = tensor_shapes(cfg)
    if set(m["tensors"]) != set(shapes):
        raise ValueError("unexpected or missing tensors")
    tensors = {}
    for name, shape in shapes.items():
        meta = m["tensors"][name]
        dtype = _dtype(name)
        if (
            meta["file"] != f"{name}.bin"
            or meta["shape"] != list(shape)
            or meta["dtype"] != dtype.name
        ):
            raise ValueError(f"invalid {name} descriptor")
        data = (root / f"{name}.bin").read_bytes()
        if hashlib.sha256(data).hexdigest() != meta["sha256"]:
            raise ValueError(f"{name} SHA-256 mismatch")
        tensors[name] = np.frombuffer(data, dtype=dtype).reshape(shape).copy()
    validate_checkpoint(cfg, tensors)
    return cfg, tensors


DEFAULT_CONFIG = HauntedConfig()


def dummy_checkpoint(
    cfg: HauntedConfig = DEFAULT_CONFIG, seed: int = 1989, density: float = 0.25
) -> dict[str, NDArray[Any]]:
    """Reproducible sparse stress fixture, with distinct per-row scales."""
    rng = np.random.default_rng(seed)
    tensors = {}
    for name, shape in tensor_shapes(cfg).items():
        if name == "embed":
            x = rng.integers(-64, 65, size=shape, dtype=np.int8)
        elif name.endswith("_scale"):
            x = rng.integers(24, 81, size=shape, dtype=np.uint16)
        else:
            x = rng.choice([-1, 0, 1], shape, p=[density / 2, 1 - density, density / 2])
            x = x.astype(np.int8)
        tensors[name] = x
    return tensors


def _round(x: NDArray[Any], divisor: int) -> NDArray[np.int64]:
    return np.sign(x) * ((np.abs(x) + divisor // 2) // divisor)


def _clip(x: NDArray[Any]) -> NDArray[np.int8]:
    return np.clip(x, -QMAX, QMAX).astype(np.int8)


def rms_norm_clip(values: ArrayLike) -> NDArray[np.int8]:
    """One raw mean-square unit of epsilon, integer sqrt, then quantize."""
    x = np.asarray(values, dtype=np.int64)
    rms = math.isqrt(int(x @ x) // len(x) + 1)
    return _clip(_round(x * QMAX, ACT_RANGE * rms))


def gelu_approx(q: int) -> int:
    x = q * ACT_RANGE / QMAX
    y = x * (1 + math.tanh(math.sqrt(2 / math.pi) * (x + 0.044715 * x**3))) / 2
    return round(y * QMAX / ACT_RANGE)


# Two's complement byte indexing, including the unused -128 entry.
GELU_LUT = np.array([gelu_approx((i ^ 128) - 128) for i in range(256)], dtype=np.int8)


def forward_logits(
    cfg: HauntedConfig,
    tensors: Tensors,
    obs: ArrayLike | bytes,
    state: ArrayLike | None = None,
) -> tuple[NDArray[np.int16], tuple[int, ...], NDArray[np.int8]]:
    """One integer decision. The caller freezes state and action during takeover."""

    def project(name: str, x: NDArray[Any], *index: int) -> NDArray[np.int64]:
        acc = tensors[name][index] @ x.astype(np.int64)
        return _round(acc * tensors[name + "_scale"][index], 256)

    raw = np.frombuffer(obs, np.uint8) if isinstance(obs, bytes) else np.asarray(obs)
    if raw.shape != (OBS_SIZE,):
        raise ValueError("invalid OBS_V1 shape")
    old = (
        np.zeros(cfg.d_model, np.int64)
        if state is None
        else np.asarray(state, np.int64)
    )
    if old.shape != (cfg.d_model,):
        raise ValueError("invalid MT4 shape")
    x = _clip(project("enc", tensors["embed"][EMBED_GROUPS, raw]))
    decay = np.repeat(cfg.mt4_decay_raws, cfg.d_model // 4)
    h = _clip(_round(old * decay, 256) + project("state_in", rms_norm_clip(x)))
    x = _clip(x.astype(np.int16) + _clip(project("state_out", h)))
    experts = []
    for b in range(cfg.n_blocks):
        n = rms_norm_clip(x).astype(np.int32)
        e = int(np.argmax(tensors["router"][b] @ n))
        experts.append(e)
        hidden = GELU_LUT[_clip(project("up", n, b, e))]
        x = _clip(x.astype(np.int16) + _clip(project("down", hidden, b, e)))
    logits = tensors["head"] @ rms_norm_clip(x).astype(np.int32)
    return logits.astype(np.int16), tuple(experts), h


def forward(
    cfg: HauntedConfig,
    tensors: Tensors,
    obs: ArrayLike | bytes,
    state: ArrayLike | None = None,
) -> tuple[int, tuple[int, ...], NDArray[np.int8]]:
    logits, experts, h = forward_logits(cfg, tensors, obs, state)
    return int(np.argmax(logits)), experts, h


def gumbel_table(scale: float) -> tuple[int, ...]:
    """Quantiles of standard Gumbel noise in raw head-score units."""
    if not 0.001 <= scale <= 10:
        raise ValueError("sampling scale must be in [0.001, 10]")
    return tuple(
        round(-math.log(-math.log((i + 0.5) / 256)) / scale) for i in range(256)
    )


def sample_action(logits: ArrayLike, seed: int, scale: float = 0.02) -> tuple[int, int]:
    """Optional discrete Gumbel-max approximation to softmax(scale * logits).

    Consume eight xorshift16 draws only when committing a ghost decision.
    The returned second value is the next seed. Greedy inference uses no RNG.
    """
    if not 1 <= seed <= 65535:
        raise ValueError("expected a nonzero 16-bit seed")
    table = gumbel_table(scale)
    scores = np.asarray(logits, np.int32).copy()
    for i in range(8):
        seed ^= (seed << 7) & 65535
        seed ^= seed >> 9
        seed ^= (seed << 8) & 65535
        scores[i] += table[seed >> 8]
    return int(np.argmax(scores)), seed
