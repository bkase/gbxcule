"""Host bindings for the synchronous AlphaGlitch DMG CUDA engine.

One Engine owns an active batch and an independent, persistent device archive.
Input arrays are uint8 masks, one per environment or [frames, environments].
The low through high bits mean A, B, Select, Start, Right, Left, Up, Down.
"""

import ctypes as ct
import operator
from importlib.metadata import distribution
from pathlib import Path

import numpy as np
from numpy.typing import ArrayLike

ROOT = Path(__file__).resolve().parents[2]
LIBRARY = ROOT / "blood/gbxcule_cuda/csrc/libgbxcule_tas.so"
CART_BYTES = 32768
TELEMETRY = np.dtype(
    [
        (field, dtype)
        for dtype, fields in (
            ("<u8", "cycles instructions wram_hash"),
            ("<u4", "frame first_non_rom_frame non_rom_instrs"),
            ("<u2", "pc sp af bc de hl first_non_rom_pc sp_min sp_max event_bits_set"),
            ("u1", "pc_region_mask trapped trap_opcode rom_bank"),
            ("u1", "cur_map x y party_count bag_count badges hof_flag text_box_id"),
            ("u1", "menu_cursor menu_swap save_status credits_mons"),
        )
        for field in fields.split()
    ],
    align=True,
)
assert TELEMETRY.itemsize == 72
WRITE = np.dtype(
    [
        ("cycles", "<u8"),
        ("frame", "<u4"),
        ("address", "<u2"),
        ("before", "u1"),
        ("after", "u1"),
    ]
)


def _bindings():
    if not LIBRARY.is_file():
        raise FileNotFoundError(f"Run blood/build_tas.sh to build {LIBRARY}")
    lib = ct.CDLL(str(LIBRARY))
    ptr, u32, size, rc = ct.c_void_p, ct.c_uint32, ct.c_size_t, ct.c_int
    for name, result, *args in [
        ("create", rc, ct.POINTER(ptr), u32, u32, ptr, size, ptr),
        ("destroy", None, ptr),
        ("error", ct.c_char_p, rc),
        ("state_bytes", size),
        ("device_bytes", size, ptr),
        ("reset_cold", rc, ptr, ptr, u32, ptr, u32),
        ("power_cycle", rc, ptr, ptr, u32),
        ("step_frames", rc, ptr, ptr, u32, u32),
        ("step_cycles", rc, ptr, ptr, u32),
        ("play", rc, ptr, ptr, u32, ptr, u32, rc),
        ("peek_wram", rc, ptr, ptr, u32, ptr),
        ("journal", rc, ptr, u32, ct.c_uint8, u32, u32, ptr),
        ("snapshot_to_pool", rc, ptr, ptr, ptr, u32),
        ("restore_from_pool", rc, ptr, ptr, ptr, u32),
        ("fork", rc, ptr, ptr),
        ("telemetry", rc, ptr, ptr),
        ("read_bus", rc, ptr, u32, ptr),
        ("read_cart", rc, ptr, u32, ptr),
        ("read_state", rc, ptr, u32, ptr),
    ]:
        fn = getattr(lib, "gb_tas_" + name)
        fn.restype = result
        fn.argtypes = args
    return lib


def _integer(value, low, high):
    value = operator.index(value)
    if not low <= value <= high:
        raise ValueError(f"expected an integer in [{low}, {high}], got {value}")
    return value


def _array(data, limit, dtype):
    x = np.asarray(data)
    if x.dtype.kind not in "iu" or not x.size or x.min() < 0 or x.max() >= limit:
        raise ValueError(f"expected nonempty integers in [0, {limit})")
    return np.ascontiguousarray(x, dtype=dtype)


class Engine:
    """MBC3 DMG batch, initialized at PyBoy frame zero with zeroed SRAM."""

    def __init__(
        self,
        count: int = 1,
        pool_size: int = 0,
        rom: str | Path | bytes = ROOT / "red.gb",
        *,
        boot: bytes | None = None,
    ):
        self.count = _integer(count, 1, 32768)
        self.pool_size = _integer(pool_size, 0, 32768)
        image = Path(rom).read_bytes() if isinstance(rom, (Path, str)) else bytes(rom)
        if boot is None:
            package = distribution("pyboy")
            if package.version != "2.6.1":
                raise RuntimeError("The replay target is PyBoy 2.6.1")
            boot_path = package.locate_file("pyboy/core/bootrom_dmg.bin")
            boot = Path(str(boot_path)).read_bytes()
        if len(boot) != 256:
            raise ValueError("Expected a 256-byte DMG boot ROM")
        self._lib = _bindings()
        self._handle = ct.c_void_p()
        self._check(
            self._lib.gb_tas_create(
                ct.byref(self._handle),
                self.count,
                self.pool_size,
                image,
                len(image),
                bytes(boot),
            )
        )

    def _check(self, rc):
        if rc:
            error = self._lib.gb_tas_error(rc).decode()
            if rc == 1:
                raise ValueError(
                    f"{error} (check MBC3 ROM, unique destinations and occupied slots)"
                )
            raise RuntimeError(f"CUDA error {rc} ({error})")

    @property
    def _ptr(self):
        if not self._handle:
            raise RuntimeError("Engine is closed")
        return self._handle

    @property
    def device_bytes(self) -> int:
        """Current CUDA allocations, including pool, ROM and reusable scratch."""
        return self._lib.gb_tas_device_bytes(self._ptr)

    @property
    def state_bytes(self) -> int:
        return self._lib.gb_tas_state_bytes()

    def close(self):
        if getattr(self, "_handle", None):
            self._lib.gb_tas_destroy(self._handle)
            self._handle = ct.c_void_p()

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.close()

    def __del__(self):
        self.close()

    def _ids(self, envs):
        if envs is None:
            return None
        x = np.asarray(envs)
        if x.dtype.kind == "b":
            if x.shape != (self.count,):
                raise ValueError("Expected a boolean mask with one entry per env")
            x = np.flatnonzero(x)
            if not x.size:
                return x.astype(np.uint32)
        if x.ndim > 1:
            raise ValueError("Expected a vector of environment indices")
        return _array(x, self.count, np.uint32)

    def reset_cold(self, envs: ArrayLike | None = None, cart=None):
        """Reset all or selected envs. Optionally supply one or n SRAM images."""
        ids = self._ids(envs)
        n = self.count if ids is None else ids.size
        if n == 0:
            return
        rows = 0
        if cart is not None:
            if isinstance(cart, (bytes, bytearray, memoryview)):
                cart = np.frombuffer(cart, dtype=np.uint8)
            cart = _array(cart, 256, np.uint8)
            if cart.shape not in ((CART_BYTES,), (1, CART_BYTES), (n, CART_BYTES)):
                raise ValueError("Expected 32 KiB per SRAM image")
            rows = cart.size // CART_BYTES
        self._check(
            self._lib.gb_tas_reset_cold(
                self._ptr,
                None if ids is None else ids.ctypes.data,
                n,
                None if cart is None else cart.ctypes.data,
                rows,
            )
        )

    def power_cycle(self, envs: ArrayLike | None = None):
        """Restart selected DMGs with only their own battery SRAM retained."""
        ids = self._ids(envs)
        if ids is not None and not ids.size:
            return
        self._check(
            self._lib.gb_tas_power_cycle(
                self._ptr,
                None if ids is None else ids.ctypes.data,
                self.count if ids is None else ids.size,
            )
        )

    def _masks(self, masks):
        x = np.asarray(masks)
        if x.ndim == 0:
            return np.full(self.count, _integer(x.item(), 0, 255), dtype=np.uint8)
        if x.ndim not in (1, 2) or x.shape[-1] != self.count:
            raise ValueError("Expected masks shaped (count,) or (frames, count)")
        return _array(x, 256, np.uint8)

    def step_frames(self, masks: ArrayLike = 0, frames: int | None = None):
        """Hold a scalar or vector, or play a frame-major matrix in one launch."""
        data = self._masks(masks)
        rows = data.size // self.count
        n = rows if frames is None else _integer(frames, 1, 0xFFFFFFFF)
        if rows not in (1, n):
            raise ValueError("Input rows must equal frames or one")
        self._check(self._lib.gb_tas_step_frames(self._ptr, data.ctypes.data, rows, n))

    def step_cycles(self, masks: ArrayLike, cycles: int):
        """Advance exactly this many DMG T-cycles, even within an instruction."""
        data = self._masks(masks)
        if data.size != self.count:
            raise ValueError("Expected one input row")
        n = _integer(cycles, 1, 0xFFFFFFFF)
        self._check(self._lib.gb_tas_step_cycles(self._ptr, data.ctypes.data, n))

    def play(self, masks: ArrayLike, lengths: ArrayLike, *, cycles: bool = False):
        """Play len(lengths) lanes independently. A zero length skips a lane."""
        amounts = _array(lengths, 2**32, np.uint32)
        n = amounts.size
        if amounts.ndim != 1 or n > self.count:
            raise ValueError("Expected a length per active lane")
        x = np.asarray(masks)
        if x.ndim == 0:
            x = np.full(n, _integer(x.item(), 0, 255), np.uint8)
        if x.ndim not in (1, 2) or x.shape[-1] != n:
            raise ValueError("Expected one mask column per active lane")
        data = _array(x, 256, np.uint8)
        self._check(
            self._lib.gb_tas_play(
                self._ptr,
                data.ctypes.data,
                data.size // n,
                amounts.ctypes.data,
                n,
                cycles,
            )
        )

    def peek_wram(self, addresses: ArrayLike) -> np.ndarray:
        """Gather WRAM bytes at CPU addresses for every lane."""
        a = _array(addresses, 0xE000, np.uint32)
        if a.ndim != 1 or a.min() < 0xC000 or a.size > 8192:
            raise ValueError("Expected a vector of WRAM addresses")
        data = np.empty((self.count, len(a)), np.uint8)
        self._check(
            self._lib.gb_tas_peek_wram(
                self._ptr, a.ctypes.data, len(a), data.ctypes.data
            )
        )
        return data

    def journal(
        self, n: int, mask: int, frames: int, capacity: int = 8192
    ) -> list[np.ndarray]:
        """Advance n lanes and log SRAM stores and tick ends (address 0xffff)."""
        n = _integer(n, 1, self.count)
        capacity = _integer(capacity, 1, 0xFFFFFFFF)
        data = np.empty((n, capacity), WRITE)
        self._check(
            self._lib.gb_tas_journal(
                self._ptr,
                n,
                _integer(mask, 0, 255),
                _integer(frames, 1, 0xFFFFFFFF),
                capacity,
                data.ctypes.data,
            )
        )
        if np.any(data[:, 0]["cycles"] >= capacity):
            raise OverflowError("SRAM journal too small, restore and retry")
        return [row[1 : 1 + int(row[0]["cycles"])] for row in data]

    def _transfer(self, fn, envs, slots, save):
        ids = self._ids(envs)
        pool = _array(slots, self.pool_size, np.uint32)
        if ids is None or ids.shape != pool.shape:
            raise ValueError("Expected matching vectors of environments and slots")
        src, dst = (ids, pool) if save else (pool, ids)
        self._check(fn(self._ptr, src.ctypes.data, dst.ctypes.data, ids.size))

    def snapshot_to_pool(self, envs: ArrayLike, slots: ArrayLike):
        self._transfer(self._lib.gb_tas_snapshot_to_pool, envs, slots, True)

    def restore_from_pool(self, slots: ArrayLike, envs: ArrayLike):
        self._transfer(self._lib.gb_tas_restore_from_pool, envs, slots, False)

    def fork(self, parent_slots: ArrayLike):
        """Replace every active environment from its specified archive parent."""
        slots = _array(parent_slots, self.pool_size, np.uint32)
        if slots.shape != (self.count,):
            raise ValueError("Expected one parent slot per env")
        self._check(self._lib.gb_tas_fork(self._ptr, slots.ctypes.data))

    def telemetry(self) -> np.ndarray:
        out = np.empty(self.count, dtype=TELEMETRY)
        self._check(self._lib.gb_tas_telemetry(self._ptr, out.ctypes.data))
        return out

    def _read(self, fn, env, length):
        out = np.empty(length, dtype=np.uint8)
        self._check(fn(self._ptr, _integer(env, 0, self.count - 1), out.ctypes.data))
        return out

    def read_bus(self, env: int = 0) -> np.ndarray:
        return self._read(self._lib.gb_tas_read_bus, env, 65536)

    def read_cart(self, env: int = 0) -> np.ndarray:
        return self._read(self._lib.gb_tas_read_cart, env, CART_BYTES)

    def read_state(self, env: int = 0) -> bytes:
        """Opaque complete machine image for exact identity comparisons."""
        return self._read(self._lib.gb_tas_read_state, env, self.state_bytes).tobytes()
