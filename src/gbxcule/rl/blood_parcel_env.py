"""Live Pokémon Red MBC3 vectors with direct rollout writes and masked reset."""

from __future__ import annotations

import ctypes as ct
from dataclasses import dataclass
from pathlib import Path

import torch
from torch import Tensor

from gbxcule.core.cartridge import CartType, parse_cartridge_header
from gbxcule.core.state_io import load_pyboy_state
from gbxcule.rl.blood_cuda import check, compiled_rom, launch

PIXELS = (1, 72, 20)
FEATURES = (
    "map",
    "x",
    "y",
    "battle",
    "dialogue",
    "hp",
    "level",
    "bag",
    "parcel",
    "delivered",
    "got_flag",
    "step",
    "prev_action",
    "last_reward",
    "joy_ignore",
    "text_box",
    *(f"action_{i}" for i in range(8)),
    *(f"d74e_{i}" for i in range(8)),
    "facing",
    *(f"facing_{i}" for i in range(4)),
    "moved",
    "box",
    "stage",
    "menu",
    "scripted_text",
    "cursor",
    "script_flags",
    *(f"cursor_{i}" for i in range(4)),
)
SENSES = len(FEATURES)


@dataclass(frozen=True)
class Rewards:
    snow: float = 0.01
    pickup: float = 5.0
    delivery: float = 10.0
    item: float = 0.05
    dialogue: float = 0.0  # At most once per episode, even if enabled.
    step: float = 0.0
    discovery: float = 0.0
    curiosity: bool = True


DEFAULT_REWARDS = Rewards()


class _Config(ct.Structure):
    _fields_ = [
        *((k, ct.c_uint32) for k in ("n", "limit", "slots", "curiosity")),
        *(
            (k, ct.c_float)
            for k in (
                "snow",
                "pickup",
                "delivery",
                "item",
                "dialogue",
                "step",
                "discovery",
            )
        ),
        ("stagger", ct.c_uint32),
        ("end_on_faint", ct.c_uint32),
    ]


# Flat GbState in gbxcule_cuda.h. Unspecified fields are zero at state load.
class _State(ct.Structure):
    _fields_ = [
        *(
            (k, ct.c_uint64)
            for k in ["instr_count", "cycle_count", "live", "snapshot", "sub", "last"]
        ),
        *(
            (k, ct.c_uint32)
            for k in [
                "pc",
                "sp",
                "a",
                "f",
                "b",
                "c",
                "d",
                "e",
                "h",
                "l",
                "ime",
                "ime_delay",
                "halted",
                "frame_cycle",
                "trap",
                "trap_opcode",
                "ie",
                "irq",
                "select",
                "action",
                "serial_len",
                "overflow",
                "div",
                "tac",
                "tima",
                "tma",
                "delay",
                "lcdc",
                "ly",
                "lyc",
                "wy",
                "stat",
                "prev",
                "dot",
                "window",
                "next_dot",
                "boot",
                "enabled",
                "lo",
                "hi",
                "bank",
                "mode",
                "rom0",
                "rom1",
                "ram_off",
                "rtc_sel",
                "latched",
                "reserved",
            ]
        ),
    ]


class _Machine(ct.Structure):
    _fields_ = [
        ("count", ct.c_uint32),
        ("banks", ct.c_uint32),
        *(
            (k, ct.c_void_p)
            for k in ["rom", "ram", "cart", "serial", "planes", "trapped"]
        ),
    ]


class _Vector:
    def __init__(self, n: int, rom: Tensor):
        self.ram = torch.empty((n, 16896), device=rom.device, dtype=torch.uint8)
        self.cart = torch.empty((n, 32768), device=rom.device, dtype=torch.uint8)
        self.serial = torch.zeros((n, 1024), device=rom.device, dtype=torch.uint8)
        self.planes = torch.zeros((60, n), device=rom.device, dtype=torch.int32)
        self.trapped = torch.zeros(1, device=rom.device, dtype=torch.int32)
        self.machine = _Machine(
            n,
            rom.numel() // 16384,
            rom.data_ptr(),
            self.ram.data_ptr(),
            self.cart.data_ptr(),
            self.serial.data_ptr(),
            self.planes.data_ptr(),
            self.trapped.data_ptr(),
        )
        self.handle = ct.byref(self.machine)


def _initial(state_path: str | Path, rom: Tensor) -> _Vector:
    """Mirror gbxcule_core.load_state with Warp timing and Python state offsets."""
    s = load_pyboy_state(state_path, expected_cart_ram_size=32768)
    if s.bootrom_enabled or s.ly >= 154 or len(s.cart_ram) not in (32767, 32768):
        raise ValueError("Expected a post-boot Pokémon Red DMG state")
    cycles = min(s.cpu_cycles or s.lcd_clock, 2**63 - 1)
    mode = s.stat & 3
    state = _State(
        cycle_count=cycles,
        last=cycles,
        pc=s.pc,
        sp=s.sp,
        a=s.a,
        f=s.f & 240,
        b=s.b,
        c=s.c,
        d=s.d,
        e=s.e,
        h=s.h,
        l=s.l_reg,
        ime=s.ime,
        halted=s.halted,
        ie=s.ie,
        irq=s.if_reg,
        select=48,
        div=(s.div << 8) | (s.div_counter & 255),
        tac=s.tac,
        tima=s.tima,
        tma=s.tma,
        lcdc=s.lcdc,
        ly=s.ly,
        lyc=s.lyc,
        wy=s.wy,
        stat=s.stat,
        prev=((1 << mode) & 7) | ((s.ly == s.lyc) << 3),
        dot=s.lcd_clock % 456,
        window=max(0, s.ly - s.wy),
        enabled=s.rambank_enabled & 1,
        lo=s.rombank & 255,
        hi=s.rombank >> 8,
        bank=s.rambank,
        mode=s.memorymodel & 1,
        rom1=(max(1, s.rombank & 127) * 16384) % rom.numel(),
        ram_off=(s.rambank & 3) * 8192,
    )
    io = bytearray(s.io_ports + s.non_io_ram1 + s.hram + bytes([s.ie]))
    io[:3] = bytes((0xCF, s.serial_sb, s.serial_sc))
    io[4:8] = bytes((s.div, s.tima, s.tma, s.tac))
    io[15] = s.if_reg
    io[64:70] = bytes((s.lcdc, s.stat, s.scy, s.scx, s.ly, s.lyc))
    io[71:76] = bytes((s.bgp, s.obp0, s.obp1, s.wy, s.wx))
    ram = bytearray(s.vram + s.wram + s.oam + s.non_io_ram0 + io)
    # The Warp reader treats the ROM bank as a u16, consuming one extra
    # byte of PyBoy v15 cartridge data. Blood pads the final byte with zero.
    cart = bytearray(s.cart_ram.ljust(32768, b"\x00"))
    image = _Vector(1, rom)
    for dst, data in (
        (image.planes, bytearray(state)),
        (image.ram, ram),
        (image.cart, cart),
    ):
        dst.view(-1).copy_(torch.frombuffer(data, dtype=dst.dtype))
    return image


class BloodPokeredParcelEnv:
    """One live vector on the current CUDA device. Call methods on one stream.

    The done tensor is the reset mask. Reward/done describe the transition,
    pixels/senses always describe the next policy input (post-reset if done).
    WRAM and all 320 event bytes remain accessible as zero-copy tensor views.
    last holds the pre-reset location (map << 16 | x << 8 | y), parcel, D74E,
    step and float32 return bits. Recording leaves physical RAM at termination
    for independent verification. Stop at done before starting another recording.
    """

    num_actions = 8

    def __init__(
        self,
        rom_path: str | Path,
        state_path: str | Path,
        num_envs: int,
        *,
        max_steps: int = 2048,
        snow_size: int = 8192,
        rewards: Rewards = DEFAULT_REWARDS,
        frames: int = 24,
        release: int = 8,
        group: bool = True,
        stagger: bool = False,
        end_on_faint: bool = False,
    ):
        if not (0 < num_envs <= 1 << 20 and 0 < max_steps < 2**31):
            raise ValueError("Invalid environment count or episode length")
        if not 0 <= release <= frames < 2**31:
            raise ValueError("Invalid release or frame count")
        if not 0 < snow_size <= 65536 or snow_size & (snow_size - 1):
            raise ValueError("snow_size must be a power of two up to 65536")
        data = bytearray(Path(rom_path).read_bytes())
        spec = parse_cartridge_header(bytes(data))
        if (
            spec.cart_type != CartType.MBC3_RAM_BATTERY
            or spec.ram_byte_length != 32768
            or len(data) != spec.rom_byte_length
        ):
            raise ValueError("Expected a Pokémon Red ROM with 32 KiB MBC3 RAM")
        self._compiled = compiled_rom(data)
        self._rom = torch.frombuffer(data, dtype=torch.uint8).cuda()
        self.start = _initial(state_path, self._rom)
        n = self.num_envs = num_envs
        self.live = _Vector(n, self._rom)
        self.ram = self.live.ram
        self.wram = self.ram[:, 8192:16384]
        self.events = self.wram[:, 0x1747:0x1887]
        self.weights = rewards
        self.frames, self.release, self.group = frames, release, group
        self.cfg = ct.byref(
            _Config(
                n,
                max_steps,
                snow_size,
                rewards.curiosity,
                rewards.snow,
                rewards.pickup,
                rewards.delivery,
                rewards.item,
                rewards.dialogue,
                rewards.step,
                rewards.discovery,
                stagger,
                end_on_faint,
            )
        )
        self.initial_pixels = torch.empty(
            (1, *PIXELS), dtype=torch.uint8, device="cuda"
        )
        launch("render", self.start.handle, self.initial_pixels)
        self.last = torch.empty((n, 5), dtype=torch.int32, device="cuda")
        self.episodes = torch.empty((n, 20), dtype=torch.int32, device="cuda")
        self.snow = torch.empty((n, snow_size), dtype=torch.int16, device="cuda")
        self.stats = torch.zeros(25, device="cuda", dtype=torch.int32)
        self.total_reward = torch.zeros(2, device="cuda", dtype=torch.float64)
        self.keys = torch.zeros(n, device="cuda", dtype=torch.int32)
        self._ready = False

    def clear_stats(self) -> None:
        self.stats.zero_()
        self.total_reward.zero_()

    def reset(self, pixels: Tensor, senses: Tensor) -> None:
        check(pixels, torch.uint8, (self.num_envs, *PIXELS))
        check(senses, torch.float32, (self.num_envs, SENSES))
        if pixels.data_ptr() % 16:
            raise ValueError("Reset requires 16-byte aligned pixels")
        self.snow.zero_()
        self.clear_stats()
        launch(
            "restore",
            self.live.handle,
            self.start.handle,
            pixels,
            self.initial_pixels,
            None,
        )
        launch(
            "post",
            self.cfg,
            self.ram,
            self.start.ram,
            self.episodes,
            self.snow,
            None,
            senses,
            None,
            None,
            self.stats,
            self.total_reward,
            self.last,
        )
        self._ready = True

    @property
    def rom(self) -> Tensor:
        """Expose a patchable cartridge, revoking compilation before any write.

        Keep the original allocation immutable and alive for graphs already
        captured with it. Subsequent launches bind the writable copy.
        """
        if self._compiled:
            self._captured_rom = self._rom
            self._rom = self._rom.clone()
            self.live.machine.rom = self.start.machine.rom = self._rom.data_ptr()
            self._compiled = False
        return self._rom

    def _emulate(self, actions: Tensor) -> None:
        if not self.group:
            launch(
                "emulate_red" if self._compiled else "emulate_grouped",
                self.live.handle,
                actions,
                None,
                self.frames,
                self.release,
                None,
            )
            return
        # Stream order lets the emulator overwrite the keys with per-lane
        # work measurements as soon as the sort has consumed them.
        launch(
            "work_keys", self.num_envs, self.live.planes, self.ram, actions, self.keys
        )
        order = torch.argsort(self.keys, stable=True).int()
        launch(
            "emulate_red" if self._compiled else "emulate_grouped",
            self.live.handle,
            actions,
            order,
            self.frames,
            self.release,
            self.keys,
        )

    def start_recording(self) -> Tensor:
        """Initialize the native PPU latches after reset and return the first frame."""
        if self.num_envs != 1 or not self._ready:
            raise ValueError("Recording requires one reset machine")
        self._lines = torch.empty((144, 9), device="cuda", dtype=torch.uint8)
        frame = torch.empty((144, 160), device="cuda", dtype=torch.uint8)
        launch("frame", self.live.handle, None, self._lines, frame, 0, 0)
        return frame

    def _record(self, actions: Tensor, frames: Tensor) -> None:
        if not hasattr(self, "_lines"):
            raise RuntimeError("Call start_recording first")
        count = frames.shape[0]
        check(frames, torch.uint8, (count, 144, 160))
        if self.frames % count or not self.frames:
            raise ValueError("Samples per step must divide the frame interval")
        stride = self.frames // count
        for i, frame in enumerate(frames):
            held = min(stride, max(0, self.release - i * stride))
            launch("frame", self.live.handle, actions, self._lines, frame, stride, held)

    def step(
        self,
        actions: Tensor,
        pixels: Tensor,
        senses: Tensor,
        rewards: Tensor,
        dones: Tensor,
        mark=None,
        *,
        record: Tensor | None = None,
    ) -> None:
        if not self._ready:
            raise RuntimeError("Call reset before step")
        n = self.num_envs
        check(actions, torch.uint8, (n,))
        check(pixels, torch.uint8, (n, *PIXELS))
        check(senses, torch.float32, (n, SENSES))
        check(rewards, torch.float32, (n,))
        check(dones, torch.bool, (n,))
        if pixels.data_ptr() % 16:
            raise ValueError("Reset requires 16-byte aligned pixels")
        if record is None:
            self._emulate(actions)
        else:
            self._record(actions, record)
        if mark:
            mark("emulate")
        launch("render", self.live.handle, pixels)
        if mark:
            mark("render")
        launch(
            "post",
            self.cfg,
            self.ram,
            self.start.ram,
            self.episodes,
            self.snow,
            actions,
            senses,
            rewards,
            dones,
            self.stats,
            self.total_reward,
            self.last,
        )
        # Preserve the physical terminal RAM for the recording verifier.
        if record is None:
            launch(
                "restore",
                self.live.handle,
                self.start.handle,
                pixels,
                self.initial_pixels,
                dones,
            )
        if mark:
            mark("post")
