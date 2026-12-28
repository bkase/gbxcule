"""Warp kernels for CPU stepping."""

from __future__ import annotations

import os
from collections.abc import Callable
from typing import Any

from gbxcule.backends.common import Stage
from gbxcule.core.abi import CYCLES_PER_SCANLINE, OBS_DIM_DEFAULT, SCREEN_H, SERIAL_MAX
from gbxcule.core.cartridge import (
    BOOTROM_SIZE,
    CART_RAM_BANK_SIZE,
    CART_ROM_BANK_SIZE,
    CART_STATE_BANK_MODE,
    CART_STATE_BOOTROM_ENABLED,
    CART_STATE_MBC_KIND,
    CART_STATE_RAM_BANK,
    CART_STATE_RAM_ENABLE,
    CART_STATE_ROM_BANK_HI,
    CART_STATE_ROM_BANK_LO,
    CART_STATE_RTC_DAYS_HIGH,
    CART_STATE_RTC_DAYS_LOW,
    CART_STATE_RTC_HOURS,
    CART_STATE_RTC_LAST_CYCLE,
    CART_STATE_RTC_LATCH,
    CART_STATE_RTC_LATCHED_DAYS_HIGH,
    CART_STATE_RTC_LATCHED_DAYS_LOW,
    CART_STATE_RTC_LATCHED_HOURS,
    CART_STATE_RTC_LATCHED_MINUTES,
    CART_STATE_RTC_LATCHED_SECONDS,
    CART_STATE_RTC_MINUTES,
    CART_STATE_RTC_SECONDS,
    CART_STATE_RTC_SELECT,
    CART_STATE_STRIDE,
    MBC_KIND_MBC1,
    MBC_KIND_MBC3,
    MBC_KIND_MBC5,
    MBC_KIND_ROM_ONLY,
)
from gbxcule.core.isa_sm83 import iter_cb, iter_unprefixed
from gbxcule.kernels.cpu_step_builder import (
    OpcodeTemplate,
    build_cpu_step_kernel,
    get_template_body,
)

MEM_SIZE = 65_536
CYCLES_PER_FRAME = 70_224
LINES_PER_FRAME = 154
RTC_CYCLES_PER_SECOND = 4_194_304

ROM_LIMIT = 0x8000
CART_RAM_START = 0xA000
CART_RAM_END = 0xC000

_wp: Any | None = None
_warp_initialized = False
_cpu_step_kernels: dict[tuple[str, int, int, int, int, int], Callable[..., Any]] = {}
_warp_warmed_devices: set[str] = set()


def _configure_warp(wp: Any) -> None:
    mode = os.environ.get("GBXCULE_WARP_MODE")
    if mode:
        wp.config.mode = mode

    raw_optimization_level = os.environ.get("GBXCULE_WARP_OPTIMIZATION_LEVEL")
    if raw_optimization_level is not None:
        try:
            optimization_level = int(raw_optimization_level)
        except ValueError as exc:
            raise ValueError(
                "GBXCULE_WARP_OPTIMIZATION_LEVEL must be an integer from 0 to 3"
            ) from exc
        if optimization_level not in range(4):
            raise ValueError(
                "GBXCULE_WARP_OPTIMIZATION_LEVEL must be an integer from 0 to 3"
            )
        wp.config.optimization_level = optimization_level

    if os.environ.get("GBXCULE_WARP_VERIFY_CUDA") == "1":
        wp.config.verify_cuda = True


def get_warp() -> Any:  # type: ignore[no-untyped-def]
    """Import Warp and initialize once."""
    global _wp, _warp_initialized
    if _wp is None:
        import warp as wp

        _configure_warp(wp)
        _wp = wp
        globals()["wp"] = wp
    if not _warp_initialized:
        _wp.init()
        _warp_initialized = True
    return _wp


def get_cpu_step_kernel(  # type: ignore[no-untyped-def]
    stage: Stage = "emulate_only",
    obs_dim: int = OBS_DIM_DEFAULT,
):
    """Return the CPU step kernel for a given stage (cached)."""
    global _cpu_step_kernels
    debug_trap_rst38 = 1 if os.environ.get("GBXCULE_TRAP_RST38") else 0
    debug_trap_pc = 0
    trap_pc_env = os.environ.get("GBXCULE_TRAP_PC")
    if trap_pc_env:
        try:
            debug_trap_pc = int(trap_pc_env, 0) & 0xFFFF
        except ValueError:
            debug_trap_pc = 0
    debug_max_instr = 0
    max_instr_env = os.environ.get("GBXCULE_MAX_INSTR")
    if max_instr_env:
        try:
            debug_max_instr = max(0, int(max_instr_env, 0))
        except ValueError:
            debug_max_instr = 0
    debug_watch_addr = 0
    watch_addr_env = os.environ.get("GBXCULE_WATCH_ADDR")
    if watch_addr_env:
        try:
            debug_watch_addr = int(watch_addr_env, 0) & 0xFFFF
        except ValueError:
            debug_watch_addr = 0
    key = (
        stage,
        obs_dim,
        debug_trap_rst38,
        debug_trap_pc,
        debug_max_instr,
        debug_watch_addr,
    )
    if key in _cpu_step_kernels:
        return _cpu_step_kernels[key]

    get_warp()

    from gbxcule.kernels.cpu_templates import (
        alu,
        bitops,
        jumps,
        loads,
        misc,
        post_step,
        stack,
    )

    template_map = {
        "nop": misc.template_nop,
        "di": misc.template_di,
        "ei": misc.template_ei,
        "halt": misc.template_halt,
        "jp_a16": jumps.template_jp_a16,
        "jr_r8": jumps.template_jr_r8,
        "jr_nz_r8": jumps.template_jr_nz_r8,
        "jr_z_r8": jumps.template_jr_z_r8,
        "jr_nc_r8": jumps.template_jr_nc_r8,
        "jr_c_r8": jumps.template_jr_c_r8,
        "jp_nz_a16": jumps.template_jp_nz_a16,
        "jp_z_a16": jumps.template_jp_z_a16,
        "jp_nc_a16": jumps.template_jp_nc_a16,
        "jp_c_a16": jumps.template_jp_c_a16,
        "jp_hl": jumps.template_jp_hl,
        "ld_r8_d8": loads.template_ld_r8_d8,
        "ld_r16_d16": loads.template_ld_r16_d16,
        "ld_r8_r8": loads.template_ld_r8_r8,
        "ld_hl_d8": loads.template_ld_hl_d8,
        "ld_sp_d16": loads.template_ld_sp_d16,
        "ld_sp_hl": loads.template_ld_sp_hl,
        "ld_a16_a": loads.template_ld_a16_a,
        "ld_a_a16": loads.template_ld_a_a16,
        "ld_a16_sp": loads.template_ld_a16_sp,
        "ldh_a8_a": loads.template_ldh_a8_a,
        "ldh_a_a8": loads.template_ldh_a_a8,
        "ldh_c_a": loads.template_ldh_c_a,
        "ldh_a_c": loads.template_ldh_a_c,
        "ld_a_bc": loads.template_ld_a_bc,
        "ld_a_de": loads.template_ld_a_de,
        "ld_bc_a": loads.template_ld_bc_a,
        "ld_de_a": loads.template_ld_de_a,
        "ld_hl_inc_a": loads.template_ld_hl_inc_a,
        "ld_hl_dec_a": loads.template_ld_hl_dec_a,
        "ld_a_hl_inc": loads.template_ld_a_hl_inc,
        "ld_a_hl_dec": loads.template_ld_a_hl_dec,
        "inc_r8": alu.template_inc_r8,
        "dec_r8": alu.template_dec_r8,
        "inc_hl": alu.template_inc_hl,
        "dec_hl": alu.template_dec_hl,
        "inc_r16": alu.template_inc_r16,
        "dec_r16": alu.template_dec_r16,
        "inc_sp": alu.template_inc_sp,
        "dec_sp": alu.template_dec_sp,
        "add_hl_r16": alu.template_add_hl_r16,
        "add_hl_sp": alu.template_add_hl_sp,
        "add_sp_e8": alu.template_add_sp_e8,
        "ld_hl_sp_e8": alu.template_ld_hl_sp_e8,
        "add_a_r8": alu.template_add_a_r8,
        "add_a_hl": alu.template_add_a_hl,
        "add_a_d8": alu.template_add_a_d8,
        "adc_a_r8": alu.template_adc_a_r8,
        "adc_a_hl": alu.template_adc_a_hl,
        "adc_a_d8": alu.template_adc_a_d8,
        "sub_a_r8": alu.template_sub_a_r8,
        "sub_a_hl": alu.template_sub_a_hl,
        "sub_a_d8": alu.template_sub_a_d8,
        "sbc_a_r8": alu.template_sbc_a_r8,
        "sbc_a_hl": alu.template_sbc_a_hl,
        "sbc_a_d8": alu.template_sbc_a_d8,
        "and_a_r8": alu.template_and_a_r8,
        "and_a_hl": alu.template_and_a_hl,
        "and_a_d8": alu.template_and_a_d8,
        "or_a_r8": alu.template_or_a_r8,
        "or_a_hl": alu.template_or_a_hl,
        "or_a_d8": alu.template_or_a_d8,
        "xor_a_r8": alu.template_xor_a_r8,
        "xor_a_hl": alu.template_xor_a_hl,
        "xor_a_d8": alu.template_xor_a_d8,
        "cp_a_r8": alu.template_cp_a_r8,
        "cp_a_hl": alu.template_cp_a_hl,
        "cp_a_d8": alu.template_cp_a_d8,
        "daa": alu.template_daa,
        "cpl": alu.template_cpl,
        "scf": alu.template_scf,
        "ccf": alu.template_ccf,
        "rlca": bitops.template_rlca,
        "rrca": bitops.template_rrca,
        "rla": bitops.template_rla,
        "rra": bitops.template_rra,
        "ld_hl_r8": loads.template_ld_hl_r8,
        "ld_r8_hl": loads.template_ld_r8_hl,
        "cb_rlc_r8": bitops.template_cb_rlc_r8,
        "cb_rlc_hl": bitops.template_cb_rlc_hl,
        "cb_rrc_r8": bitops.template_cb_rrc_r8,
        "cb_rrc_hl": bitops.template_cb_rrc_hl,
        "cb_rl_r8": bitops.template_cb_rl_r8,
        "cb_rl_hl": bitops.template_cb_rl_hl,
        "cb_rr_r8": bitops.template_cb_rr_r8,
        "cb_rr_hl": bitops.template_cb_rr_hl,
        "cb_sla_r8": bitops.template_cb_sla_r8,
        "cb_sla_hl": bitops.template_cb_sla_hl,
        "cb_sra_r8": bitops.template_cb_sra_r8,
        "cb_sra_hl": bitops.template_cb_sra_hl,
        "cb_swap_r8": bitops.template_cb_swap_r8,
        "cb_swap_hl": bitops.template_cb_swap_hl,
        "cb_srl_r8": bitops.template_cb_srl_r8,
        "cb_srl_hl": bitops.template_cb_srl_hl,
        "cb_bit_r8": bitops.template_cb_bit_r8,
        "cb_bit_hl": bitops.template_cb_bit_hl,
        "cb_res_r8": bitops.template_cb_res_r8,
        "cb_res_hl": bitops.template_cb_res_hl,
        "cb_set_r8": bitops.template_cb_set_r8,
        "cb_set_hl": bitops.template_cb_set_hl,
        "push_r16": stack.template_push_r16,
        "pop_r16": stack.template_pop_r16,
        "push_af": stack.template_push_af,
        "pop_af": stack.template_pop_af,
        "call_a16": stack.template_call_a16,
        "call_nz_a16": stack.template_call_nz_a16,
        "call_z_a16": stack.template_call_z_a16,
        "call_nc_a16": stack.template_call_nc_a16,
        "call_c_a16": stack.template_call_c_a16,
        "ret": stack.template_ret,
        "ret_nz": stack.template_ret_nz,
        "ret_z": stack.template_ret_z,
        "ret_nc": stack.template_ret_nc,
        "ret_c": stack.template_ret_c,
        "reti": stack.template_reti,
        "rst_00": stack.template_rst_00,
        "rst_08": stack.template_rst_08,
        "rst_10": stack.template_rst_10,
        "rst_18": stack.template_rst_18,
        "rst_20": stack.template_rst_20,
        "rst_28": stack.template_rst_28,
        "rst_30": stack.template_rst_30,
        "rst_38": stack.template_rst_38,
    }

    opcode_templates: list[OpcodeTemplate] = []
    for spec in iter_unprefixed():
        if spec.template_key is None:
            continue
        template = template_map.get(spec.template_key)
        if template is None:
            raise KeyError(f"Missing template for key: {spec.template_key}")
        opcode_templates.append(
            OpcodeTemplate(spec.opcode, template, spec.replacements)
        )
    cb_opcode_templates: list[OpcodeTemplate] = []
    for spec in iter_cb():
        if spec.template_key is None:
            continue
        template = template_map.get(spec.template_key)
        if template is None:
            raise KeyError(f"Missing template for key: {spec.template_key}")
        cb_opcode_templates.append(
            OpcodeTemplate(spec.opcode, template, spec.replacements)
        )

    default_template = OpcodeTemplate(0x00, misc.template_trap_unprefixed, {})
    cb_default_template = OpcodeTemplate(0x00, misc.template_trap_cb, {})
    constants = {
        "MEM_SIZE": MEM_SIZE,
        "CYCLES_PER_FRAME": CYCLES_PER_FRAME,
        "CYCLES_PER_SCANLINE": CYCLES_PER_SCANLINE,
        "LINES_PER_FRAME": LINES_PER_FRAME,
        "SCREEN_H": SCREEN_H,
        "ROM_LIMIT": ROM_LIMIT,
        "CART_RAM_START": CART_RAM_START,
        "CART_RAM_END": CART_RAM_END,
        "CART_ROM_BANK_SIZE": CART_ROM_BANK_SIZE,
        "CART_RAM_BANK_SIZE": CART_RAM_BANK_SIZE,
        "BOOTROM_SIZE": BOOTROM_SIZE,
        "CART_STATE_STRIDE": CART_STATE_STRIDE,
        "CART_STATE_MBC_KIND": CART_STATE_MBC_KIND,
        "CART_STATE_RAM_ENABLE": CART_STATE_RAM_ENABLE,
        "CART_STATE_ROM_BANK_LO": CART_STATE_ROM_BANK_LO,
        "CART_STATE_ROM_BANK_HI": CART_STATE_ROM_BANK_HI,
        "CART_STATE_RAM_BANK": CART_STATE_RAM_BANK,
        "CART_STATE_BANK_MODE": CART_STATE_BANK_MODE,
        "CART_STATE_BOOTROM_ENABLED": CART_STATE_BOOTROM_ENABLED,
        "CART_STATE_RTC_SELECT": CART_STATE_RTC_SELECT,
        "CART_STATE_RTC_LATCH": CART_STATE_RTC_LATCH,
        "CART_STATE_RTC_SECONDS": CART_STATE_RTC_SECONDS,
        "CART_STATE_RTC_MINUTES": CART_STATE_RTC_MINUTES,
        "CART_STATE_RTC_HOURS": CART_STATE_RTC_HOURS,
        "CART_STATE_RTC_DAYS_LOW": CART_STATE_RTC_DAYS_LOW,
        "CART_STATE_RTC_DAYS_HIGH": CART_STATE_RTC_DAYS_HIGH,
        "CART_STATE_RTC_LAST_CYCLE": CART_STATE_RTC_LAST_CYCLE,
        "CART_STATE_RTC_LATCHED_SECONDS": CART_STATE_RTC_LATCHED_SECONDS,
        "CART_STATE_RTC_LATCHED_MINUTES": CART_STATE_RTC_LATCHED_MINUTES,
        "CART_STATE_RTC_LATCHED_HOURS": CART_STATE_RTC_LATCHED_HOURS,
        "CART_STATE_RTC_LATCHED_DAYS_LOW": CART_STATE_RTC_LATCHED_DAYS_LOW,
        "CART_STATE_RTC_LATCHED_DAYS_HIGH": CART_STATE_RTC_LATCHED_DAYS_HIGH,
        "RTC_CYCLES_PER_SECOND": RTC_CYCLES_PER_SECOND,
        "MBC_KIND_ROM_ONLY": MBC_KIND_ROM_ONLY,
        "MBC_KIND_MBC1": MBC_KIND_MBC1,
        "MBC_KIND_MBC3": MBC_KIND_MBC3,
        "MBC_KIND_MBC5": MBC_KIND_MBC5,
        "OBS_DIM": obs_dim,
        "SERIAL_MAX": SERIAL_MAX,
        "DEBUG_TRAP_RST38": debug_trap_rst38,
        "DEBUG_TRAP_PC": debug_trap_pc,
        "DEBUG_MAX_INSTR": debug_max_instr,
        "DEBUG_WATCH_ADDR": debug_watch_addr,
    }

    post_step_templates: list[Any] = []
    if stage == "reward_only":
        post_step_templates = [post_step.template_reward_v0]
    elif stage == "obs_only":
        post_step_templates = [post_step.template_obs_v0]
    elif stage == "full_step":
        post_step_templates = [
            post_step.template_obs_v0,
            post_step.template_reward_v0,
        ]

    post_step_body: list[Any] = []
    for template in post_step_templates:
        post_step_body.extend(get_template_body(template, {}))

    kernel = build_cpu_step_kernel(
        opcode_templates,
        default_template,
        constants,
        cb_opcode_templates=cb_opcode_templates,
        cb_default_template=cb_default_template,
        post_step_body=post_step_body,
    )
    _cpu_step_kernels[key] = kernel
    return kernel


def _warmup_warp_device(
    device_name: str,
    *,
    stage: Stage = "emulate_only",
    obs_dim: int = OBS_DIM_DEFAULT,
) -> None:
    """Warm up Warp on a specific device by compiling the CPU kernel once."""
    warmed_key = f"{device_name}:{stage}:{obs_dim}"
    if warmed_key in _warp_warmed_devices:
        return
    wp = get_warp()
    device = wp.get_device(device_name)
    mem = wp.zeros(1 * MEM_SIZE, dtype=wp.uint8, device=device)
    zeros_rom = wp.zeros(CART_ROM_BANK_SIZE, dtype=wp.uint8, device=device)
    zeros_bootrom = wp.zeros(BOOTROM_SIZE, dtype=wp.uint8, device=device)
    zeros_cart_ram = wp.zeros(CART_RAM_BANK_SIZE, dtype=wp.uint8, device=device)
    zeros_cart_state = wp.zeros(CART_STATE_STRIDE, dtype=wp.int32, device=device)
    zeros_i32 = wp.zeros(1, dtype=wp.int32, device=device)
    zeros_i64 = wp.zeros(1, dtype=wp.int64, device=device)
    zeros_u8 = wp.zeros(1, dtype=wp.uint8, device=device)
    zeros_serial = wp.zeros(1 * SERIAL_MAX, dtype=wp.uint8, device=device)
    zeros_serial_len = wp.zeros(1, dtype=wp.int32, device=device)
    zeros_trap_flag = wp.zeros(1, dtype=wp.int32, device=device)
    zeros_trap_pc = wp.zeros(1, dtype=wp.int32, device=device)
    zeros_trap_opcode = wp.zeros(1, dtype=wp.int32, device=device)
    zeros_trap_kind = wp.zeros(1, dtype=wp.int32, device=device)
    zeros_scanline_cycle = wp.zeros(1, dtype=wp.int32, device=device)
    zeros_ly = wp.zeros(1, dtype=wp.int32, device=device)
    zeros_window_line = wp.zeros(1, dtype=wp.int32, device=device)
    zeros_stat_prev = wp.zeros(1, dtype=wp.uint8, device=device)
    zeros_lcdc_latch = wp.zeros(SCREEN_H, dtype=wp.uint8, device=device)
    zeros_scx_latch = wp.zeros(SCREEN_H, dtype=wp.uint8, device=device)
    zeros_scy_latch = wp.zeros(SCREEN_H, dtype=wp.uint8, device=device)
    zeros_bgp_latch = wp.zeros(SCREEN_H, dtype=wp.uint8, device=device)
    zeros_wx_latch = wp.zeros(SCREEN_H, dtype=wp.uint8, device=device)
    zeros_wy_latch = wp.zeros(SCREEN_H, dtype=wp.uint8, device=device)
    zeros_win_line_latch = wp.zeros(SCREEN_H, dtype=wp.uint8, device=device)
    zeros_obp0_latch = wp.zeros(SCREEN_H, dtype=wp.uint8, device=device)
    zeros_obp1_latch = wp.zeros(SCREEN_H, dtype=wp.uint8, device=device)
    zeros_f32 = wp.zeros(1, dtype=wp.float32, device=device)
    zeros_obs = wp.zeros(obs_dim, dtype=wp.float32, device=device)
    kernel = get_cpu_step_kernel(stage=stage, obs_dim=obs_dim)
    wp.launch(
        kernel,
        dim=1,
        inputs=[
            mem,
            zeros_rom,
            zeros_bootrom,
            zeros_cart_ram,
            zeros_cart_state,
            1,
            0,
            0,
            zeros_i32,
            zeros_i32,
            zeros_i32,
            zeros_i32,
            zeros_i32,
            zeros_i32,
            zeros_i32,
            zeros_i32,
            zeros_i32,
            zeros_i32,
            zeros_i64,
            zeros_i64,
            zeros_i32,
            zeros_trap_flag,
            zeros_trap_pc,
            zeros_trap_opcode,
            zeros_trap_kind,
            zeros_i32,
            zeros_u8,
            zeros_serial,
            zeros_serial_len,
            zeros_u8,
            zeros_i32,
            zeros_i32,
            zeros_i32,
            zeros_i32,
            zeros_i32,
            zeros_i32,
            zeros_i32,
            zeros_scanline_cycle,
            zeros_ly,
            zeros_window_line,
            zeros_stat_prev,
            zeros_lcdc_latch,
            zeros_scx_latch,
            zeros_scy_latch,
            zeros_bgp_latch,
            zeros_wx_latch,
            zeros_wy_latch,
            zeros_win_line_latch,
            zeros_obp0_latch,
            zeros_obp1_latch,
            0,
            zeros_f32,
            zeros_obs,
            0,
            0,
        ],
        device=device,
    )
    wp.synchronize()
    _warp_warmed_devices.add(warmed_key)


def warmup_warp_cpu(
    *,
    stage: Stage = "emulate_only",
    obs_dim: int = OBS_DIM_DEFAULT,
) -> None:
    """Warm up Warp on CPU by compiling the CPU kernel once."""
    import os

    if os.environ.get("GBXCULE_SKIP_WARP_WARMUP") == "1":
        return
    _warmup_warp_device("cpu", stage=stage, obs_dim=obs_dim)


def warmup_warp_cuda(
    device: str = "cuda:0",
    *,
    stage: Stage = "emulate_only",
    obs_dim: int = OBS_DIM_DEFAULT,
) -> None:
    """Warm up Warp on CUDA by compiling the CPU kernel once."""
    import os

    if os.environ.get("GBXCULE_SKIP_WARP_WARMUP") == "1":
        return
    _warmup_warp_device(device, stage=stage, obs_dim=obs_dim)
