"""Compile a hardened policy to a local ROM and shareable BPS and IPS patches."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from gbxcule.rl.haunted_sm83 import (
    bps_patch,
    compile_rom,
    expand_pyboy_state,
    ips_patch,
)
from gbxcule.rl.haunted_spec import (
    HauntedConfig,
    dummy_checkpoint,
    load_checkpoint,
    save_checkpoint,
)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rom", type=Path, default=Path("red.gb"))
    parser.add_argument("--out", type=Path, default=Path("target/haunted_red.gb"))
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--checkpoint", type=Path)
    source.add_argument(
        "--dummy",
        type=int,
        metavar="EXPERTS",
        help="synthetic checkpoint for conformance",
    )
    parser.add_argument(
        "--capture-frame",
        type=int,
        help="earliest frame after committing a button to capture the next screen",
    )
    parser.add_argument("--cadence", type=int, choices=[16, 24], default=24)
    parser.add_argument(
        "--sampling-scale",
        type=float,
        help="optional Gumbel-max logit scale (e.g. 0.02)",
    )
    parser.add_argument("--seed", type=int, default=1989)
    parser.add_argument(
        "--state",
        type=Path,
        help="also expand a stock PyBoy state for the new SRAM size",
    )
    args = parser.parse_args()
    rom = args.rom.read_bytes()
    out: Path = args.out
    out.parent.mkdir(exist_ok=True, parents=True)
    if out.suffix != ".gb" or out.resolve() == args.rom.resolve():
        parser.error("choose a separate output .gb file")
    if args.dummy is not None:
        cfg = HauntedConfig(n_experts=args.dummy)
        args.checkpoint = out.with_suffix(".ckpt")
        save_checkpoint(args.checkpoint, cfg, dummy_checkpoint(cfg))
    cfg, tensors = load_checkpoint(args.checkpoint)
    build = compile_rom(
        rom,
        cfg,
        tensors,
        args.cadence,
        capture_frame=args.capture_frame,
        sampling_scale=args.sampling_scale,
        seed=args.seed,
    )
    out.write_bytes(build.rom)
    out.with_suffix(".ips").write_bytes(ips_patch(rom, build))
    out.with_suffix(".bps").write_bytes(bps_patch(rom, build))
    if args.state:
        dest = out.with_suffix(".state")
        if dest.resolve() == args.state.resolve():
            parser.error("refusing to overwrite the original save state")
        dest.write_bytes(expand_pyboy_state(args.state.read_bytes()))
    print(
        json.dumps(
            dict(
                rom=str(out),
                ips=str(out.with_suffix(".ips")),
                bps=str(out.with_suffix(".bps")),
                added_banks=build.banks_used,
                symbols=build.symbols,
            ),
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
