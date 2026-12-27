"""Offline compiler and single-lane CUDA-vs-interpreter differential tests."""

import subprocess
from pathlib import Path

import pytest

from tools.sm83_recompiler.__main__ import generate
from tools.sm83_recompiler.isa import (
    ALL,
    C,
    Graph,
    H,
    N,
    Z,
    decode,
    instruction,
    load_rom,
)

ROM = Path("red.gb")
SRC = Path("blood/gbxcule_cuda/csrc")


def test_flags_and_banks():
    data = bytearray(1 << 20)
    data[:8] = bytes.fromhex("3c 18 00 af 20 fa 04 c9")
    g = Graph(bytes(data), 0, (0,), ((0, 8),))
    assert g.needed[(0, 0)] == 0
    assert g.needed[(3, 0)] == Z | C
    assert g.needed[(6, 0)] == Z | H | N
    assert instruction(data, (0x4000, 0)).key != (0, 0)
    data[0x3FFF] = 0xCD
    data[0x7FFF] = 0xF0
    for key in [(0x3FFF, 0), (0x7FFF, 1), (0xFFFF, 1)]:
        with pytest.raises(ValueError):
            instruction(data, key)
    data[0x7FFF] = 0xCB
    with pytest.raises(ValueError):
        instruction(data, (0x7FFF, 1))
    for cb in range(256):
        i = decode(bytes([0xCB, cb]), (0, 0))
        assert i.define == (ALL if cb < 64 else H | Z | N if cb < 128 else 0)
        assert i.use == (C if 16 <= cb < 32 else 0)


def test_rom_guard(tmp_path):
    path = tmp_path / "changed.gb"
    path.write_bytes(bytes(1 << 20))
    with pytest.raises(ValueError, match="SHA-256"):
        load_rom(path)


@pytest.mark.skipif(not ROM.exists(), reason="requires a local red.gb")
def test_cpu(tmp_path):
    rom = load_rom(ROM)
    header, manifest = generate(rom)
    assert (header, manifest) == generate(rom)
    (tmp_path / "sm83_red_compiled.cuh").write_text(header)
    kernel = (SRC / "gbxcule_cuda.cu").read_text().split("D U color(")[0]
    kernel = kernel.replace("#include <cuda_runtime.h>", "")
    (tmp_path / "emulator.hpp").write_text(kernel + "\n}\n")
    anchors = ",".join("0x" + pc for pc in manifest["entries"])
    rows = []
    for j in range(512):
        op = bytes([j, 0, 0]) if j < 256 else bytes([0xCB, j - 256])
        i = decode(op, (0x200, 0))
        row = [
            len(i.raw),
            i.cycles,
            i.taken,
            i.use,
            i.define,
            int(i.conditional),
            int(i.flow == "next"),
        ]
        rows.append("{" + ",".join(map(str, row)) + "}")
    (tmp_path / "cases.hpp").write_text(
        "constexpr U anchors[]={"
        + anchors
        + "};\n"
        + "constexpr U encodings[][7]={"
        + ",".join(rows)
        + "};\n"
    )
    exe = tmp_path / "cpu"
    subprocess.run(
        [
            "g++",
            "-std=c++17",
            "-O2",
            "-fno-strict-aliasing",
            "-DGBXCULE_RL",
            "-DGBXCULE_STATIC_RECOMPILER=1",
            "-I",
            str(SRC),
            "-I",
            str(tmp_path),
            "tests/sm83/cpu.cpp",
            "-o",
            str(exe),
        ],
        check=True,
    )
    subprocess.run([exe], check=True)
