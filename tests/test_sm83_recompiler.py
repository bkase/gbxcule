"""Offline compiler and single-lane CUDA-vs-interpreter differential tests."""

import json
import subprocess
from pathlib import Path

import numpy as np
import pytest

from tools import profile_sm83
from tools.sm83_recompiler.__main__ import generate
from tools.sm83_recompiler.emit import Emitter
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


def test_lowered_diamond_and_guards():
    # JR Z skips a leaf call. Both branches reach the same exit.
    data = bytes.fromhex("28 03 cd 00 10 c3 00 20")
    graph = Graph(data.ljust(16384, b"\0"), 0, (0,), ((0, len(data)),))
    body = Emitter(graph).dag(
        0, calls={0x1000: ("s.sp+=2;", 16)}, exits={0x2000: "next"}
    )
    # The longer arm takes 8+24+16+16. A call leaves its stack residue.
    assert "left-dt <= 64" in body
    assert "red_push(s,w,0x5);" in body and "s.sp+=2;" in body
    assert "s.pc=8192; goto next;" in body
    assert "s.pc=4096; goto finish;" in Emitter(graph).dag(0)
    loop = Graph(bytes.fromhex("18 fe").ljust(16384, b"\0"), 0, (0,), ((0, 2),))
    with pytest.raises(ValueError, match="unbudgeted backedge"):
        Emitter(loop).dag(0)
    reti = Graph(bytes([0xD9]).ljust(16384, b"\0"), 0, (0,), ((0, 1),))
    with pytest.raises(ValueError, match="RETI"):
        Emitter(reti).dag(0)


def test_offline_profile(tmp_path, monkeypatch, capsys):
    # ROMX bank zero and ROM0 use separate profiler offsets.
    samples = np.zeros((4, 0x8001), dtype=np.uint64)
    samples[0:2, 0x10] = [2, 15]
    samples[0:2, 0x4000] = [3, 55]
    samples[0:2, 0x4001] = [2, 10]
    samples[2:, 0x8000] = [1, 20]
    raw = tmp_path / "sample.npz"
    symbols = tmp_path / "sample.sym"
    np.savez(raw, samples=samples)
    symbols.write_text("00:0010 fixed\n00:4000 switched\n")
    monkeypatch.setattr(
        "sys.argv", ["profile_sm83", "--report", str(raw), "--symbols", str(symbols)]
    )
    profile_sm83.main()
    source, scalar, compiled = map(json.loads, capsys.readouterr().out.splitlines())
    assert source["case"] == "sample"
    assert scalar["clock_percent"] == 80
    assert scalar["top"][0] == dict(
        entry="00:4000 switched", samples=5, clock_percent=65
    )
    assert compiled["top"][0]["entry"] == "01:4000"
    profile_sm83.report(samples, {})
    raw_scalar = json.loads(capsys.readouterr().out.splitlines()[0])
    assert raw_scalar["top"][0]["entry"] == "00:4000"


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
