"""CPU-only tests for learned C.1 memories and the actual MBC5 program."""

from __future__ import annotations

import json
import shutil
import subprocess
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from gbxcule.rl import haunted_sm83 as hw
from gbxcule.rl.haunted_verify import apply_bps, apply_ips
from tools.haunted_arch.bench import challenge
from tools.haunted_neural.blood import instrument
from tools.haunted_neural.data import HERE
from tools.haunted_neural.kernels import attractor, execute, hebb, mt4, relax, update
from tools.haunted_neural.link import compile_cart
from tools.haunted_neural.model import Memory, Net, attend, pack, replay, step
from tools.haunted_neural.train import distances, fit_row, milestone, responses
from tools.haunted_neural.verify import blood, footprint, pyboy, verify


def checkpoint(name="transfer"):
    return Net.load(HERE / "checkpoints" / f"{name}.npz")


@pytest.fixture(scope="module")
def carts(tmp_path_factory):
    if not Path("red.gb").exists():
        pytest.skip("Needs local clean US Red")
    root = tmp_path_factory.mktemp("hopfield")
    return {
        key: compile_cart(checkpoint(key), root / f"{key}.gb")
        for key in ("small", "large", "lean", "transfer")
    }


@pytest.fixture(scope="module")
def runner(carts, tmp_path_factory):
    if not shutil.which("blood"):
        pytest.skip("Needs Blood compiler in PATH")
    path = tmp_path_factory.mktemp("blood") / "runner"
    instrument(carts["transfer"].build.symbols, path)
    return path


@pytest.mark.parametrize("name", ["small", "large", "lean", "transfer"])
def test_linked_cold_boot_and_abort(carts, name):
    net, cart = checkpoint(name), carts[name]
    build = cart.build
    assert (
        len(build.rom) == 8 * 1024 * 1024 and build.rom[0x147:0x14A] == b"\x1b\x08\x04"
    )
    assert build.banks_used <= 448 and footprint(net, cart)["sram_bytes"] < 8192
    assert build.rom[0x41 * hw.BANK : 0x41 * hw.BANK + 256] == bytes(
        i.bit_count() for i in range(256)
    )
    trace, timing = pyboy(cart, challenge(2400), audit=True)
    checked = verify(net, trace)
    assert checked["commits"] >= 70 and checked["releases"] >= 8
    assert checked["routes"] > 1 and checked["visited_keys"] > 1
    assert timing["captures"] > checked["commits"]  # aborted, unpublished captures
    assert timing["register_checks"] > 1000
    assert 0 < timing["rom_read_m"]["max"] < max(trace.active) < max(trace.full)
    assert 4 in trace.physical and 20 in trace.physical
    if name == "transfer":
        assert checked["wraps"] >= 1 and checked["writes"] < checked["commits"]
        assert max(trace.full) < 100000
        source = Path("red.gb").read_bytes()
        assert apply_ips(source, hw.ips_patch(source, build)) == build.rom
        assert apply_bps(source, hw.bps_patch(source, build)) == build.rom


@pytest.mark.parametrize("name", ["small", "large", "lean", "transfer"])
def test_blood_commit_parity_and_bus_guard(carts, runner, name):
    net = checkpoint(name)
    trace, detail = blood(carts[name], challenge(3000), runner=runner)
    record = verify(net, trace)
    assert record["mismatches"] == detail["wram_traps"] == 0
    assert record["wraps"] > 0 and record["releases"] > 0
    assert {4, 20} <= set(trace.physical)
    assert all(0 < a < b for a, b in zip(trace.active, trace.full, strict=True))


@pytest.mark.parametrize("op", [b"\xfa\x40\xc0", b"\xea\x40\xe0"])
def test_negative_control_read_and_echo_write_both_trap(carts, runner, tmp_path, op):
    image = bytearray(carts["transfer"].build.rom)
    pc = 0x41 * hw.BANK + 0x100
    image[pc : pc + len(op)] = op
    path = tmp_path / "bad.gb"
    path.write_bytes(image)
    masks = tmp_path / "pad"
    masks.write_bytes(bytes(500))
    result = subprocess.run([runner, path, masks], capture_output=True)
    assert result.returncode == 1 and b"CPU trap at 16643" in result.stderr


def test_uint8_bounds_and_checkpoint_contract(tmp_path):
    net = checkpoint()
    path = tmp_path / "net.npz"
    net.save(path)
    same = Net.load(path)
    assert net.top == same.top == 2 and net.slots == same.slots == 32
    for name in ("columns", "weight", "keys", "values", "residual", "router", "expert"):
        np.testing.assert_array_equal(getattr(net, name), getattr(same, name))
    for bad in (
        replace(net, columns=np.full_like(net.columns, 138)),
        replace(net, weight=np.full_like(net.weight, 2)),
        replace(net, keys=np.zeros_like(net.keys)),
        replace(net, residual=np.full_like(net.residual, 16)),
        replace(net, top=3),
    ):
        with pytest.raises(ValueError):
            bad.validate()
    with pytest.raises(ValueError, match="138"):
        step(net, bytes(139), Memory.cold(net))


def test_exact_ties_signed_mixture_and_popcount():
    h = np.ones((1, 128), np.int8)
    v = np.array([[-3], [2]], np.int8)
    for gap, want in [(0, -1), (1, -2), (2, -2), (3, -3), (128, -3)]:
        keys = np.repeat(h, 2, axis=0)
        keys[1, :gap] = -1
        dist = (
            np.unpackbits((pack(keys) ^ pack(h)).astype(np.uint8), axis=-1)
            .sum(1)
            .astype(int)
        )
        np.testing.assert_array_equal(128 - 2 * dist, keys.astype(np.int16) @ h[0])
        for top in (1, 2):
            idx, r = attend(h, keys, v, top)
            assert idx[0] == 0 and r[0, 0] == (-3 if top == 1 else want)


def test_100001_holds_and_sm83_update():
    gates = np.zeros((100003, 32), np.int8)
    gates[0, ::2] = 1
    gates[-1, ::2] = -1
    y = replay(gates)
    assert (y[1:-1] == y[0]).all() and (y[-1] == -1).all()
    assert pack(y[0]).tobytes() == b"\x55" * 4
    pulse = np.column_stack((np.vstack((-np.ones(32), y[:-1])), gates))
    result = execute(update(32, None), pulse, y)
    assert result["n"] == len(y) and not result["mismatches"]
    rates = np.repeat([240, 224, 192, 128], 8)
    q = mt4(gates[:256], rates)
    assert q[-1, ::8].tolist() == [8, 4, 2, 1]
    execute(
        update(32, rates),
        np.column_stack((np.vstack((np.zeros(32), q[:-1])), gates[:256])),
        q,
    )


@pytest.mark.parametrize("name", ["small", "large"])
def test_online_ring_ties_no_write_invalid_slots_and_wrap(name):
    net = checkpoint(name)
    rng = np.random.default_rng(498)
    h = rng.choice([-1, 1], (256, net.bits)).astype(np.int8)
    write = rng.random(len(h)) < 0.7
    write[:4] = False
    write[4:7] = True
    h[6] = h[4]
    d = distances(h, write, net.slots)
    assert (d[:5] == net.bits + 1).all()
    assert d[6, 0] == d[6, 2] == 0 and d[6, 1] > 0
    memory = Memory.cold(net)
    memory.ring[:] = 1  # dirty battery bytes must be ignored
    for query, want, put in zip(h, d, write, strict=True):
        np.testing.assert_array_equal(memory.episode(query, put), want)
    assert memory.count == net.slots and memory.cursor == write.sum() % net.slots
    assert (distances(h, ~np.ones(len(h), bool), net.slots) == net.bits + 1).all()


def test_fit_finds_a_moved_coordinate():
    rng = np.random.default_rng(725)
    x = rng.integers(0, 2, (512, 138), dtype=np.uint8)
    for i in (7, 121):
        labels = x[:, i] > 0
        for row in (fit_row(x, labels, np.arange(138)), milestone(x, labels, 1)):
            np.testing.assert_array_equal(responses(x, row) >= row[2], labels)


@pytest.mark.parametrize("name", ["lean", "transfer"])
def test_taught_pp_readout_and_tens_counterfactual(name):
    net = checkpoint(name)
    with np.load(HERE.parent / "haunted_wave2/traces/observations.npz") as f:
        x = f["pp"].copy()
    for tens in [127, 247, 248, 249]:
        x[:, 94] = tens
        _, gates, _ = net.split(net.project(x))
        assert ((gates[:, 1] > 0) == (tens == 127)).all()
        if tens == 127 or name == "lean":
            target = 5 if tens == 127 else 1
            assert all(
                step(net, row.tobytes(), Memory.cold(net)).action == target for row in x
            )


def test_attractor_energy_does_not_increase():
    rng = np.random.default_rng(160)
    h = rng.choice([-1, 1], (128, 32)).astype(np.int8)
    w = hebb(h[:8])
    assert not w.diagonal().any() and np.array_equal(w, w.T)
    result = relax(h, w)
    assert (((result @ w) * result).sum(1) >= ((h @ w) * h).sum(1)).all()
    execute(attractor(w), h, result)


def test_ledger_coverage():
    rows = [
        json.loads(line)
        for line in (HERE / "experiments.jsonl").read_text().splitlines()
    ]
    native = [r for r in rows if r["kind"] == "native"]
    models = {p.stem for p in (HERE / "checkpoints").glob("*.npz")}
    assert len(native) == len(models) * 4
    assert {(r["model"], r["start"], r["backend"]) for r in native} == {
        (name, start, backend)
        for name in models
        for start in ("poweron_ff", "lab")
        for backend in ("pyboy", "blood")
    }
    for record in native:
        assert record["select"] and record["select_right"] and record["wraps"]
        assert record["mismatches"] == record.get("wram_traps", 0) == 0
    costs = [r for r in rows if r["kind"] == "cost"]
    assert len(costs) == 64
    assert len(
        {(r["bits"], r["support"], r["top"], r["k"], r["backend"]) for r in costs}
    ) == len(costs)
    assert {r["k"] for r in costs} == {64, 256, 512, 1024}
    assert all(r["mismatches"] == 0 and r["commits"] > 0 for r in costs)
    baseline = next(
        r
        for r in rows
        if r["kind"] == "aliases" and r["area"] == "all" and r["model"] == "none"
    )
    assert (baseline["n"], baseline["screen_errors"]) == (91232, 7240)
