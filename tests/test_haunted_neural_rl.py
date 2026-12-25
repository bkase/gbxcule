"""Release tests for the gated C.1 cartridge. The CUDA case takes the GB10 lease."""

import hashlib
import os
import subprocess
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
import torch

from gbxcule.rl import blood_cuda
from gbxcule.rl import haunted_sm83 as hw
from gbxcule.rl.blood_haunted_env import HauntedEnv
from gbxcule.rl.haunted_verify import apply_bps, apply_ips, blank_sram, boot, word
from tools.haunted_neural_rl import CHECKPOINT, HERE
from tools.haunted_neural_rl.ablate import (
    compare,
    fixtures,
    native,
    reference,
    tensor,
    without_pp,
)
from tools.haunted_neural_rl.gpu import experiment
from tools.haunted_neural_rl.link import compile_cart, validate
from tools.haunted_neural_rl.model import BASE, Experts, Policy, update
from tools.haunted_neural_rl.native import Check, blood, pyboy

RELEASE = "b2e0c286f2ff2733f34992aa95b39a7bf9a3fa0e573dd62e7875b0858227ceb6"


@pytest.fixture(scope="module")
def artifact(tmp_path_factory):
    if not Path("red.gb").is_file():
        pytest.skip("Local US Red required")
    return compile_cart(tmp_path_factory.mktemp("neural") / "neural.gb")


def test_gates_have_gradients_and_never_decay():
    torch.default_generator.manual_seed(2026)
    h = torch.arange(16).float() % 2
    for _ in range(1000):
        h = update(h, torch.zeros_like(h))
    assert torch.equal(h, torch.arange(16) % 2)
    assert update(h, torch.ones_like(h)).all()
    assert not update(h, -torch.ones_like(h)).any()
    model = Experts(3, 4)
    y, z = model(h)
    (y.sum() + ((z - (1 - h)) ** 2).sum()).backward()
    for parameter in model.parameters():
        assert parameter.grad is not None and parameter.grad.abs().sum() > 0


def test_bank_isolation():
    with np.load(CHECKPOINT / "memory.npz") as w:
        for name in ("up", "head", "value", "gate"):
            assert np.isin(w[name], [-1, 0, 1]).all()
        codes = np.unique(w["context"], axis=0)
        assert len(codes) == 8 and w["gate"].shape[-1] == 16
        for code in codes:
            competitors = codes[codes[:, 0] == code[0]]
            distance = (competitors != code).sum(1)
            assert np.all(distance[distance > 0] == 8)
        # No mutation of a learned command can be hidden by the decoder.
        commands = w["gate"]
        h = np.where(commands == 0, w["context"][:, None, :], commands > 0)
        assert (h[:, :, None, :] == codes).all(-1).any(-1).all()
        assert BASE + len(commands) == 85


def test_image_and_patch_roundtrips(artifact):
    rom = artifact.build.rom
    assert hashlib.sha256(rom).hexdigest() == RELEASE
    assert len(rom) == 8 * 1024 * 1024
    assert rom[0x147:0x14A] == bytes([0x1B, 8, 4])
    assert hw.SRAM_BANK == 4 and hw.SRAM_SIZE == 128 * 1024
    assert artifact.build.banks_used <= 448
    red = Path("red.gb").read_bytes()
    assert apply_bps(red, hw.bps_patch(red, artifact.build)) == rom
    assert apply_ips(red, hw.ips_patch(red, artifact.build)) == rom


def test_unsafe_key_is_rejected(artifact):
    invalid = {k: v.copy() for k, v in artifact.memory.items()}
    invalid["cols"][0, 0] = 138
    with pytest.raises(ValueError, match="outside"):
        validate(invalid)


@pytest.mark.parametrize("name", ["confirmB_hold18", "confirmP_hold22"])
def test_release_traces(name):
    with np.load(HERE / "traces" / f"{name}.npz") as trace:
        assert str(trace["rom"]) == RELEASE
        assert hashlib.sha256(trace["inputs"].tobytes()).hexdigest() == str(
            trace["input_digest"]
        )
        assert trace["release"].sum() >= 150
        assert np.all(np.diff(trace["frame"]) > 0)
        assert trace["badges"][-1] == 7
        m = trace["area"]
        # A move slot and an actual crossing separate teaching and using Cut.
        cut = np.where((trace["moves"] == 15).any(1))[0][0]
        index = cut
        for area in (96, 95, 94, 5, 89):
            index += np.where(m[index:] == area)[0][0]
        tree = (m == 5) & (trace["x"] == 15) & (trace["y"] == 18)
        index += np.where(tree[index:])[0][0]
        index += np.where(
            (m[index:] == 92)
            & (trace["battle"][index:] == 2)
            & (trace["y"][index:] <= 3)
        )[0][0]
        surge = np.where(trace["badges"] & 4)[0][0]
        assert index < surge and 20 in m[surge:]
        if name == "confirmP_hold22":
            i = np.where(
                (m == 82)
                & (trace["expert"] == 84)
                & (trace["action"] == 5)
                & (trace["pp"][:, 0] == 0)
            )[0][0]
            assert trace["pp"][i, 1] == 10 and trace["pp"][-1, 1] < 10


def controls():
    keys = bytearray(3800)
    keys[1400:1520] = bytes([8]) * 120
    keys[1520:1640] = bytes([9]) * 120
    return bytes(keys)


def test_blank_power_on_private_initialization(artifact):
    starts = []
    for fill in ("ff", "00", "random"):
        game = boot(artifact.build.rom, fill)
        try:
            game.tick(1600, False, False)
            d = bytes(game.memory[4, hw.MAGIC : hw.OBS])
            assert d[:2] == b"H1" and word(d, hw.DECISIONS) > 10
            assert d[32:34] == bytes(2)
            starts.append((word(d, hw.DECISIONS), word(d, hw.RNG), d[32:160]))
            expected = blank_sram(fill)
            assert (
                bytes(game.memory[5, 0xA000:0xBFFF])
                == expected[5 * 8192 : 6 * 8192 - 1]
            )
        finally:
            game.stop(save=False)
    assert starts[0] == starts[1] == starts[2]


def test_select_interrupt_and_release(artifact):
    check = Check(artifact)
    stats = {}
    for _, key, button, data, _ in pyboy(artifact, controls(), stats, True):
        check.event(key, button, data)
    assert {4, 20} <= set(check.seen)
    assert not check.release and check.count > 40
    assert stats["full_max"] < 110000


def test_guard_detects_direct_and_indirect_access(artifact, tmp_path):
    if not Path("target/neural_cpu").is_file():
        pytest.skip("Build the instrumented Blood verifier with build.sh")
    check = Check(artifact)
    for _, key, button, data, _ in blood(artifact, controls(), tmp_path / "keys"):
        check.event(key, button, data)
    assert check.count > 40 and {4, 20} <= set(check.seen)
    # Replace a five-byte deadline check. The rest of the ROM is valid,
    # so a guard that accidentally skips the fast path will fail this test.
    origin = hw.DRIVER * hw.BANK + 0x2000
    bad = replace(artifact, path=tmp_path / "fault.gb")
    for probe in (
        b"\xfa\x00\xc0",
        b"\xea\xff\xdf",
        b"\x21\x22\xe0\x7e",
        b"\x21\x00\xc0\x77",
    ):
        image = bytearray(artifact.build.rom)
        image[origin : origin + 5] = probe.ljust(5, b"\0")
        bad.path.write_bytes(image)
        with pytest.raises(subprocess.CalledProcessError):
            list(blood(bad, controls(), tmp_path / "fault.keys"))


def check_ablations(actual, removed):
    y, e, h = actual
    assert y.argmax(1)[:8].tolist() == [2, 4, 5, 1, 1, 5, 4, 5]
    assert e[1] == 11 and e[2] >= BASE
    assert np.any(h[3, :2] != h[4, :2])
    assert y.argmax(1)[8:24].tolist() == [5, 1, 1, 1] * 4
    assert e[43:].tolist() == [47] * 4
    assert h[43:, :2].view("u1").tolist() == [[122, 7], [139, 247]] * 2
    assert e[40:43].tolist() == [8, 8, 0] and h[40, 96] == 0
    assert y.argmax(1)[24:40].tolist() == ([1] * 16 if removed else [5, 1, 1, 1] * 4)


def test_native_counterfactuals(artifact, tmp_path):
    for removed, cart in enumerate((artifact, without_pp(tmp_path))):
        x, h = fixtures(cart)
        expected = reference(cart, x, h)
        compare(expected, tensor(Policy(cart.tensors, cart.memory), x, h, "cpu"))
        actual = native(cart, x, h)
        compare(expected, actual)
        check_ablations(actual, removed)


@pytest.mark.skipif(
    os.environ.get("CUDA_VISIBLE_DEVICES") == "" or not torch.version.cuda,
    reason="Explicit GPU run only",
)
def test_locked_cuda(artifact, tmp_path):
    library = Path("target/haunted_wave2_rl.so")
    if not library.is_file():
        pytest.skip("Build the local C.1 shared library first")
    # Link, prepare probes, and evaluate CPU references before taking a lease.
    cases = []
    for cart in (artifact, without_pp(tmp_path)):
        x, h = fixtures(cart)
        cases.append((Policy(cart.tensors, cart.memory), x, h, reference(cart, x, h)))
    blood_cuda.LIBRARY = library.resolve()
    with experiment(
        "cuda_test", "CUDA/SM83 counterfactual parity and live C.1 smoke"
    ) as (lease, result):
        with lease.slice():
            env = HauntedEnv(
                16,
                seed=531,
                goal="kanto",
                compact=True,
                auto_reset=False,
                limit=100,
                capture=20,
            )
        for removed, (model, x, h, expected) in enumerate(cases):
            with lease.slice(), torch.no_grad():
                actual = tensor(model, x, h, "cuda")
            result["ablated" if removed else "full"] = compare(expected, actual)
            check_ablations(actual, removed)
        actor = cases[0][0]
        start = lease.total
        with lease.slice(), torch.no_grad():
            state = torch.zeros((16, 128), device="cuda", dtype=torch.int8)
            for _ in range(4):
                y, _, state = actor(env.obs, state)
                env.step(y.argmax(-1).byte())
            assert not env.machine.live.trapped.item()
        result.update(steps=64, sps=64 / (lease.total - start))
    assert 0 < lease.peak <= 3
