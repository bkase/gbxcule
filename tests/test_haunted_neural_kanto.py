"""Conformance tests for the compact neural cartridges. CPU only."""

import hashlib
import json
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pytest
import torch

from gbxcule.rl import haunted_sm83 as hw
from gbxcule.rl.haunted_verify import apply_bps, apply_ips, boot, word
from tools.haunted_arch.bench import challenge
from tools.haunted_neural_kanto import guard, link, repack, scale, verify
from tools.haunted_neural_kanto.model import (
    COUNT,
    CURSOR,
    DIST,
    LATCH,
    RECENT,
    ROW,
    Net,
    benchmark,
    hybrid_step,
    packed,
    step,
)
from tools.haunted_neural_kanto.torch_model import (
    BadgePolicy,
    CompactPolicy,
    HybridPolicy,
)
from tools.haunted_neural_rl import ablate
from tools.haunted_neural_rl.link import compile_cart as unrolled
from tools.haunted_neural_rl.model import BASE, forward


@pytest.fixture(scope="module")
def images(tmp_path_factory):
    if not Path("red.gb").exists():
        pytest.skip("Local US Red required")
    root = tmp_path_factory.mktemp("kanto")
    net = benchmark()
    return (
        root,
        net,
        link.compile_cart(net, root / "scale.gb"),
        repack.compile_cart(root / "badge.gb"),
    )


@pytest.fixture(scope="module")
def runner(images):
    if not shutil.which("blood"):
        pytest.skip("Install the Blood CLI to run the instrumented C.1 verifier")
    root, _, cart, _ = images
    path = root / "guard"
    guard.instrument(cart.build.symbols, path)
    return path


def check_tensor(model, arrays, expected):
    with torch.inference_mode():
        out = model(*(torch.from_numpy(v) for v in arrays))
    for x, y in zip(out, zip(*expected, strict=True), strict=True):
        np.testing.assert_array_equal(x.numpy(), np.stack(y))


def test_qat_and_integer_boundaries(tmp_path):
    for enable in (False, True):
        net = benchmark(recency=enable)
        model = CompactPolicy(net)
        rng = np.random.default_rng(7)
        obs = rng.integers(256, size=(96, 138), dtype="u1")
        state = rng.integers(-127, 128, (96, 128), dtype="i1")
        state[:, COUNT] = 32
        state[:, CURSOR] &= 31
        ring = rng.integers(256, size=(96, 32, 8), dtype="u1")
        arrays = (obs, state, ring)
        expected = [step(net, *args) for args in zip(*arrays, strict=True)]
        check_tensor(model, arrays, expected)
        y, h, r = model.transition(*(torch.tensor(v) for v in arrays))
        for x, ref in zip(
            (y.logits, y.expert, h, r), zip(*expected, strict=True), strict=True
        ):
            np.testing.assert_array_equal(x.detach().numpy(), np.stack(ref))
        (y.logits.sum() + y.bits.sum() + y.write.sum()).backward()
        for name, p in model.named_parameters():
            assert p.grad is not None and p.grad.abs().sum() > 0, name
        path = tmp_path / "weights.npz"
        model.export().save(path)
        Net.load(path).protect(net)


def test_bad_keys_and_illegal_writes():
    net = benchmark(16)
    net.gate[0, 0, 0] = 1
    with pytest.raises(ValueError, match="absent"):
        net.validate()
    net.gate[0, 0, 0] = 0
    net.cols[0, 0] = 171
    with pytest.raises(ValueError, match="cols"):
        net.validate()
    net.cols[0, 0] = 0
    net.ring_cols[0] = 138
    with pytest.raises(ValueError, match="ring_cols"):
        net.validate()


def test_ring_recency_ties_and_persistence():
    net = benchmark(16)
    net.context.fill(0)
    net.coarse.fill(0)
    net.keys.fill(0)
    net.gate.fill(0)
    net.write.fill(1)
    x = np.zeros(138, "u1")
    h = np.zeros(128, "i1")
    r = np.full((32, 8), 255, "u1")
    # Zero ties choose the first physical row. A valid all-zero slot
    # changes the vote on exactly the next read, before the next write.
    net.coarse_cols[-1] = 170
    net.coarse[0, -1] = 9
    net.coarse[1, -1] = 0
    net.coarse[2:, -1] = 255
    _, e, h, r = step(net, x, h, r)
    assert e == 0 and h[ROW] == 0 and h[DIST] == 9 and h[COUNT] == 1
    net.gate[1, 0, 7::8] = 1
    _, e, h, r = step(net, x, h, r)
    assert e == 1 and h[DIST] == 0 and h[LATCH:RECENT].tolist() == [-128] * 4
    assert h[RECENT + 7 : DIST : 8].tolist() == [127] * 4
    net.gate.fill(0)
    _, _, h, r = step(net, x, h, r)
    assert h[RECENT + 7 : DIST : 8].tolist() == [64, 111, 123, 126]
    for _ in range(1000):
        _, _, h, r = step(net, x, h, r)
    assert h[LATCH:RECENT].tolist() == [-128] * 4 and h[COUNT] == 32
    assert h[CURSOR] == 1003 % 32
    net.gate[1, 0, 7::8] = -1
    _, _, h, _ = step(net, x, h, r)
    assert not h[LATCH:RECENT].any()


def test_recorded_release_digests(images):
    root, net, scale_cart, release = images
    records = json.loads(
        Path(verify.__file__).with_name("measurements.json").read_text()
    )
    hybrid = repack.compile_cart(root / "frozen.gb", extension=net)
    for backend in ("pyboy", "blood"):
        for name, cart in (
            ("compact", release),
            ("extended", hybrid),
            ("scale", scale_cart),
        ):
            row = records[name][backend]
            assert row["rom"] == hashlib.sha256(cart.build.rom).hexdigest()
            assert row["banks"] == cart.build.banks_used
            if name != "scale":
                for key in (
                    "digest",
                    "commits",
                    "marks",
                    "active",
                    "full",
                    "select",
                    "chord",
                ):
                    assert row[key] == records["original"][backend][key]


def test_both_patch_formats_and_mbc5(images):
    _, _, scale_cart, release = images
    red = Path("red.gb").read_bytes()
    for cart, cap in ((scale_cart, 44), (release, 111)):
        build = cart.build
        assert len(build.rom) == 8 * 1024 * 1024 and build.banks_used == cap
        assert build.rom[0x147:0x14A] == bytes((0x1B, 8, 4))
        assert hw.SRAM_BANK == 4 and hw.SRAM_SIZE == 128 * 1024
        assert apply_ips(red, hw.ips_patch(red, build)) == build.rom
        assert apply_bps(red, hw.bps_patch(red, build)) == build.rom


def test_badge3_repack(images):
    root, _, _, cart = images
    old = unrolled(root / "old.gb")
    assert old.build.banks_used == 351
    assert hashlib.sha256(old.build.rom).hexdigest() == (
        "b2e0c286f2ff2733f34992aa95b39a7bf9a3fa0e573dd62e7875b0858227ceb6"
    )
    x, h = ablate.fixtures(old)
    expected = ablate.reference(old, x, h)
    for image in (cart, old):
        ablate.compare(expected, ablate.native(image, x, h))
    ablate.compare(
        expected, ablate.tensor(BadgePolicy(cart.tensors, cart.memory), x, h, "cpu")
    )
    # Arbitrary previous MT4 signs exercise cancellation before saturation.
    rng = np.random.default_rng(113)
    x = rng.integers(256, size=(512, 138), dtype="u1")
    h = rng.integers(-127, 128, (512, 128), dtype="i1")
    h[:, :2] = 0
    check_tensor(
        BadgePolicy(cart.tensors, cart.memory),
        (x, h),
        [forward(cart.tensors, cart.memory, v, s) for v, s in zip(x, h, strict=True)],
    )


def test_repack_cold_boot_and_takeover(images):
    cart = images[-1]
    outcomes = []
    for fill in ("00", "ff", "random"):
        check = verify.Check(cart)
        rows = []
        for frame, mask, button, data, _, active, full, _ in verify.pyboy(
            cart, challenge(2400), fill
        ):
            check.event(mask, button, data)
            if not mask:
                rows.append((frame, data[3:14], data[32:178], active, full))
        assert {4, 20} <= set(check.seen) and not check.release
        assert check.count == len(rows) > 50
        outcomes.append(rows)
    assert outcomes[0] == outcomes[1] == outcomes[2]


def test_scale_pyboy_and_blank_sram(images):
    _, net, cart, _ = images
    runs = [
        scale.measure(net, cart, "pyboy", fill=fill) for fill in ("00", "ff", "random")
    ]
    assert len({r["digest"] for r in runs}) == 1
    r = runs[0]
    assert r["commits"] == 171 and r["wraps"] >= 2 and r["routes"] >= 100
    assert r["full"]["max"] < 80000 and r["releases"] == 32
    assert r["chord"] and r["select"]


def test_recency_can_be_disabled(images, runner):
    net = benchmark(32, recency=False)
    cart = link.compile_cart(net, images[0] / "no_mt4.gb")
    for backend in ("pyboy", "blood"):
        metrics = scale.measure(net, cart, backend, frames=1800, runner=runner)
        assert metrics["commits"] > 40


def test_scale_blood_and_bus_controls(images, runner, tmp_path):
    _, net, cart, release = images
    r = scale.measure(net, cart, "blood", runner=runner)
    assert r["commits"] == 172 and r["wraps"] >= 2 and r["routes"] >= 90
    assert r["full"]["max"] < 80000 and r["releases"] == 32
    for image in (cart, release):
        # Always execute the original code first under the same guard.
        assert len(list(verify.blood(image, bytes(500), runner))) > 5
        pos = hw.DRIVER * hw.BANK + 0x2000
        bad = tmp_path / "bad.gb"
        pad = tmp_path / "keys"
        pad.write_bytes(bytes(500))
        for fault in (
            b"\xfa\x00\xc0",
            b"\xea\xff\xdf",
            b"\x21\x22\xe0\x7e",
            b"\x21\x00\xc0\x77",
            b"\x21\xff\xfd\xcb\x46",
            b"\x3e\xc0\xe0\x46",
            b"\x3e\xfd\xe0\x46",
        ):
            rom = bytearray(image.build.rom)
            rom[pos : pos + 5] = fault.ljust(5, b"\0")
            bad.write_bytes(rom)
            result = subprocess.run([runner, bad, pad], capture_output=True)
            assert result.returncode == 1
            assert f"CPU trap at {0x6000 + len(fault)}".encode() in result.stderr


def test_append_keeps_old_experts_and_timing(images):
    root, _, _, _ = images
    small = benchmark(32)
    model = CompactPolicy(benchmark(64))
    # Include decoupled weight decay. A zero gradient alone is insufficient.
    with torch.no_grad():
        model.trainable["head"][:32].zero_()
    with pytest.raises(ValueError, match="Frozen"):
        model.export().protect(small)
    model.restore_prefix(CompactPolicy(small))
    large = model.export()
    large.protect(small)
    a, b = (link.compile_cart(net, root / f"{net.size}.gb") for net in (small, large))
    for i in range(3):
        addr = (a.build.symbols["compact_data"] + i) * hw.BANK
        old = a.build.rom[addr : addr + hw.BANK]
        new = b.build.rom[addr : addr + hw.BANK]
        assert new[: link.DATA - hw.BANK] == old[: link.DATA - hw.BANK]
        if i < 2:
            assert old == new
    p = scale.measure(small, a, "pyboy", frames=1800)
    q = scale.measure(large, b, "pyboy", frames=1800)
    assert (p["digest"], p["active"], p["full"]) == (
        q["digest"],
        q["active"],
        q["full"],
    )


def inject(cart, cases):
    """Microbenchmark only. The gameplay probes never synthesize an input."""
    g = boot(cart.build.rom, "ff")
    m = g.memory
    out = []

    def load(_):
        if len(out) < len(cases):
            x, h, r = cases[len(out)]
            m[4, hw.OBS : hw.OBS + 138] = x.tolist()
            m[4, hw.STATE : hw.STATE + 128] = h.view("u1").tolist()
            m[4, link.RING : link.RING + 256] = r.ravel().tolist()

    try:
        g.hook_register(hw.DRIVER, 0x6000, load, None)
        for _ in range(1500 + 60 * len(cases)):
            g.tick(1, False, False)
            if m[4, hw.MAGIC] != 72:
                continue
            d = bytes(m[4, hw.MAGIC : hw.OBS + 138])
            n = word(d, hw.DECISIONS)
            if n != len(out):
                assert n == len(out) + 1 and d[256:] == cases[len(out)][0].tobytes()
                out.append(
                    (
                        np.frombuffer(d[160:176], "<i2"),
                        word(d, hw.EXPERT),
                        np.frombuffer(d[32:160], "i1"),
                        np.array(m[4, link.RING : link.RING + 256], "u1").reshape(
                            32, 8
                        ),
                    )
                )
                if n == len(cases):
                    return out
        raise AssertionError("missing native commits")
    finally:
        g.stop(save=False)


def test_real_transfer_and_every_expert(images):
    root, net, _, legacy = images
    screens, states = ablate.fixtures(legacy)
    x, h = screens[2], states[2]
    w = legacy.memory
    e = forward(legacy.tensors, w, x, h)[1] - BASE
    j = (x[w["cols"][e]] == w["keys"][e]).sum(1).argmax()
    transfer = np.zeros(w["keys"].shape[:2], bool)
    transfer[e, j] = True
    cart = repack.compile_cart(root / "hybrid.gb", extension=net, transfer=transfer)
    assert cart.build.banks_used == 154
    r = np.full((32, 8), 255, "u1")
    cases = [(x, h, r)]
    nxt = hybrid_step(cart.tensors, cart.memory, net, x, h, r)[2]
    assert nxt[:2].tolist() == [-1, -1]
    cases.append((x, nxt, r))
    rng = np.random.default_rng(22)
    for context in net.context:
        v = rng.integers(256, size=138, dtype="u1")
        s = nxt.copy()
        s[LATCH:RECENT] = packed(context).view("i1")
        cases.append((v, s, r))
    expected = [hybrid_step(cart.tensors, cart.memory, net, *case) for case in cases]
    assert [item[1] for item in expected[2:]] == list(range(85, 597))
    for ref, result in zip(expected, inject(cart, cases), strict=True):
        for a, b in zip(ref, result, strict=True):
            np.testing.assert_array_equal(a, b)
    check_tensor(
        HybridPolicy(cart.tensors, cart.memory, net),
        tuple(np.stack(col) for col in zip(*cases, strict=True)),
        expected,
    )
