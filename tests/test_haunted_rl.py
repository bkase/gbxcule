"""Standalone CPU contracts and GB10 parity tests for C.1 PPO and DAgger."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import torch

from gbxcule.rl.blood_cuda import LIBRARY
from gbxcule.rl.blood_haunted_env import GpuLease, HauntedEnv, Injector, Noise, observe
from gbxcule.rl.haunted_model import (
    UNIT,
    IntegerPolicy,
    Student,
    Teacher,
    act_fake_quant,
    gelu_approx,
    integer_sample,
    q8_8_ste,
    rms_norm_clip,
    ternarize_ste,
)
from gbxcule.rl.haunted_spec import (
    GELU_LUT,
    HauntedConfig,
    dummy_checkpoint,
    extract_obs,
    forward,
    gumbel_table,
    load_checkpoint,
    sample_action,
    save_checkpoint,
)
from gbxcule.rl.haunted_training import advance, fit_memory, schedule


@pytest.fixture(scope="module")
def lease():
    if not LIBRARY.exists():
        pytest.skip("build blood/build_rl.sh first")
    if not any(
        file.resolve() == Path("/tmp/t3-gb10-gpu.lock")
        for file in Path("/proc/self/fd").iterdir()
    ):
        pytest.skip("run CUDA tests under flock --no-fork /tmp/t3-gb10-gpu.lock")
    if not torch.cuda.is_available():
        pytest.skip("CUDA required")
    return GpuLease()


def test_scalar_math_and_qat_schedule():
    x = torch.tensor([-9.0, -8.0, 0.0, 1.0, 8.0, 9.0], requires_grad=True)
    y = act_fake_quant(x)
    torch.testing.assert_close(y, torch.tensor([-8.0, -8.0, 0.0, 16 * UNIT, 8.0, 8.0]))
    y.sum().backward()
    assert x.grad is not None and x.grad.tolist() == [0, 1, 1, 1, 1, 0]
    w = torch.tensor([-0.6, -0.5, 0.0, 0.5, 0.6], requires_grad=True)
    tern = ternarize_ste(w, torch.tensor(0.5))
    assert tern.tolist() == [-1, 0, 0, 0, 1]
    tern.sum().backward()
    assert w.grad is not None and w.grad.tolist() == [1] * 5
    assert q8_8_ste(torch.tensor([-1.0, 0.5 / 256, 1.5 / 256, 500.0])).tolist() == [
        0.0,
        0.0,
        2 / 256,
        65535 / 256,
    ]
    raw = torch.arange(-127, 128)
    assert np.array_equal(
        (gelu_approx(raw * UNIT) / UNIT).round().numpy(), GELU_LUT[raw.numpy()]
    )
    assert not rms_norm_clip(torch.zeros(64)).any()
    assert [schedule(i, 10, 0.002)[0] for i in range(10)] == [False] * 4 + [True] * 6
    assert schedule(4, 10, 0.002)[1:] == (0.002, 0.5)
    assert schedule(10, 10, 0.002)[1:] == (0.0002, 0.65)
    with pytest.raises(ValueError):
        Noise(sticky=1.2)
    with pytest.raises(ValueError):
        Noise(length=(0, 4))


def test_reference_window_oam_and_hud():
    ram = bytearray(16896)
    io = memoryview(ram)[16640:]
    io[64], io[66], io[67], io[74], io[75] = 0x68, 248, 248, 16, 23
    ram[0x1C00 + 31] = 19
    ram[0x1C00 + 32] = 20
    ram[16384:16396] = bytes([7, 8, 1, 0, 8, 8, 2, 0, 151, 167, 3, 0])
    obs = extract_obs(ram[:8192], ram[16384:16544], bytes(io), 6, 1)
    assert obs[0] == 19 and obs[11] == 20
    assert np.array_equal(obs[90:110], obs[60:80])
    assert obs[110:134].tolist() == [1, 1, 2, 18, 20, 3] + [0] * 18
    assert obs[134:].tolist() == [6, 1, 13, 3]


def test_qat_portable_hardening(tmp_path):
    torch.manual_seed(789)
    net = Student()
    with pytest.raises(ValueError):
        net.export(tmp_path)
    net.calibrate()
    net.export(tmp_path)
    cfg, weights = load_checkpoint(tmp_path)
    h = torch.randint(-127, 128, (9, 64), dtype=torch.int8)
    obs = torch.randint(256, (9, 138), dtype=torch.uint8)
    logits, new, routes, aux = net(obs, h.float() * UNIT)
    for i in range(len(h)):
        a, experts, state = forward(cfg, weights, obs[i], h[i])
        assert int(logits[i].argmax()) == a
        assert tuple(routes[i].tolist()) == experts
        assert np.array_equal((new[i].detach() / UNIT).round().numpy(), state)
    (logits.square().mean() + aux).backward()
    assert net.enc.weight.grad is not None and net.enc.weight.grad.isfinite().all()
    assert net.router.weight.grad is not None
    (tmp_path / "head.bin").write_bytes(bytes(512))
    with pytest.raises(ValueError, match="SHA-256"):
        load_checkpoint(tmp_path)


def test_memory_distillation_needs_only_mentor_activations():
    model = Student()
    x = torch.zeros((20, 138), dtype=torch.uint8)
    x[:10, 15:20] = 22
    fit_memory(model, x, torch.arange(10, -10, -1))
    model.calibrate()
    with torch.no_grad():
        _, delta = model.encode(x)
        assert (delta[:10, -1] > 0).all() and (delta[10:, -1] == 0).all()
        h = model.initial(1)
        for _ in range(12):
            h = model.recurrent(h, delta[:1])
        for _ in range(300):
            h = model.recurrent(h, delta[-1:])
        assert round(float(h[0, -1]) / UNIT) == 8


def test_cuda_obs_bit_exact_and_wram_invariant(lease):
    rng = np.random.default_rng(1401)
    n = 257
    data = rng.integers(0, 256, (n, 16896), dtype=np.uint8)
    data[:40, 16384:16544] = 0
    data[1, 16384 + 39 * 4 : 16384 + 39 * 4 + 3] = (151, 167, 239)
    data[:, 16640 + 75] = np.arange(n, dtype=np.uint8)
    data[:256, 16640 + 64] = np.arange(256, dtype=np.uint8)
    prev = torch.arange(n).remainder(8).byte().cuda()
    release = torch.arange(n).remainder(2).byte().cuda()
    ram = torch.from_numpy(data).cuda()
    expected = np.stack(
        [
            extract_obs(x[:8192], x[16384:16544], x[16640:], i % 8, i % 2)
            for i, x in enumerate(data)
        ]
    )
    obs = observe(ram, prev, release)
    assert np.array_equal(obs.cpu().numpy(), expected)
    ram[:, 8192:16384].bitwise_not_()
    assert torch.equal(obs, observe(ram, prev, release))
    lease.tick()


def test_cuda_injector_release_and_sticky(lease):
    n = 1024
    injector = Injector(n, Noise(0.15, (2, 2), (3, 3)), 811)
    cmd = torch.full((n,), 4, dtype=torch.uint8, device="cuda")
    reset = torch.ones(n, dtype=torch.bool, device="cuda")
    first = injector.apply(cmd, reset).clone()
    assert 0.10 < (first == 0).float().mean() < 0.20
    reset.zero_()
    last = injector.apply(cmd, reset).clone()
    for i in range(3):
        out = injector.apply(cmd, reset)
        assert injector.human.all() and (out >= 1).all() and (out <= 7).all()
        assert torch.equal(injector.prev, last)
        assert (injector.released == int(i == 2)).all()
    after = injector.apply(cmd, reset)
    assert not injector.human.any() and not injector.released.any()
    assert torch.equal(injector.prev, after)
    injector.cohorts([Noise(1.0, (0, 0)), Noise(0.0, (0, 0))], 11)
    out = injector.apply(cmd, reset.fill_(True))
    assert (out[:512] == 0).all() and (out[512:] == 4).all()
    lease.tick()


def test_cuda_live_ghost_clock_and_reset(lease):
    if not Path("red.gb").exists():
        pytest.skip("local ROM required")
    env = HauntedEnv(17, seed=505, noise=Noise(0.0, (1, 1), (2, 2)), limit=5)
    teacher = Teacher().cuda()
    initial = env.obs.clone()
    h = teacher.initial(env.n)
    for i in range(5):
        before = h.clone()
        assert (env.obs[:, 135] == int(i == 3)).all()
        with torch.no_grad():
            logits, hn, _, _ = teacher(env.obs, h)
            env.step(logits.argmax(1).byte())
            h = advance(h, hn, env)
        if i in (1, 2):
            assert torch.equal(h, before)
        if i < 4:
            assert not env.done.any()
        lease.tick()
    assert env.done.all() and not h.any()
    assert torch.equal(env.obs, initial)
    assert not env.machine.live.trapped.item()


@pytest.mark.parametrize("cfg", [HauntedConfig(), HauntedConfig(96, 192, 8, 2)])
def test_cuda_integer_abi(lease, tmp_path, cfg):
    rng = np.random.default_rng(792)
    w = dummy_checkpoint(cfg)
    w["up_scale"].reshape(-1)[::2] = 65535
    save_checkpoint(tmp_path, cfg, w)
    policy = IntegerPolicy.load(tmp_path)
    obs = rng.integers(0, 256, (33, 138), dtype=np.uint8)
    state = rng.integers(-127, 128, (33, cfg.d_model), dtype=np.int8)
    for _ in range(4):
        logits, new, experts = policy(
            torch.from_numpy(obs).cuda(), torch.from_numpy(state).cuda()
        )
        expected = [forward(cfg, w, x, h) for x, h in zip(obs, state, strict=True)]
        act, route, next_state = zip(*expected, strict=True)
        assert np.array_equal(logits.argmax(1).cpu().numpy(), act)
        assert np.array_equal(experts.cpu().numpy(), route)
        assert np.array_equal(new.cpu().numpy(), next_state)
        state = new.cpu().numpy()
        lease.tick()


def test_cartridge_sparsity_budget():
    net = Student()
    net.density = 0.30
    net.calibrate()
    for projection in net.projections().values():
        n = projection.weight.shape[-1]
        assert (projection.matrix(True).count_nonzero(-1) <= int(0.3 * n)).all()


def test_seeded_cartridge_sampling():
    torch.manual_seed(124)
    raw = torch.randint(-600, 600, (128, 8), dtype=torch.int32)
    table = torch.tensor(gumbel_table(0.02), dtype=torch.int32).expand(128, -1)
    rng = torch.arange(1, 129, dtype=torch.int32)
    for _ in range(8):
        expected = [
            sample_action(r, int(seed), 0.02) for r, seed in zip(raw, rng, strict=True)
        ]
        labels, rng = integer_sample(raw, rng, table)
        assert list(zip(labels.tolist(), rng.tolist(), strict=True)) == expected
