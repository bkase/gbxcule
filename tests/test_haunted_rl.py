"""Standalone CPU contracts and GB10 parity tests for C.1 PPO and DAgger."""

from __future__ import annotations

import hashlib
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
    forward_logits,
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
        raw, experts, state = forward_logits(cfg, weights, obs[i], h[i])
        assert np.array_equal(
            (logits[i].detach() / (UNIT * 2.5 / 8)).round().numpy(), raw
        )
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


@pytest.mark.parametrize("compact", [False, True])
def test_cuda_obs_bit_exact_and_wram_invariant(lease, compact):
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
            extract_obs(
                x[:8192], x[16384:16544], x[16640:], i % 8, i % 2, compact=compact
            )
            for i, x in enumerate(data)
        ]
    )
    obs = observe(ram, prev, release, compact=compact)
    assert np.array_equal(obs.cpu().numpy(), expected)
    ram[:, 8192:16384].bitwise_not_()
    ram[:, :0x1800].bitwise_not_()
    ram[:, 16387:16544:4].bitwise_not_()
    ram[:, 16544:16640].bitwise_not_()
    other = [16640 + i for i in range(256) if i not in (64, 66, 67, 74, 75)]
    ram[:, other] = ~ram[:, other]
    assert torch.equal(obs, observe(ram, prev, release, compact=compact))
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
        expected = [
            forward_logits(cfg, w, x, h) for x, h in zip(obs, state, strict=True)
        ]
        raw, route, next_state = zip(*expected, strict=True)
        assert np.array_equal(logits.cpu().numpy(), raw)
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


def test_native_override_cadence():
    from itertools import groupby

    from tools.eval_haunted_rom import overrides

    inputs = overrides(7001, 27013)
    assert len(inputs) == 27013 and inputs == overrides(7001, 27013)
    assert inputs != overrides(7002, 27013) and max(inputs) <= 7
    runs = [(human, len(list(ticks))) for human, ticks in groupby(inputs, key=bool)]
    assert len(runs) > 4 and not runs[0][0]
    for human, n in runs[:-1]:
        lo, hi = (10, 40) if human else (100, 300)
        assert n % 24 == 0 and 24 * lo <= n <= 24 * hi


def test_eval_requires_sequential_pickup_delivery_and_first_badge():
    from tools.eval_haunted_cart import MILESTONES, milestone_hits

    at = torch.zeros(4, len(MILESTONES), dtype=torch.int32)
    telemetry = torch.zeros(4, 160)
    maps = torch.tensor([13, 51, 2, 2])
    telemetry[:, 49] = torch.tensor([0, 2, 1, 1])
    telemetry[:, 9:11] = 1
    # Completed flags or a free-floating badge alone cannot pass the trial.
    assert not milestone_hits(at, telemetry, maps).any()
    telemetry[:, 8] = 1
    telemetry[3, 10] = 0
    at[milestone_hits(at, telemetry, maps)] = 1
    assert at[:, 0].tolist() == [1, 1, 1, 0]
    assert not milestone_hits(at, telemetry, maps)[:, 1:].any()
    telemetry[:, 8] = 0
    telemetry[3, 10] = 1
    at[milestone_hits(at, telemetry, maps)] = 2
    assert at[:, 1].tolist() == [2, 2, 2, 0]
    assert milestone_hits(at, telemetry, maps)[:, 2:].int().tolist() == [
        [1, 0, 0, 0],
        [0, 1, 0, 0],
        [0, 0, 1, 1],
        [0, 0, 0, 0],
    ]


def test_two_milestone_teacher_and_slow_bands():
    from gbxcule.rl.haunted_model import BadgeTeacher

    actor = BadgeTeacher()
    x = torch.zeros((30, 138), dtype=torch.uint8)
    x[:10, 15:20] = 22
    x[10:20, 45:50] = 27
    logits, memory, heads, signals = actor(x, actor.initial(30))
    assert logits.shape == (30, 8) and memory.shape == (30, 130)
    assert heads.shape == (30, 1, 8) and signals.shape == (30, 2)
    assert all(not p.requires_grad for p in actor.parcel.parameters())
    active = torch.full((30, 2), -4.0)
    active[:10, 0] = 1
    active[10:20, 1] = 1
    net = Student()
    assert fit_memory(net, x, active, memory.detach()[:, ::65]) == [0, 1]
    net.calibrate()
    _, delta = net.encode(x)
    assert (delta[:10, -16:-8] > 0).all() and not delta[:10, -8:].any()
    assert not delta[10:20, -16:-8].any() and (delta[10:20, -8:] > 0).all()
    assert not delta[20:, -16:].any()
    active[:, 0] = 0
    assert fit_memory(Student(), x, active) == [1]


def test_cuda_capture_pipeline_preserves_machine(lease):
    if not Path("red.gb").exists():
        pytest.skip("local ROM required")
    noise = Noise(0.0, (2, 2), (2, 2))
    early = HauntedEnv(16, seed=44, noise=noise, capture=6)
    regular = HauntedEnv(16, seed=44, noise=noise)
    early.capture_at_end[:8] = True
    cmd = torch.arange(16, device="cuda").remainder(8).byte()
    for tick in range(5):
        early.step(cmd)
        regular.step(cmd)
        assert torch.equal(early.machine.live.ram, regular.machine.live.ram)
        assert torch.equal(early.machine.live.planes, regular.machine.live.planes)
        assert torch.equal(early.latest, regular.obs)
        assert torch.equal(early.obs[:8], regular.obs[:8])
        if tick == 3:
            assert early.obs[:, 135].all() and torch.equal(early.obs, regular.obs)
        lease.tick()


def test_cuda_online_training_export_and_eval(lease, tmp_path, monkeypatch):
    """Exercise the CLI handoff from a cold critic through a binary-only reload."""
    from tools import eval_haunted_cart, train_haunted_cart

    if not Path("red.gb").exists():
        pytest.skip("local ROM required")
    lease.tick(True)
    train = [
        "train_haunted_cart.py",
        "--envs",
        "8",
        "--batch",
        "16",
        "--limit",
        "5",
        "--iterations",
        "2",
        "--save-every",
        "1",
        "--epochs",
        "1",
        "--rollout",
        "3",
        "--output",
        str(tmp_path),
    ]
    monkeypatch.setattr("sys.argv", [*train, "--retain-snapshots"])
    train_haunted_cart.main()
    monkeypatch.setattr(
        "sys.argv",
        [
            *train,
            "--student",
            "--updates",
            "2",
            "--teacher",
            str(tmp_path / "teacher.pt"),
            "--experience",
            str(tmp_path / "experience-0001.pt"),
            str(tmp_path / "experience-0002.pt"),
            "--mentor-lanes",
            "4",
            "--capture",
            "6",
        ],
    )
    train_haunted_cart.main()
    monkeypatch.setattr(
        "sys.argv",
        [
            "eval_haunted_cart.py",
            str(tmp_path / "hard-0002"),
            "--goal",
            "badge",
            "--seeds",
            "4",
            "--limit",
            "5",
            "--gap",
            "2",
            "2",
            "--length",
            "2",
            "2",
            "--capture",
            "24",
            "--compare",
            str(tmp_path / "hard-0002"),
            "0.02",
            "6",
        ],
    )
    result = eval_haunted_cart.evaluate(eval_haunted_cart.arguments())
    assert result["steps"] == 120 and len(result["groups"]) == 6
    assert result["capture"] == [24, 6]
    for group in result["groups"]:
        human = group["profile"] == "sabotage"
        assert group["human_ticks"] == 8 * human
        assert group["releases"] == 4 * human
        assert group["rate"] == 0
        assert group["combat_max"]["party_level_sum"] == 5
        assert group["combat_max"]["blackouts"] == 0


def test_cuda_select_bursts_pause_ghost_even_when_idle(lease):
    n = 1024
    injector = Injector(n, Noise(0.0, (1, 1), (10, 45), takeover=True), 114)
    cmd = torch.full((n,), 6, dtype=torch.uint8, device="cuda")
    reset = torch.ones(n, dtype=torch.bool, device="cuda")
    injector.apply(cmd, reset)
    reset.zero_()
    cmd.fill_(7)
    output = injector.apply(cmd, reset)
    select = injector.select.bool().clone()
    assert 0.4 < select.float().mean() < 0.6 and injector.human.all()
    assert (output[injector.state[:, 3] == 4] == 7).all()
    assert (injector.prev == 6).all()
    duration = injector.state[:, 2].clone() + 1
    assert duration.min() == 10 and duration.max() == 45
    output = injector.apply(cmd, reset)
    assert ((output == 0) & select).any()
    for tick in range(3, 47):
        injector.apply(cmd, reset)
        ghost = duration >= tick
        assert (injector.prev[ghost] == 6).all()
        assert (injector.select[ghost].bool() == select[ghost]).all()
        assert (injector.released[ghost].bool() == (duration[ghost] == tick)).all()
    lease.tick()


def test_cuda_generic_rewards_are_independent_of_quest_bits(lease):
    if not Path("red.gb").exists():
        pytest.skip("local ROM required")
    env = HauntedEnv(4, seed=113, goal="kanto", compact=True, limit=3)
    m = env.machine
    ram = m.live.ram
    w = ram[:, 8192:16384]
    a = torch.zeros(4, device="cuda", dtype=torch.uint8)
    # Every fresh event bit has the same value, including the parcel bit.
    w[0, 0x174E] ^= 1
    w[1, 0x1747] ^= 1
    w[2, 0x1356] |= 2
    w[3, 0x118C] += 1
    assert torch.equal(env.obs, env._obs())
    env._post(a)
    torch.testing.assert_close(
        env.reward, torch.tensor([0.2, 0.2, 100.0, 2.0], device="cuda")
    )
    env._post(a)
    assert not env.reward.any()
    # A live opponent going from full to zero HP pays damage + a KO once.
    w[:, 0x1057] = 1
    w[:, 0xFE6:0xFE8] = 0
    w[:, 0xFF4:0xFF6] = 0
    w[:, 0xFE7] = w[:, 0xFF5] = 20
    w[:, 0xFF3] = 5
    env._post(a)
    w[:, 0xFE7] = 0
    env._post(a)
    torch.testing.assert_close(env.reward, torch.full_like(env.reward, 1.3))
    env._post(a)
    assert not env.reward.any()
    w[:, 0x1057] = w[:, 0xF0B] = 0
    env._post(a)
    torch.testing.assert_close(env.reward, torch.full_like(env.reward, 0.75))
    w[:, 0x135E] = 58
    w[:, 0x116D] = 4
    env._post(a)
    w[:, 0x116D] = w[:, 0x118E]
    env._post(a)
    torch.testing.assert_close(env.reward, torch.full_like(env.reward, 0.5))
    assert (env.critic[:, 83] == 1).all()
    env.step(a)
    assert env.done.all()
    assert not env.critic[:, 84].any()
    assert not env.critic[:, 83].any()
    lease.tick()


def test_wave1_value_depends_on_observed_directed_edges():
    from tools.haunted_wave1.critic import Value

    value = Value(np.array([[9, 4, 13], [9, 5, 8], [13, 6, 16]]), 16)
    q = value.labels(np.array([9, 8, 13, 16, 12, 99]))
    assert np.isclose(q[0, 4], 0.995**2) and not q[0, 5]
    assert np.isclose(q[2, 6], 0.995)
    assert q[3, 1] == 1
    assert not q[[1, 4, 5]].any()


def test_wave1_hard_qat_matches_cartridge():
    from tools.haunted_wave1.student import CFG, Experts, extend, features

    torch.manual_seed(157)
    net = Experts()
    t = net.tensors(extend())
    x = np.full((7, 138), 127, np.uint8)
    x[:, 110:] = 0
    x[:, 134] = np.arange(len(x))
    x[:4, 95:99] = np.where(np.eye(4), 237, 127)
    data = np.stack([features(t, x, i) for i in range(3)])
    pred = net(torch.from_numpy(data), True).detach().numpy()
    for i in range(3):
        h = np.zeros(CFG.d_model, np.int8)
        h[118 : 121 + i] = 8
        for row, estimate in zip(x, pred[i], strict=True):
            logits, route, _ = forward_logits(CFG, t, row, h)
            assert route == (2 - i,)
            np.testing.assert_array_equal(estimate, logits)


@pytest.mark.parametrize("checkpoint", ["brock", "recovery", "cascade", "north2"])
def test_wave1_cartridge(checkpoint):
    from dataclasses import replace

    from tools.haunted_wave1.student import CFG

    cfg, t = load_checkpoint(Path("tools/haunted_wave1") / checkpoint)
    expected = replace(CFG, n_experts=7) if checkpoint == "north2" else CFG
    assert cfg == expected and cfg.compact
    for name in ("enc", "router", "up", "down", "state_in", "state_out", "head"):
        assert np.isin(t[name], [-1, 0, 1]).all()


def test_wave1_select_schedule():
    from tools.haunted_wave1.native import inputs

    for backend in ("pyboy", "blood"):
        keys = inputs("hold11", backend, 46000)
        assert keys[45000:45240] == bytes([8]) * 120 + bytes([9]) * 120
        assert keys[:45000] == inputs("11", backend, 45000)
    # Pin the full physical input stream of the verified two-badge trial.
    keys = inputs("hold18", "pyboy", 860000)
    assert keys.count(8) == keys.count(9) == 9240
    assert hashlib.sha256(keys).hexdigest() == (
        "fe5a32a7b5cbce0d5453b5f263bf62176e3d4b04190319dbc161a34a5b40516e"
    )
    blood_keys = inputs("hold6", "blood", 1481000)
    assert hashlib.sha256(blood_keys).hexdigest() == (
        "3dc8401cafe027c3fb8c53062893453cb533c2e134f49c38493ffe42093fb5af"
    )
    assert hashlib.sha256(inputs("hold6", "blood", 1100000)).hexdigest() == (
        "5b66c85f45e8513b3dcbe455a083cd1ae55825fa9de2cab8599dee5f101b4627"
    )


@pytest.mark.parametrize(
    "checkpoint,banks,digest",
    [
        (
            "cascade",
            38,
            "106fb389bba1f601b37d5ba70c722ad5fef14f02dd26623be2865c57a73f363a",
        ),
        (
            "north2",
            43,
            "9cabf57bc8d77e974aebf8d8583219dab19df65f720ac30dc04affed5b27f7e2",
        ),
    ],
)
def test_wave1_reproduce_cartridge(tmp_path, checkpoint, banks, digest):
    from tools.haunted_wave1.native import compile_cart

    if not Path("red.gb").exists():
        pytest.skip("local ROM required")
    cart = compile_cart(
        Path("tools/haunted_wave1") / checkpoint, tmp_path / "cart.gb", seed=61
    )
    assert cart.build.banks_used == banks
    assert hashlib.sha256(cart.path.read_bytes()).hexdigest() == digest


def test_wave1_reject_invalid_sampler_seeds():
    from tools.haunted_wave1.run import check_seeds

    check_seeds(65534, 2)
    for first, count in ((65534, 3), (65731, 264), (0, 1), (1, 0)):
        with pytest.raises(ValueError, match="16-bit seed"):
            check_seeds(first, count)


def test_wave1_native_counter_wrap(monkeypatch, tmp_path):
    from collections import defaultdict
    from types import SimpleNamespace

    from tools.haunted_wave1 import native

    rom = tmp_path / "test.gb"
    rom.write_bytes(b"")
    memory = defaultdict(int)
    memory[4, native.hw.MAGIC] = 72
    game = SimpleNamespace(memory=memory, stop=lambda save: None)

    def wrapped_counter(game, keys):
        for i, d in enumerate((65534, 65535, 0, 1)):
            game.memory[4, native.hw.DECISIONS] = d & 255
            game.memory[4, native.hw.DECISIONS + 1] = d >> 8
            yield 4 * i, 0

    monkeypatch.setattr(native, "boot", lambda rom, fill: game)
    monkeypatch.setattr(native, "play", wrapped_counter)
    assert native.trial((rom, "clean", 16, False))["decisions"] == 4


def test_wave1_post_badge_route_requires_a_visible_cue():
    from tools.haunted_wave1.beyond import REFIT, append_expert

    path = Path("tools/haunted_wave1/cascade")
    base, original = load_checkpoint(path)
    cfg, t = append_expert(path, refit=True)
    x = np.zeros(138, np.uint8)
    x[:110] = 127
    h = np.zeros(128, np.int8)
    h[118:123] = 8
    before, _, _ = forward_logits(base, original, x, h)
    after, route, h = forward_logits(cfg, t, x, h)
    np.testing.assert_array_equal(after, before)
    assert route == (0,) and not h[123]
    cue = x.copy()
    cue[list(REFIT[0])] = np.argmax(t["embed"][0])
    cue[list(REFIT[1])] = np.argmin(t["embed"][0])
    _, route, h = forward_logits(cfg, t, cue, h)
    assert route == (6,) and h[123] > 0
    for _ in range(100):
        _, route, h = forward_logits(cfg, t, x, h)
        assert route == (6,)
    assert h[123] == 8


def test_wave1_ghost_telemetry():
    from tools.haunted_wave1.run import FIELDS

    directory = Path("tools/haunted_wave1/traces")
    for checkpoint in (
        "live1",
        "live2",
        "holdout",
        "recovery64",
        "cascade64",
        "north64",
        "northLive",
        "northHoldValid",
    ):
        with np.load(directory / f"swarm_trace_{checkpoint}.npz") as trace:
            assert set(trace.files) == {"lane", *FIELDS}
            assert np.unique(trace["lane"]).size == 64
            steps = trace["step"]
            assert steps.shape[1] == 64 and (np.diff(steps, axis=0) > 0).all()
            for key in FIELDS:
                assert trace[key].shape == steps.shape and trace[key].dtype == np.int32
            human = trace["sabotage_active"].astype(bool)
            assert human.any() and (~human).any()
            np.testing.assert_array_equal(trace["expert_id"] == -1, human)
            assert (trace["select"] <= human).all()
            assert np.isin(trace["action"], range(8)).all()


@pytest.mark.parametrize(
    "run,frames,count,releases,furthest,digest",
    [
        (
            "northExtra_hold22",
            1980000,
            59842,
            189,
            35,
            "588d67ef95b92915a8c9fadd7428e0b7edb802a6d4da875899ea3861ee66d90c",
        ),
        (
            "northLong_hold22_2080000",
            2080000,
            62767,
            199,
            36,
            "47c61ab635cb409833fe7a380cd3c47cd81291fe63ad5f451319c6b8e8ef2243",
        ),
    ],
)
def test_wave1_verified_power_on_trace(run, frames, count, releases, furthest, digest):
    from tools.haunted_wave1.native import inputs

    directory = Path("tools/haunted_wave1/traces")
    with np.load(directory / f"poweron_{run}.npz") as trace:
        assert trace["physical"].tobytes() == inputs("hold22", "pyboy", frames)
        assert hashlib.sha256(trace["physical"]).hexdigest() == digest
        assert len(trace["frame"]) == count
        assert (np.diff(trace["frame"]) > 0).all()
        assert trace["released"].sum() == releases
        assert np.unique(trace["expert_id"]).tolist() == list(range(7))
        assert np.unique(trace["badges"]).tolist() == [0, 1, 3]
        assert furthest in trace["map"]
        assert (trace["badges"][trace["map"] == furthest] == 3).all()
