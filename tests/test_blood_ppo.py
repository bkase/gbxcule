"""GB10 integration tests. Build with blood/build_rl.sh before running."""

from __future__ import annotations

import os
from pathlib import Path

import pytest
import torch

from gbxcule.core.state_io import load_pyboy_state
from gbxcule.rl.blood_cuda import (
    LIBRARY,
    fused_gae,
    launch,
    packed2bpp_to_bf16,
    ppo_gradient,
    sample_logprob,
)
from gbxcule.rl.blood_parcel_env import (
    PIXELS,
    SENSES,
    BloodPokeredParcelEnv,
    Rewards,
    _State,
)
from gbxcule.rl.blood_ppo import PPO, BloodPPO, FastDualLobeActorCritic
from gbxcule.rl.packed_pixels import unpack_2bpp_u8
from gbxcule.rl.pokered_parcel_detectors import (
    delivered_parcel,
    get_bag_item_count,
    has_parcel,
    is_in_dialogue,
)
from gbxcule.rl.ppo import compute_gae, logprob_from_logits, ppo_losses

DIR = Path("states/rl_oak_parcel")
START = DIR / "start.state"
pytestmark = pytest.mark.skipif(
    os.getenv("GBXCULE_SKIP_CUDA") == "1"
    or not LIBRARY.exists()
    or not torch.cuda.is_available(),
    reason="Requires blood/build_rl.sh and CUDA",
)


def buffers(n):
    return (
        torch.empty((n, *PIXELS), device="cuda", dtype=torch.uint8),
        torch.empty((n, SENSES), device="cuda"),
        torch.empty(n, device="cuda"),
        torch.empty(n, device="cuda", dtype=torch.bool),
    )


def test_packed_against_full_scanlines():
    # Reconstruct both from exactly the same memory. Exercise the tile
    # wrap, every scroll phase, window splits, OAM priority ties, flips,
    # the ten-sprite limit, and the two sprite heights.
    env = BloodPokeredParcelEnv("red.gb", START, 1)
    pixels, senses, *_ = buffers(1)
    env.reset(pixels, senses)
    ram = env.ram[0]
    io = ram[16640:]
    gen = torch.Generator(device="cuda").manual_seed(7159)
    ram.random_(0, 256, generator=gen)
    for phase in range(8):
        for window in (0, 32):
            io[64] = 0x83 | (phase << 2) | window
            io[67] = 248 + phase
            io[74] = 2
            io[75] = 7 + phase
            ram[16384:16544:4] = 72
            ram[16385:16545:4] = 9 + phase
            launch("render", env.live.handle, pixels)
            frame = env.start_recording()
            assert torch.equal(unpack_2bpp_u8(pixels).view(72, 80), frame[::2, ::2])


def test_unpack_all_shades():
    p = torch.arange(8 * 1440, device="cuda").byte().reshape(8, *PIXELS)
    expected = unpack_2bpp_u8(p).float() / 3
    assert torch.equal(packed2bpp_to_bf16(p), expected.bfloat16())
    tiles = expected.view(8, 9, 8, 10, 8).transpose(2, 3).flatten(3)
    assert torch.equal(packed2bpp_to_bf16(p, patches=True), tiles.bfloat16())
    mean = torch.nn.functional.avg_pool2d(expected, 4)
    assert torch.equal(packed2bpp_to_bf16(p, pool=True), mean.bfloat16())
    with pytest.raises(ValueError):
        packed2bpp_to_bf16(p.transpose(2, 3))


@pytest.mark.parametrize("steps,n", [(1, 1), (128, 131), (64, 4096)])
def test_gae(steps, n):
    torch.manual_seed(87)
    r = torch.randn(steps, n, device="cuda")
    v = torch.randn_like(r)
    done = torch.rand_like(v) < 0.075
    last = torch.randn(n, device="cuda")
    a, ret = compute_gae(r, v, done, last, gamma=0.999, gae_lambda=0.98)
    raw, values = fused_gae(r, v, done, last, normalize=False)
    torch.testing.assert_close(raw, a, atol=1e-5, rtol=0)
    torch.testing.assert_close(values, ret, atol=1e-5, rtol=0)
    norm, _ = fused_gae(r, v, done, last)
    expected = (a - a.mean()) / (a.std(unbiased=False) + 1e-8)
    torch.testing.assert_close(norm, expected, atol=1e-5, rtol=0)


def test_categorical():
    n = 1 << 18
    torch.manual_seed(1234)
    head = torch.linspace(-1, 1, 9, device="cuda").repeat(n, 1) + 16384
    rng = torch.randint(1, 2**31, (n,), device="cuda", dtype=torch.int32)
    actions = torch.empty(n, dtype=torch.uint8, device="cuda")
    lp = torch.empty(n, device="cuda")
    v = torch.empty_like(lp)
    sample_logprob(head, rng, actions, lp, v)
    assert torch.equal(v, head[:, 8])
    assert actions.max() < 8
    expected = logprob_from_logits(head[:, :8], actions.int())
    torch.testing.assert_close(lp, expected, atol=5e-7, rtol=0)
    counts = torch.bincount(actions.long(), minlength=8)
    freq = head[0, :8].softmax(0) * n
    assert ((counts - freq).square() / freq).sum() < 30  # chi-squared, 7 df


def test_ppo_gradient_and_metrics():
    torch.manual_seed(789)
    n = 1031
    head = torch.randn(n, 9, device="cuda", requires_grad=True)
    a = torch.randint(8, (n,), device="cuda", dtype=torch.uint8)
    adv = torch.randn(n, device="cuda")
    old = logprob_from_logits(head.detach()[:, :8], a.int()) + torch.randn_like(adv)
    ret = torch.randn_like(adv)
    stats = torch.zeros(4, device="cuda")
    ref = ppo_losses(
        head[:, :8],
        a.int(),
        old,
        ret,
        adv,
        head[:, 8],
        clip=0.2,
        value_coef=0.5,
        entropy_coef=0.01,
        normalize_adv=False,
    )
    ref["loss_total"].backward()
    grad = ppo_gradient(
        head, a, old, adv, ret, stats, clip=0.2, value_coef=0.5, entropy_coef=0.01
    )
    torch.testing.assert_close(grad, head.grad, atol=1e-7, rtol=1e-5)
    expected = torch.stack(
        [ref[k] for k in ("loss_policy", "loss_value", "entropy", "clipfrac")]
    )
    torch.testing.assert_close(stats, expected, atol=2e-6, rtol=1e-5)


@pytest.mark.parametrize("name", ["start", "after_mart", "after_deliver"])
def test_detectors(name):
    path = DIR / (name + ".state")
    env = BloodPokeredParcelEnv("red.gb", path, 3)
    p, s, _, _ = buffers(3)
    env.reset(p, s)
    mem = torch.zeros(1, 65536, dtype=torch.uint8)
    state = load_pyboy_state(path, expected_cart_ram_size=32768)
    mem[0, 0xC000:0xE000] = torch.tensor(list(state.wram))
    events = mem[:, 0xD747:0xD887]
    assert torch.equal(env.events.cpu(), events.expand(3, -1))
    expected = [
        mem[0, 0xD35E] / 255,
        mem[0, 0xD362] / 255,
        mem[0, 0xD361] / 255,
        mem[0, 0xD057] != 0,
        is_in_dialogue(mem)[0],
        1.0,
        0.05,
        get_bag_item_count(mem)[0] / 20,
        has_parcel(mem, events)[0],
        delivered_parcel(mem, events)[0],
        (mem[0, 0xD74E] >> 1) & 1,
    ]
    torch.testing.assert_close(s[:, :11].cpu(), torch.tensor(expected).expand(3, -1))


def test_masked_reset_curiosity_and_anti_farming():
    env = BloodPokeredParcelEnv(
        "red.gb",
        START,
        3,
        frames=0,
        release=0,
        rewards=Rewards(dialogue=1, step=-0.001),
    )
    args = buffers(3)
    p, s, r, d = args
    env.reset(p, s)
    start = s.clone()
    initial = p.clone()
    a = torch.zeros(3, device="cuda", dtype=torch.uint8)
    env.step(a, *args)
    env.episodes[0, 1] = 65535
    env.snow[0].fill_(1)
    env.wram[0, 0x131D:0x131F] = torch.tensor([1, 0x46], device="cuda")
    env.wram[1, 0x174E] = 1
    env.wram[2, 0x0F94] = 1
    env.step(a, *args)
    assert d.tolist() == [False, True, False]
    assert env.episodes[:, 1].tolist() == [1, 2, 1]
    assert torch.count_nonzero(env.snow[0]).item() == 1
    assert torch.equal(s[1], start[1])
    assert torch.equal(p[1], initial[1])
    assert torch.equal(env.ram[1], env.start.ram[0])
    assert torch.equal(env.live.planes[:, 1], env.start.planes[:, 0])
    assert env.stats[:3].tolist() == [1, 1, 1]
    assert r.tolist() == pytest.approx([5.059, 9.999, 0.999])
    assert s[0, 8].item() == 1 and s[2, 4].item() == 1
    env.wram[2, 0x0F94] = 0
    env.wram[0, 0x131D] = 0
    env.step(a, *args)
    env.wram[2, 0x0F94] = 1
    env.wram[0, 0x131D] = 1
    env.step(a, *args)
    assert r.tolist() == pytest.approx([-0.001] * 3)
    assert env.stats[:3].tolist() == [1, 1, 1]


def test_warp_step_parity():
    from gbxcule.rl.pokered_packed_parcel_env import PokeredPackedParcelEnv

    n = 8
    ref = PokeredPackedParcelEnv(
        "red.gb", state_path=str(START), num_envs=n, max_steps=3, dialogue_bonus=0
    )
    env = BloodPokeredParcelEnv("red.gb", START, n, max_steps=3, snow_size=65536)
    args = buffers(n)
    p, s, r, d = args
    try:
        obs = ref.reset()
        env.reset(p, s)
        assert torch.equal(obs["pixels"], p)
        for t in range(4):
            actions = (torch.arange(n, device="cuda", dtype=torch.uint8) + t) % 8
            obs, reward, term, trunc, _ = ref.step(actions.int())
            env.step(actions, *args)
            torch.testing.assert_close(reward, r)
            assert torch.equal(d, term | trunc)
            if (term | trunc).any():
                ref.reset_mask(term | trunc)
            assert torch.equal(ref.backend.memory_torch()[:, 0xC000:0xE000], env.wram)
            assert torch.equal(obs["events"], env.events)
            assert torch.equal(obs["pixels"], p)
            torch.testing.assert_close(obs["senses"][:, :3], (s[:, :3] * 255).round())
    finally:
        ref.close()


def test_live_scheduling_non_multiple():
    # The last hardware warp has one machine. Compare every lane with the
    # first eight replicas, which share the same action history.
    n = 1025
    env = BloodPokeredParcelEnv("red.gb", START, n, frames=2, release=1)
    ref = BloodPokeredParcelEnv("red.gb", START, 8, frames=2, release=1, group=False)
    large, small = buffers(n), buffers(8)
    env.reset(*large[:2])
    ref.reset(*small[:2])
    lanes = torch.arange(n, device="cuda") % 8
    for t in range(3):
        actions = ((lanes + t) % 8).byte()
        count = env.live.planes[_State.instr_count.offset // 4]
        previous = count.clone()
        env.step(actions, *large)
        ref.step(actions[:8], *small)
        # Feedback is written in logical lane order, even after sorting.
        assert torch.equal(env.keys & 255, ((count - previous) >> 10).clamp(max=255))
        assert torch.equal(env.live.planes, ref.live.planes[:, lanes])
        assert torch.equal(env.ram, ref.ram[lanes])
        for actual, expected in zip(large, small, strict=True):
            assert torch.equal(actual, expected[lanes])


def test_live_vblank_rejoin_with_halted_and_trapped_lanes():
    # One active lane per reference warp, five per test warp, partial tail.
    n = 4097
    reference = BloodPokeredParcelEnv(
        "red.gb", START, 5, frames=3, release=1, group=False
    )
    env = BloodPokeredParcelEnv("red.gb", START, n, frames=3, release=1, group=False)
    for vector in (reference, env):
        vector.reset(*buffers(vector.num_envs)[:2])
        planes = vector.live.planes
        planes[_State.ie.offset // 4, 1::5] = 0
        planes[_State.halted.offset // 4, 1::5] = 1
        planes[_State.trap.offset // 4, 2::5] = 1
    lanes = torch.arange(n, device="cuda") % 5
    for t in range(2):
        actions = ((lanes + t) % 8).byte()
        env._emulate(actions)
        reference._emulate(actions[:5])
        assert torch.equal(env.live.planes, reference.live.planes[:, lanes])
        assert torch.equal(env.ram, reference.ram[lanes])


def test_live_register_sources_and_logical_flags():
    # Each PC starts four cycles before the frame boundary. Run just one
    # instruction per lane at consecutive byte offsets in a switched bank.
    a = 0x96
    sources = (0x01, 0x10, 0xFF, 0x0F, 0xC0, 0x2B, 0x69, a)
    code = bytearray()
    expected = []
    for op in (0x78, 0xA0, 0xA8, 0xB0):  # LD A,r / AND / XOR / OR
        for reg, v in enumerate(sources):
            code.append(op + reg)
            result = {0x78: v, 0xA0: a & v, 0xA8: a ^ v, 0xB0: a | v}[op]
            flags = (0x80 if not result else 0) | (0x20 if op == 0xA0 else 0)
            expected.append((result, 0x50 if op == 0x78 else flags))
    n = len(code)
    env = BloodPokeredParcelEnv("red.gb", START, n, frames=1, release=1)
    state = _State(
        a=a,
        f=0x50,
        b=sources[0],
        c=sources[1],
        d=sources[2],
        e=sources[3],
        h=sources[4],
        l=sources[5],
        frame_cycle=70224 - 4,
        lcdc=0x91,
        next_dot=80,
        lo=2,
        rom1=0x8000,
    )
    env.start.planes[:, 0].copy_(torch.frombuffer(bytearray(state), dtype=torch.int32))
    env.rom[0x8000 : 0x8000 + n] = torch.frombuffer(code, dtype=torch.uint8)
    env.reset(*buffers(n)[:2])
    planes = env.live.planes
    planes[_State.pc.offset // 4] = 0x4000 + torch.arange(n, device="cuda")
    env.wram[:, 0x2B] = sources[6]
    env._emulate(torch.zeros(n, dtype=torch.uint8, device="cuda"))
    assert not env.live.trapped.item()
    assert (planes[_State.instr_count.offset // 4] == 1).all()
    af = planes[[_State.a.offset // 4, _State.f.offset // 4]].T
    assert torch.equal(af.cpu(), torch.tensor(expected, dtype=torch.int32))


def test_live_guarded_loop_boundaries():
    # Scanline capture must execute the guest loop for every line. Use
    # that path as a reference for the live backward-branch shortcut.
    env = BloodPokeredParcelEnv("red.gb", START, 1, frames=1, release=1, group=False)
    pixels, senses, _, _ = buffers(1)
    frame = torch.empty((1, 144, 160), dtype=torch.uint8, device="cuda")
    action = torch.zeros(1, dtype=torch.uint8, device="cuda")
    env.rom[0x40:0x68:8] = 0xD9  # RETI
    env.rom[0x300] = 0xC9  # RET
    cases = [
        # CALL, a temporary HRAM write and a bank switch, then restore.
        ("cd0003 3e02 e088 ea0020 3e01 e088 ea0020", {}),
        ("00", {"ly": 142, "ie": 1}),  # VBlank during the wait
        ("00", {"frame_cycle": 70224 - 557}),  # short final trip
        ("cd0003", {"sp": 0xC006}),  # too little WRAM below SP
        ("cd0003", {"sp": 0xE000}),
        ("0424af", {"b": 0, "h": 0}),  # colliding B/H tags, unequal state
        ("34af", {}),  # changed WRAM byte, identical registers
        ("f004e088af", {}),  # DIV is observable
        ("f044e088af", {}),  # LY is observable
        ("3ec0e046", {}),  # OAM DMA
        ("00", {"tac": 5, "tima": 255, "ie": 4, "delay": 4}),
        ("00", {"stat": 0x78, "ie": 2}),
        ("00", {"ime": 0, "ime_delay": 1, "irq": 1, "ie": 1}),
    ]
    for body, changes in cases:
        code = bytearray.fromhex(body)
        code.extend([0x18, 254 - len(code)])  # JR to the start of the loop
        env.rom[0x200 : 0x200 + len(code)] = torch.frombuffer(code, dtype=torch.uint8)
        state = _State(
            pc=0x200,
            sp=0xDFF1,
            h=0xC0,
            l=1,
            ime=1,
            lcdc=0x91,
            next_dot=80,
            lo=1,
            rom1=0x4000,
            instr_count=0xFFFFFFF0,
            cycle_count=0xFFFFFF00,
        )
        for name, value in changes.items():
            setattr(state, name, value)
        env.start.planes[:, 0].copy_(
            torch.frombuffer(bytearray(state), dtype=torch.int32)
        )
        env.reset(pixels, senses)
        env._emulate(action)
        expected = env.live.planes.clone(), env.ram.clone()
        env.reset(pixels, senses)
        env.start_recording()
        env._record(action, frame)
        assert not env.live.trapped.item()
        assert torch.equal(expected[0], env.live.planes), (body, changes)
        assert torch.equal(expected[1], env.ram), (body, changes)


def test_live_diverged_recording_baseline():
    # Mix three real save states. Each reference owns scanline latches,
    # while the vector uses work sorting and the live loop shortcuts.
    names = ("start", "after_mart", "after_deliver")
    env = BloodPokeredParcelEnv("red.gb", START, len(names))
    env.reset(*buffers(len(names))[:2])
    refs = []
    frame = torch.empty((1, 144, 160), dtype=torch.uint8, device="cuda")
    for i, name in enumerate(names):
        ref = BloodPokeredParcelEnv("red.gb", DIR / f"{name}.state", 1)
        ref.reset(*buffers(1)[:2])
        ref.start_recording()
        refs.append(ref)
        env.live.planes[:, i].copy_(ref.live.planes[:, 0])
        for field in ("ram", "cart", "serial"):
            getattr(env.live, field)[i].copy_(getattr(ref.live, field)[0])
    for t in range(6):
        actions = (torch.arange(3, device="cuda", dtype=torch.uint8) * 3 + t) % 8
        env._emulate(actions)
        for i, ref in enumerate(refs):
            ref._record(actions[i : i + 1], frame)
            assert torch.equal(env.live.planes[:, i], ref.live.planes[:, 0])
            for field in ("ram", "cart", "serial"):
                assert torch.equal(
                    getattr(env.live, field)[i], getattr(ref.live, field)[0]
                )
        assert not env.live.trapped.item()


@pytest.mark.parametrize("segment_steps", [None, 3])
def test_one_iteration_matches_eager(segment_steps):
    with torch.cuda.stream(torch.cuda.Stream()):
        cfg = PPO(steps=4, minibatch=128, epochs=2)
        runs = []
        for graph in (False, True):
            torch.manual_seed(23)
            env = BloodPokeredParcelEnv(
                "red.gb", START, 64, frames=2, release=1, max_steps=3
            )
            trainer = BloodPPO(env, cfg)
            if graph:
                trainer.capture(segment_steps=segment_steps)
            torch.manual_seed(151)
            pauses = []
            metrics = trainer.iteration(
                between_segments=lambda seen=pauses: seen.append(True)
            )
            assert len(pauses) == int(graph and segment_steps is not None)
            runs.append((trainer, metrics))
        (eager, a), (replay, b) = runs
        for key in ("pixels", "senses", "actions", "dones", "logp", "returns"):
            assert torch.equal(getattr(eager, key), getattr(replay, key))
        torch.testing.assert_close(a, b, rtol=1e-5, atol=1e-6)
        torch.testing.assert_close(eager.model.state_dict(), replay.model.state_dict())


@torch.no_grad()
def test_recurrent_minibatch_reproduces_rollout_across_resets():
    torch.manual_seed(151)
    n, t = 128, 8
    env = BloodPokeredParcelEnv("red.gb", START, n, frames=0, release=0, max_steps=3)
    train = BloodPPO(env, PPO(steps=t, minibatch=n * t, sequence=4))
    train._rollout()
    assert train.hidden is not None
    assert not train.hidden[3].any() and not train.hidden[6].any()
    # The second chunk starts mid-episode, with a nonzero initial state.
    for start in (0, 4):
        chunk = slice(start, start + 4)
        head, h = train.model(
            train.pixels[chunk].flatten(0, 1),
            train.senses[chunk].flatten(0, 1),
            train.hidden[start],
            train.dones[chunk],
        )
        assert h is not None
        lp = logprob_from_logits(head[:, :8], train.actions[chunk].flatten().int())
        # The 128-row and 512-row BF16 linear projections use different
        # GEMMs. BF16 rounding reaches the GRU input as well as the head.
        torch.testing.assert_close(lp, train.logp[chunk].flatten(), atol=2e-3, rtol=0)
        torch.testing.assert_close(
            head[:, 8], train.values[chunk].flatten(), atol=2e-3, rtol=0
        )
        torch.testing.assert_close(h, train.hidden[start + 4], atol=2e-3, rtol=0)
        # At matching batch size the recurrent state and reset mask must be exact.
        prev = train.hidden[start]
        for t in range(start, start + 4):
            _, state = train.model(
                train.pixels[t], train.senses[t], prev, train.dones[t : t + 1]
            )
            assert state is not None and torch.equal(state, train.hidden[t + 1])
            prev = state


@pytest.mark.parametrize(
    "cnn,sequence,dyna",
    [(False, 1, False), (True, 1, False), (False, 4, False), (False, 1, True)],
)
def test_training_eager_and_graph_no_sync(cnn, sequence, dyna):
    torch.manual_seed(7)
    with torch.cuda.stream(torch.cuda.Stream()):
        env = BloodPokeredParcelEnv(
            "red.gb", START, 64, frames=1, release=1, max_steps=3
        )
        trainer = BloodPPO(
            env,
            PPO(
                steps=8, minibatch=256, epochs=2, cnn=cnn, sequence=sequence, dyna=dyna
            ),
        )
        before = trainer.model.head.weight.clone()
        trainer.capture()
        assert torch.equal(before, trainer.model.head.weight)
        old_mode = torch.cuda.get_sync_debug_mode()
        try:
            torch.cuda.set_sync_debug_mode("error")
            m = trainer.iteration()
            m2 = trainer.iteration()
        finally:
            torch.cuda.set_sync_debug_mode(old_mode)
        assert torch.isfinite(m).all() and torch.isfinite(m2).all()
        assert m[7] == 128 and m2[7] == 192
        if dyna:
            assert trainer.fit is not None
            # No transitions through the time limit enter the learned dynamics.
            assert trainer.fit.keys[:, 1].sum().item() == 64 * 16 - 128 - 192
            assert trainer.fit.stats.tolist() == [0, 0]
        assert not torch.equal(before, trainer.model.head.weight)
        assert env.live.trapped.item() == 0
        assert trainer.optimizer.state[trainer.model.head.weight]["step"].item() == 8
        eager = BloodPPO(env, trainer.cfg)
        try:
            torch.cuda.set_sync_debug_mode("error")
            m = eager.iteration()
        finally:
            torch.cuda.set_sync_debug_mode(old_mode)
        assert torch.isfinite(m).all()


def test_stage_novelty_and_terminal_observation():
    env = BloodPokeredParcelEnv(
        "red.gb",
        START,
        1,
        frames=0,
        release=0,
        rewards=Rewards(snow=0, discovery=1, pickup=15, delivery=75, item=0),
    )
    p, s, r, done = buffers(1)
    env.reset(p, s)
    action = torch.zeros(1, device="cuda", dtype=torch.uint8)

    def visit(map_id):
        env.wram[0, 0x135E] = map_id
        env.step(action, p, s, r, done)
        return r.item()

    assert visit(40) == 0
    assert visit(255) == 1
    assert s[0, 37].item() == 1
    assert visit(255) == 0
    assert s[0, 37].item() == 0
    assert visit(40) == 0
    env.wram[0, 0x131D:0x131F] = torch.tensor([1, 0x46], device="cuda")
    env.wram[0, 0x174E] = 2
    assert visit(255) == 16
    assert s[0, 39].item() == 1
    assert visit(40) == 1
    env.wram[0, 0x131D] = 0
    assert visit(255) == 0
    assert s[0, 39].item() == 1 and s[0, 8].item() == 0
    env.wram[0, 0x174E] = 3
    assert visit(40) == 75
    assert done.item() and env.last[0, 1:4].tolist() == [0, 3, 8]
    assert env.wram[0, 0x174E].item() == 0
    assert env.total_reward.tolist() == [93, 93]
    assert visit(255) == 1


@torch.no_grad()
def test_recording_matches_live_emulator():
    torch.manual_seed(15)
    a, b = [BloodPokeredParcelEnv("red.gb", START, 1) for _ in range(2)]
    live, recorded = buffers(1), buffers(1)
    a.reset(*live[:2])
    b.reset(*recorded[:2])
    assert b.start_recording().shape == (144, 160)
    video = torch.empty((6, 144, 160), device="cuda", dtype=torch.uint8)
    model = FastDualLobeActorCritic().cuda()
    for _ in range(4):
        head, _ = model(*live[:2])
        action = head[:, :8].argmax(1).byte()
        a.step(action, *live)
        b.step(action, *recorded, record=video)
        for x, y in zip(live, recorded, strict=True):
            assert torch.equal(x, y)
        assert torch.equal(a.ram, b.ram)
        assert torch.equal(a.live.planes, b.live.planes)
        assert video.max().item() == 3


def test_end_on_faint_excludes_blackouts():
    env = BloodPokeredParcelEnv(
        "red.gb", START, 1, frames=0, release=0, end_on_faint=True
    )
    p, s, r, done = buffers(1)
    env.reset(p, s)
    env.wram[0, 0x116C:0x116E] = 0
    env.step(torch.zeros(1, dtype=torch.uint8, device="cuda"), p, s, r, done)
    assert done.item() and not env.last[0, 2].item()
    assert env.stats[23].item() == 1 and s[0, 5].item() == 1


def test_empirical_backup_skips_timeouts_and_cuts_pickup():
    from gbxcule.rl.blood_dyna import FitPolicy, PolicyFit

    fit = PolicyFit(FitPolicy().cuda(), Rewards(), 0.9, 30)
    s = torch.zeros(5, 1, SENSES, device="cuda")
    s[:, 0, 1] = torch.arange(5, device="cuda") / 255
    s[2:, 0, 39] = 1
    actions = torch.arange(4, device="cuda", dtype=torch.uint8)[:, None]
    done = torch.tensor([[False], [False], [True], [True]], device="cuda")
    delivered = torch.tensor([[False], [False], [True], [False]], device="cuda")
    fit.update(s, actions, done, delivered)
    keys = fit.keys[:, 0] - 1
    # The first move discounts pickup. The next stage has its own value.
    for key, expected in [(0, 4.5), (1 << 8, 5), ((1 << 24) + (2 << 8), 10)]:
        assert fit.values[0, keys == key, 0].item() == pytest.approx(expected)
    assert fit.keys[:, 1].sum().item() == 3


def test_verified_rom_patch_falls_back(tmp_path):
    """Exercise both ways to replace a byte of an otherwise matching ROM."""
    from gbxcule.rl.blood_cuda import compiled_rom

    data = bytearray(Path("red.gb").read_bytes())
    optimized = compiled_rom(data)
    # A patched VBlank vector must execute its illegal opcode. Pick a
    # budget that would admit the full immutable vector and handler.
    data[0x40] = 0xD3
    path = tmp_path / "patched.gb"
    path.write_bytes(data)
    assert not compiled_rom(data)
    for rom in ("red.gb", path):
        env = BloodPokeredParcelEnv(rom, START, 1, frames=1, release=1)
        assert env._compiled == (optimized and rom == "red.gb")
        if rom == "red.gb":
            env.rom[0x40] = 0xD3
        assert not env._compiled
        env.reset(*buffers(1)[:2])
        fields = dict(
            pc=0x40,
            sp=0xDFE0,
            ime=0,
            halted=0,
            frame_cycle=0,
            lcdc=0x91,
            ly=144,
            dot=0,
            next_dot=456,
            irq=0,
            tac=0,
        )
        for name, value in fields.items():
            env.live.planes[getattr(_State, name).offset // 4, 0] = value
        env._emulate(torch.zeros(1, dtype=torch.uint8, device="cuda"))
        assert env.live.trapped.item() == 1
        assert env.live.planes[_State.pc.offset // 4, 0] == 0x40
        assert env.live.planes[_State.trap_opcode.offset // 4, 0] == 0xD3


def test_captured_rom_stays_immutable_after_patch():
    env = BloodPokeredParcelEnv("red.gb", START, 1, frames=1, release=1, group=False)
    if not env._compiled:
        pytest.skip("requires the verified recompiler build")
    env.reset(*buffers(1)[:2])
    action = torch.zeros(1, dtype=torch.uint8, device="cuda")
    # Leave room for one PUSH AF, forcing the old graph to read its ROM
    # allocation even though the handler is a compiled entry point.
    for name, value in dict(
        pc=0x2024, sp=0xDFE0, frame_cycle=70224 - 16, halted=0, ime=0, irq=0
    ).items():
        env.live.planes[getattr(_State, name).offset // 4, 0] = value
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        env._emulate(action)
    env.rom[0x2024] = 0xD3
    graph.replay()
    assert env.live.trapped.item() == 0
    assert env.live.planes[_State.pc.offset // 4, 0] == 0x2025
    assert env.live.planes[_State.sp.offset // 4, 0] == 0xDFDE
    env.live.planes[_State.pc.offset // 4, 0] = 0x2024
    env._emulate(action)
    assert env.live.trapped.item() == 1
