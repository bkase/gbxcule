"""Signal fixtures never enter a rollout, archive, checkpoint or recording."""

from __future__ import annotations

import os
from pathlib import Path

import pytest
import torch

from gbxcule.rl.blood_cuda import LIBRARY, kanto_memory
from gbxcule.rl.blood_dyna import KantoDyna
from gbxcule.rl.blood_kanto_env import FEATURES, SENSES, Frontier, KantoEnv
from gbxcule.rl.blood_kanto_policy import Student

pytestmark = pytest.mark.skipif(
    os.getenv("GBXCULE_SKIP_CUDA") == "1"
    or not LIBRARY.exists()
    or not Path("red.gb").exists()
    or not torch.cuda.is_available(),
    reason="Requires built Blood CUDA and local Red ROM",
)


@pytest.fixture
def env():
    return KantoEnv(3)


def sense(env):
    # Exercise only the detector, without executing any game instructions.
    env.observe(torch.zeros(env.n, dtype=torch.uint8, device="cuda"))


@torch.no_grad()
def test_native_student_memory_matches_every_recurrent_step():
    model = Student().cuda()
    x = torch.randn(1031, 512, device="cuda")
    h = torch.zeros_like(x[:1])
    expected = []
    for row in x.split(1):
        h = model.memory(row, h)
        expected.append(h)
    assert torch.equal(kanto_memory(x, model.sign), torch.cat(expected))
    with pytest.raises(ValueError):
        kanto_memory(x[:, ::2], model.sign)


def test_root(env):
    s = dict(zip(FEATURES, env.senses[0].tolist(), strict=True))
    assert len(s) == SENSES
    assert [
        s[k]
        for k in (
            "stage",
            "badges",
            "events",
            "party",
            "species",
            "lead_level",
            "lead_hp",
            "lead_max",
            "move_0",
            "move_1",
            "pp_0",
            "pp_1",
        )
    ] == [0, 0, 0, 1, 153, 5, 20, 20, 33, 45, 35, 40]
    sense(env)
    assert not env.reward.any().item()


def test_milestones_epoch_and_one_time_rewards(env):
    w = env.wram
    w[:, 0x131E] = 0x46
    sense(env)
    assert not env.reward.any().item()
    w[:, 0x131D] = 1
    sense(env)
    assert env.senses[0, 48].item() == 1 and env.reward.min().item() > 10
    w[:, 0x131D] = 0
    sense(env)
    w[:, 0x131D] = 1
    sense(env)
    assert not env.reward.any().item()
    for i in range(8):
        w[:, 0x1356] = (2 << i) - 1
        sense(env)
        assert env.senses[0, 50].item() == i + 1
        assert env.reward.min().item() >= 100 * (i + 1)
        assert env.history[0, 89].item() == i + 3
    w[:, 0x1356] = 0
    sense(env)
    w[:, 0x1356] = 255
    sense(env)
    assert not env.reward.any().item()
    assert env.senses[0, 48].item() == 9
    w[:, 0x15A2] = 1
    sense(env)
    assert env.done.all().item() and env.reward.min().item() >= 1000


def test_all_flag_polarities(env):
    env.events.bitwise_xor_(255)
    sense(env)
    assert env.senses[0, 51].item() == 2560
    assert (env.history[:, :80] == -1).all().item()
    for _ in range(2):
        env.events.bitwise_xor_(255)
        sense(env)
        assert not env.reward.any().item()
    env.reset()
    assert not env.senses[:, 51].any().item()


def test_continuing_and_time_limited_rollouts(env):
    # Set only the detector fixture's decision counter. No machine is stepped.
    env.history[:, 88] = torch.tensor([49_999, 99_999, 100_000], device="cuda")
    sense(env)
    assert not env.done.any().item()
    assert env.senses[:, 11].tolist() == [0.5, 1.0, 1.0]
    env.wram[:, 0x15A2] = 1
    sense(env)
    assert env.done.all().item()
    limited = KantoEnv(1, max_steps=2)
    sense(limited)
    assert not limited.done.item() and limited.senses[0, 11].item() == 0.5
    sense(limited)
    assert limited.done.item() and limited.senses[0, 11].item() == 1


def test_hm_items_party_and_menu(env):
    w = env.wram
    w[:, 0x131D] = 3
    w[:, 0x131E] = 0x2A
    w[:, 0x1320] = 0xC4
    w[:, 0x1322] = 0xC8
    w[:, 0x1163] = 2
    w[:, 0x118C + 44] = 7
    for j, move in enumerate((15, 57, 70, 148)):
        w[:, 0x1173 + 44 + j] = move
    for j, addr in enumerate(
        (0xCD6B, 0xD125, 0xCC26, 0xCC28, 0xCC24, 0xCC36, 0xCFBE, 0xCF94)
    ):
        w[:, addr - 0xC000] = 10 + j
    sense(env)
    assert env.senses[0, 64:72].tolist() == list(range(10, 18))
    assert env.senses[0, 101:105].tolist() == [0, 0, 1, 1]
    assert env.senses[0, 108:113].tolist() == [1] * 5
    assert env.senses[0, 53].item() == 12
    w[:, 0x131E] = 0x30
    sense(env)
    assert env.senses[0, 101].item() == 1
    w[:, 0x1163] = 1
    sense(env)
    w[:, 0x1163] = 2
    sense(env)
    assert not env.reward.any().item()


def test_combat_damage_and_heal_caps(env):
    w = env.wram
    w[:, 0x1057] = 2
    w[:, 0xF0B] = 0  # wBattleResult begins as a loss in the supplied save.
    w[:, 0xFE7] = w[:, 0xFF5] = 20
    w[:, 0xFF3] = 8
    w[:, 0x101C] = 33
    w[:, 0x102D] = 35
    sense(env)
    w[:, 0xFE7] = 10
    w[:, 0x102D] = 34
    sense(env)
    assert env.senses[0, 63].item() == 1
    assert env.reward[0].item() == pytest.approx(0.1)
    w[:, 0xFE7] = 20
    sense(env)
    w[:, 0xFE7] = 10
    sense(env)
    assert not env.reward.any().item()
    w[:, 0xFE7] = 0
    sense(env)
    w[:, 0x1057] = 0
    sense(env)
    assert env.senses[0, 80:83].tolist() == [20, 1, 1]
    w[:, 0x135E] = 41
    for i in range(2):
        w[:, 0x116D] = 4
        sense(env)
        w[:, 0x116D] = 20
        sense(env)
        assert env.reward[0].item() == (0.5 if i == 0 else 0.0)


def test_archive_includes_physical_machine_and_history(env):
    env.base.group = True
    net = Student().cuda()
    bank = Frontier(env, 4)
    slots = torch.tensor([1, 2], device="cuda")
    src = torch.tensor([0, 1], device="cuda")
    dst = torch.tensor([2, 0], device="cuda")
    ids = torch.tensor([5, 6], device="cuda")
    h = torch.zeros(3, 512, device="cuda")
    prior = torch.cuda.get_sync_debug_mode()
    try:
        torch.cuda.set_sync_debug_mode("error")
        for _ in range(2):
            logits, h = net(env.senses, h)
            env.step(logits.argmax(1).byte())
        bank.save(slots, src, ids)
        saved = {k: v.index_select(0, src) for k, v in env.buffers().items()}
        env.reset()
        bank.branch(slots, dst)
    finally:
        torch.cuda.set_sync_debug_mode(prior)
    for k, v in env.buffers().items():
        assert torch.equal(v.index_select(0, dst), saved[k])
    assert torch.count_nonzero(saved["work"]).item() == 2
    assert env.base.keys[1].item() == 0
    assert bank.parents.tolist() == [6, 0, 5]


def test_dyna_large_support_and_no_sync():
    fit = KantoDyna()
    n = 16384
    s = torch.zeros(2, n, SENSES, device="cuda")
    s[:, :, 0] = torch.arange(n, device="cuda").div(256, rounding_mode="floor") / 255
    s[:, :, 1] = torch.arange(n, device="cuda").remainder(256) / 255
    s[0, :, 48] = 16
    s[1, :, 48] = 17
    a = torch.zeros(1, n, device="cuda", dtype=torch.uint8)
    done = torch.zeros_like(a, dtype=torch.bool)
    prior = torch.cuda.get_sync_debug_mode()
    try:
        torch.cuda.set_sync_debug_mode("error")
        fit.update(s, a, done, steps=2)
    finally:
        torch.cuda.set_sync_debug_mode(prior)
    assert fit.stats[:3].tolist() == [0, 0, 2 * n]
    assert fit.values.max().item() == pytest.approx(10.0)


def test_story_and_independent_snow_epochs(env):
    s = env.senses
    w = env.wram
    # Representative progress events in each part of the flag range.
    events = (37, 1406, 1372, 1504, 296, 1167, 1225, 1935, 2273, 2281, 2289, 2297, 2305)
    for event in events:
        w[1, 0x1747 + event // 8].bitwise_or_(1 << (event % 8))
        sense(env)
    assert s[:, 48].tolist() == [0, len(events), 0]
    assert s[1, 51].item() == len(events)
    assert s[1, 131:140].tolist() == [1] * 9
    w[:, 0x1362] = 10
    sense(env)
    torch.testing.assert_close(env.reward, torch.full_like(env.reward, 0.03))
    w[:, 0x1362] = 5
    sense(env)
    assert not env.reward.any().item()
    w[0, 0x1356] = 1
    sense(env)
    w[:, 0x1362] = 10
    sense(env)
    assert env.reward[0].item() == pytest.approx(0.03)
    assert env.reward[1:].tolist() == [0, 0]


def test_wild_reveal_rebases_full_hp_only_before_damage(env):
    w = env.wram
    w[:, 0x1057] = 1
    w[:, 0xF0B] = 0
    w[:, 0xFF3] = 30
    w[:, 0xFE7] = w[:, 0xFF5] = 81
    sense(env)
    # Marowak's maximum changes from 81 to 80 on the Scope reveal.
    w[:, 0xFE7] = w[:, 0xFF5] = 80
    sense(env)
    assert not env.reward.any().item()
    w[:, 0xFE7] = 20
    sense(env)
    assert env.senses[0, 80].item() == 60
    w[:, 0xFE7] = w[:, 0xFF5] = 81
    sense(env)
    w[:, 0xFF5] = 80
    w[:, 0xFE7] = 20
    sense(env)
    assert env.senses[0, 80].item() == 60
    w[:, 0xFE7] = 0
    sense(env)
    w[:, 0x1057] = 0
    sense(env)
    assert env.senses[0, [80, 81, 86]].tolist() == [80, 1, 1]


def test_trainer_intro_can_replace_stale_safari_opponent_once(env):
    w = env.wram
    w[:, 0x1057] = 2
    w[:, 0xF0B] = 0
    w[:, 0xFF3] = 25
    w[:, 0xFE7] = w[:, 0xFF5] = 89
    sense(env)
    # Route 8 initially displayed the previous full-health Kangaskhan.
    w[:, 0xFF3] = 24
    w[:, 0xFE7] = w[:, 0xFF5] = 57
    sense(env)
    assert env.senses[0, 80].item() == 0
    w[:, 0xFE7] = 15
    sense(env)
    assert env.senses[0, 80].item() == 42
    w[:, 0xFE7] = w[:, 0xFF5] = 89
    sense(env)
    w[:, 0xFF5] = 57
    w[:, 0xFE7] = 0
    sense(env)
    w[:, 0x1057] = 0
    sense(env)
    assert env.senses[0, [80, 81, 86]].tolist() == [57, 1, 1]
