"""Archive integrity and recurrent input contract, independent of a ROM or GPU."""

from __future__ import annotations

import pytest
import torch

from gbxcule.rl.blood_kanto_env import FEATURES, SENSES, check_bank, restore_buffers
from gbxcule.rl.blood_kanto_policy import Student


def test_legacy_checkpoint_initializes_work_only_on_restored_lanes():
    dst = dict(work=torch.ones(4), ram=torch.zeros(4, 8))
    ram = torch.arange(16).view(2, 8).float()
    restore_buffers(dst, {"ram": ram}, slice(2))
    assert dst["work"].tolist() == [0, 0, 1, 1]
    assert torch.equal(dst["ram"][:2], ram)
    restore_buffers(dst, {"ram": ram, "work": torch.tensor([2, 3])}, slice(2))
    assert dst["work"].tolist() == [2, 3, 1, 1]
    with pytest.raises(KeyError):
        restore_buffers(dst, {}, slice(2))


def test_revisit_keeps_original_birth_ids(tmp_path):
    # Two slots from generation 1 survive a revisit. Generation 4 occupies the
    # second pair. Neither slot age nor current generation determines ancestry.
    ids = torch.tensor([7, 8, 13, 14])
    senses = torch.arange(4 * SENSES).reshape(4, SENSES).float()
    for g, i in ((1, 0), (4, 2)):
        torch.save(
            dict(ids=ids[i : i + 2].clone(), obs=senses[None, i : i + 2].clone()),
            tmp_path / f"lineage-{g:05}.pt",
        )
    state = dict(gen=5, ids=ids, bank=dict(senses=senses))
    check_bank(tmp_path, state, seeds=4, keep=2)
    senses[1, 23] += 1
    with pytest.raises(ValueError, match="generation 1"):
        check_bank(tmp_path, state, seeds=4, keep=2)
    ids[0] = 15
    with pytest.raises(ValueError, match="Invalid archive node"):
        check_bank(tmp_path, state, seeds=4, keep=2)


def test_student_ignores_step_return_and_training_counters():
    model = Student().eval()
    s = torch.zeros(2, SENSES)
    s[1, 11] = 0.87
    s[1, 13] = 10
    for key in ("steps", "return", "damage", "wins", "trainers", "heals", "kos"):
        s[1, FEATURES.index(key)] = 234
    with torch.no_grad():
        x = model.encode(s)
        torch.testing.assert_close(x[0], x[1])
        s[1, FEATURES.index("stage")] += 1
        y = model.encode(s)
        assert not torch.equal(y[0], y[1])
        # The same current observation can produce different actions in
        # different contexts, such as holding a conversation on one tile.
        _, hidden = model(s, torch.zeros_like(x))
        logits, _ = model(torch.zeros_like(s), hidden)
        assert not torch.equal(logits[0], logits[1])


def test_return_context_learns_facing_and_menu_from_prior_healing(tmp_path):
    from tools.rl_train_blood_kanto import hindsight

    obs = torch.zeros(4, 1, SENSES)
    obs[:, 0, :3] = torch.tensor([58, 7, 2]) / 255
    obs[:, 0, [32, 38, 40, 67]] = torch.tensor([2.0, 1.0, 0.0, 1.0])
    obs[:, 0, 54:56] = torch.tensor([7.0, 34.0])
    obs[-1, 0, 54] = 34
    torch.save({"obs": obs}, tmp_path / "lineage-00000.pt")
    samples = obs[0].repeat(5, 1)
    samples[:, 0] = 64 / 255
    samples[1, 32] = 3
    samples[2, 40] = 1
    samples[3, 67] = 7
    samples[4, 1] = 8 / 255
    before = samples.clone()
    base = hindsight(tmp_path, 1, 58, True, transfer_map=64)(samples.numpy())
    assert (base[:4] == base[0]).all()
    enhanced = hindsight(tmp_path, 1, 58, True, transfer_map=64, interaction=True)
    scores = enhanced(samples.numpy())
    assert all(scores[0] > score for score in scores[1:])
    assert scores[-1] == base[-1]
    assert torch.equal(samples, before)


def test_automatic_return_only_selects_real_recoveries(tmp_path):
    import numpy as np

    from tools.rl_train_blood_kanto import Resupply

    cycle = Resupply(tmp_path, 0, 64)
    s = np.zeros((4, SENSES), np.float32)
    s[:, 54] = 32
    s[:, 156] = 1
    s[:, 72] = 73
    s[:, 76] = [10, 2, 7, 10]
    s[:, 82] = [1, 2, 2, 1]
    s[2, 3] = 1
    births = np.arange(4)
    eligible = np.ones(4, bool)
    # A healthy but older branch, and stale PP during battle, cannot
    # supersede a more recent depleted trainer victory.
    assert cycle.select(s, births, 4, eligible).tolist() == [False, True, False, False]
    assert cycle.recovering
    cycle = Resupply(tmp_path, 0, 64, cycle.snapshot())
    assert cycle.recovering and cycle.pp[73] == 10
    s[3, 0] = 64 / 255
    s[3, 82] = 2
    assert cycle.select(s, births, 5, eligible).tolist() == [False, False, False, True]
    assert not cycle.recovering
    births[2] = 5
    assert cycle.select(s, births, 6, eligible).tolist() == [False, False, True, False]


def test_walking_priority_requires_an_observed_route(tmp_path):
    from tools.rl_train_blood_kanto import walking_distance

    # The nearest tile west of the exit has no recorded edge through the wall.
    # Other tiles have an observed path around it.
    obs = torch.zeros(9, 1, SENSES)
    obs[:, 0, :3] = (
        torch.tensor(
            [
                [3, 0, 0],
                [3, 0, 1],
                [3, 1, 1],
                [3, 2, 1],
                [3, 2, 0],
                [3, 2, 0],
                [3, 2, 0],
                [35, 6, 4],
                [35, 6, 3],
            ]
        )
        / 255
    )
    torch.save({"obs": obs}, tmp_path / "lineage-00000.pt")
    priority = walking_distance(tmp_path, 1, 35)
    s = obs[:, 0].clone()
    s[-1, :3] = torch.tensor([3, 1, 0]) / 255
    p = priority(s.numpy())
    assert p[-1] == 0 < p[0] < p[1] < p[4] < p[7]


def test_snapshot_audit_validates_ram_and_history():
    import numpy as np

    from tools.audit_blood_kanto import check_snapshots

    bank = dict(
        ram=torch.zeros((2, 16896), dtype=torch.uint8),
        history=torch.zeros((2, 128), dtype=torch.int32),
        senses=torch.zeros((2, SENSES)),
    )
    ids = np.array([1, -1])
    bank["ram"][0, 8192 + 0x1747 + 19] = 1
    bank["history"][0, 4] = 1 << 24
    bank["senses"][0, 51] = 1
    data = check_snapshots(bank, ids, bytes(8192))
    assert data["slots"] == 1
    assert data["flags_set_in_every_slot"] == data["changed_event_ids"] == [152]
    bank["history"][0, 4] = 0
    with pytest.raises(AssertionError):
        check_snapshots(bank, ids, bytes(8192))
    bank["history"][0, 4] = 1 << 23
    with pytest.raises(AssertionError):
        check_snapshots(bank, ids, bytes(8192))
    bank["history"][0, 4] = 1 << 24
    bank["ram"][0, 8192 + 0x1356] = 3
    with pytest.raises(AssertionError):
        check_snapshots(bank, ids, bytes(8192))


def test_cross_map_recovery_uses_prior_warps_and_refills(tmp_path):
    from tools.rl_train_blood_kanto import Resupply

    # The intermediate room and HP restoration are both observed in this
    # run. Outside the observed component no return connection is assumed.
    obs = torch.zeros(19, 1, SENSES)
    obs[:4, 0, 0] = 35 / 255
    obs[4:13, 0, 0] = 3 / 255
    obs[13:, 0, 0] = 64 / 255
    obs[:, 0, 54:56] = torch.tensor([12.0, 40.0])
    obs[:, 0, 72] = 22
    obs[-1, 0, [54, 76, 156]] = torch.tensor([40.0, 10.0, 1.0])
    torch.save({"obs": obs}, tmp_path / "lineage-00000.pt")
    cycle = Resupply(tmp_path, 1, 64)
    assert cycle.pp[22] == 10
    candidates = obs[[0, 0, 6, 14], 0].clone()
    candidates[0, 0] = 15 / 255
    cost = cycle.distance(candidates.numpy())
    assert cost[0] == 0 < cost[1] < cost[2] < cost[3]
    scores = cycle.score(candidates.numpy())
    assert scores[0] < scores[1] < scores[2] < scores[3]


def test_map_handoff_and_reverse_walks_are_only_ranking_signals(tmp_path):
    from tools.rl_train_blood_kanto import in_transition, walking_distance

    obs = torch.zeros(7, 2, SENSES)
    obs[:, 0, :3] = (
        torch.tensor(
            [
                [36, 4, 7],
                [36, 4, 7],
                [36, 4, 7],
                [36, 4, 7],
                [36, 4, 7],
                [36, 4, 7],
                [35, 4, 7],
            ]
        )
        / 255
    )
    obs[:, 1, :3] = (
        torch.tensor(
            [
                [36, 4, 7],
                [36, 5, 7],
                [36, 6, 7],
                [36, 6, 7],
                [36, 6, 7],
                [36, 6, 7],
                [36, 6, 7],
            ]
        )
        / 255
    )
    torch.save({"obs": obs}, tmp_path / "lineage-00000.pt")
    before = obs.clone()
    assert in_transition(obs.numpy()).tolist() == [True, False]
    direct = walking_distance(tmp_path, 1, 35)
    projected = walking_distance(tmp_path, 1, 35, reverse_walks=True)
    assert direct(obs[-1].numpy())[1] == 0
    assert projected(obs[-1].numpy())[1] > 0
    assert torch.equal(obs, before)
