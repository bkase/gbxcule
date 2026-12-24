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
    bank["ram"][0, 8192 + 0x131D : 8192 + 0x1326] = torch.tensor(
        [3, 0x4A, 1, 0x4A, 1, 0x48, 0, 0x49, 1]
    )
    inventory = check_snapshots(bank, ids, bytes(8192))
    assert inventory["bags_with_item"] == {"0x4A": 1}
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


def test_long_axis_is_learned_from_visited_tiles(tmp_path):
    from tools.rl_train_blood_kanto import dispersal

    obs = torch.zeros(6, 1, SENSES)
    obs[1:, 0, :3] = torch.tensor([13, 1, 10]) / 255
    torch.save({"obs": obs}, tmp_path / "lineage-00000.pt")
    # A short side branch is farther by Manhattan distance. Orient the
    # exploration bonus using unique tiles, regardless of visitation count.
    visits = {
        (7 << 24) | (13 << 16) | (x << 8) | y: 1 + (x == 14) * 10000
        for x in range(15)
        for y in range(24)
    }
    samples = torch.zeros(4, SENSES)
    samples[:, :3] = (
        torch.tensor([[13, 14, 10], [13, 1, 22], [13, 1, 3], [17, 1, 22]]) / 255
    )
    plain = dispersal(tmp_path, 1)(samples.numpy())
    projected = dispersal(tmp_path, 1, visits)(samples.numpy())
    assert plain[0] > plain[1]
    assert projected[1] > projected[0] == projected[3] == 0 > projected[2]


def test_menu_novelty_ignores_navigation_and_is_consumed():
    import numpy as np

    from tools.rl_train_blood_kanto import MenuExploration, remaining_health

    samples = np.zeros((5, SENSES), np.float32)
    samples[:, 40] = 1
    samples[:, 54:56] = [40, 60]
    samples[1, :3] = [0.5, 0.25, 0.75]
    samples[2, 69] = 1
    samples[3, 48] = 1
    samples[4, [3, 60]] = [1, 15]
    before = samples.copy()
    menus = MenuExploration(samples[:1])
    initial = menus.score(samples)
    assert initial[2] == initial[3] > initial[0] == initial[1] > initial[4] == 0
    menus.observe(samples[2:3])
    assert menus.score(samples)[2] < initial[2]
    assert remaining_health(samples) == pytest.approx([2 / 3] * 4 + [0.25])
    assert np.array_equal(samples, before)


def test_hm_ranking_requires_a_known_item_in_the_bag():
    import numpy as np

    from tools.rl_train_blood_kanto import hm_progress

    w = np.zeros((6, 8192), np.uint8)
    w[:, 0x131D] = 5
    w[:, 0x1328] = 0xC4
    w[:, 0xF91] = 0xC4
    w[0, 0x10E0] = 15
    w[1:, 0x131D] = 6
    w[2:, 0xC36] = 3
    w[2:, 0xC26] = 2
    w[3:, 0xC2C] = 2
    w[4, 0x10E0] = 15
    w[5, 0x10E0] = 57
    before = w.copy()
    assert hm_progress(w).tolist() == [0, 0, 8, 21, 55, 21]
    assert np.array_equal(before, w)


def test_cut_context_depends_on_local_tiles_only():
    import numpy as np

    from tools.rl_train_blood_kanto import cut_progress

    w = np.zeros((7, 8192), np.uint8)
    w[:, 0xFC6] = [0, 0x3D, 0x50, 0x3D, 0x3D, 0x50, 0]
    w[3, 0x135E:0x1363] = 33
    w[4, 0x1367] = 6
    w[5, 0x1057] = 1
    w[6, 0xD4D] = 0x3D
    before = w.copy()
    assert cut_progress(w).tolist() == [0, 32, 0, 32, 0, 0, 65]
    assert np.array_equal(before, w)


def test_lock_priority_tracks_closing_and_reopening():
    import numpy as np

    from tools.rl_train_blood_kanto import lock_progress

    w = np.zeros((5, 8192), np.uint8)
    w[:, 0x1773] = [0, 2, 0, 2, 3]
    assert lock_progress(w).tolist() == [0, 32, 0, 32, 117]


def test_audit_distinguishes_trainer_hash_collisions_and_wild_wins():
    import numpy as np

    from tools.audit_blood_kanto import trainer_wins

    s = np.zeros((4, 2, SENSES))
    s[:, :, FEATURES.index("wins")] = [[39, 1], [40, 2], [40, 2], [41, 3]]
    s[:, :, FEATURES.index("trainers")] = [[38, 1], [39, 1], [39, 1], [39, 2]]
    s[:, :, FEATURES.index("battle_type")] = [[2, 1], [0, 0], [2, 2], [0, 0]]
    assert trainer_wins(s).tolist() == [2, 1]
    s[-1, 0, FEATURES.index("wins")] += 1
    with pytest.raises(AssertionError):
        trainer_wins(s)


def test_floor_novelty_carries_across_stages_and_separates_floors():
    import numpy as np

    from tools.rl_train_blood_kanto import floor_novelty, tiles

    samples = np.zeros((6, SENSES), np.float32)
    samples[:, :3] = (
        np.array(
            [[82, 0, 0], [82, 1, 1], [232, 0, 0], [82, 4, 4], [82, 255, 0], [82, 0, 0]]
        )
        / 255
    )
    samples[-1, 48] = 1
    keys = tiles(samples)
    visits = {keys[0]: 3, keys[2]: 2}
    priority = floor_novelty(visits)
    visits[keys[2]] += 1
    # No wrapping at map borders. A rare arrival isn't familiar terrain
    # until picked up by a later training segment.
    assert priority(samples).tolist() == [0, 2, 6, 6, 6, 0]
    assert floor_novelty(visits)(samples)[2] == 0


def test_tree_crossing_is_learned_per_map_from_local_observations():
    import numpy as np

    from tools.rl_train_blood_kanto import ObservedTrees

    seen = ObservedTrees()
    w = np.zeros((5, 8192), np.uint8)
    w[:, 0xD4D] = 0x3D  # Persistent prior marker gives no credit.
    w[:, 0x135E] = 6
    w[:, 0x1362] = 7
    w[:, 0x1361] = 4
    assert not seen(w).any()
    w[0, 0x109] = 12
    w[0, 0xFC6] = 0x3D
    before = w.copy()
    assert seen(w).tolist() == [14, 0, 0, 0, 0]
    assert np.array_equal(before, w)
    w[1:, 0x1362] += 1
    w[2, 0x1057] = 2
    w[3, 0x135E] = 7
    w[4, 0x1361] += 1
    assert seen(w).tolist() == [14, 24, 0, 0, 0]
    w[0, 0x1362] = 255
    assert seen(w)[0] == 0


def test_hideout_ranking_separates_key_drop_from_actual_inventory():
    import numpy as np

    from tools.rl_train_blood_kanto import hideout_progress

    w = np.zeros((7, 8192), np.uint8)
    # A stale bag slot and a zero quantity give no possession bonus.
    w[:, 0x131E] = 0x4A
    w[1:, 0x1747 + 0x6A0 // 8] = [64, 64, 64, 96, 224, 224]
    w[2:, 0x131D] = 1
    w[3:, 0x131F] = 1
    w[6, 0x131D] = 2
    w[6, 0x1320:0x1322] = [0x48, 1]
    before = w.copy()
    assert hideout_progress(w).tolist() == [0, 40, 40, 140, 165, 200, 300]
    assert np.array_equal(before, w)


def test_lift_uses_in_game_warp_destinations_and_ignores_cursor():
    import numpy as np

    from tools.rl_train_blood_kanto import lift_progress

    w = np.zeros((7, 8192), np.uint8)
    w[:, 0x135E] = 203
    w[:, 0x13AE] = 2
    w[:, 0x13B2] = w[:, 0x13B6] = 200
    w[1:3, 0xC5C:0xC62:2] = [199, 200, 202]
    w[2, 0xC26] = 2
    w[3:, 0x13B2] = 202
    w[4:, 0x13B6] = 202
    w[5, 0x13AE] = 3
    w[6, 0x135E] = 200
    regions = np.zeros(256)
    regions[203], regions[202] = 100, 200
    before = w.copy()
    assert lift_progress(w, regions).tolist() == [0, 8, 8, 0, 40, 0, 0]
    assert np.array_equal(before, w)


def test_frontier_branch_keeps_map_counts_and_metrics_on_one_lineage():
    import numpy as np

    from tools.audit_blood_kanto import frontier_branch

    bank = dict(
        ram=torch.zeros(3, 16384, dtype=torch.uint8), senses=torch.zeros(3, SENSES)
    )
    ids = np.array([3, 67, -1])
    parent = np.zeros(68, int)
    parent[3], parent[67] = 2, 3
    counts = np.zeros(68, int)
    counts[67] = 1
    roots = np.array([[40, 40], [1, 0]], np.uint8)
    segments = [np.array([[0], [2]]), np.array([[54], [54]])]
    s = bank["senses"]
    s[:, 85] = torch.tensor([3, 5, 0])
    s[:, 50] = torch.tensor([0, 1, 8])
    s[:, 51] = torch.tensor([55, 10, 0])
    bank["ram"][1, 8192 + 0x135E] = 54
    bank["ram"][1, 8192 + 0x1356] = 1
    out = frontier_branch(bank, ids, parent, counts, roots, segments)
    assert out["node"] == 67 and out["bootstrap"] == 2
    assert out["steps"] == 5 and out["transitions"] == 3
    assert out["maps"] == [0, 2, 40, 54]
    metrics = out["metrics"]
    assert isinstance(metrics, dict)
    assert metrics["events"] == 10 and out["trainer_victories"] == 1


def test_trainer_progress_excludes_wild_victories_and_parent_damage():
    import numpy as np

    from tools.rl_train_blood_kanto import trainer_progress

    s = np.zeros((5, 3, SENSES))
    s[0, :, 159] = 300
    s[1:3, :, 56] = [1, 2, 2]
    s[1:3, :, 159] = [10, 10, 5]
    s[3:, :, 81] = [1, 1, 0]
    s[3:, 2, 56] = 2
    assert trainer_progress(s).tolist() == [0, 37, 8.5]


def test_move_reserves_follow_observed_moves_across_slots_and_switches():
    import numpy as np

    from tools.rl_train_blood_kanto import move_reserves

    s = np.zeros((4, 160), np.float32)
    s[:, 72:76] = [
        [75, 45, 15, 22],
        [22, 75, 15, 45],
        [75, 45, 15, 22],
        [4, 99, 70, 57],
    ]
    s[:, 76:80] = [[2, 40, 30, 4], [4, 2, 0, 39], [0, 40, 30, 1], [15, 20, 15, 5]]
    weights = np.zeros(256)
    weights[[75, 22]] = [11, 3]
    before = s.copy()
    assert move_reserves(s, weights).tolist() == [34, 34, 3, 0]
    np.testing.assert_array_equal(s, before)


def test_tower_progress_separates_recovery_encounter_and_rescue():
    import numpy as np

    from tools.rl_train_blood_kanto import tower_progress

    w = np.zeros((8, 8192), np.uint8)
    w[:, 0x135E] = [145, 146, 146, 146, 147, 147, 148, 149]
    w[:4, 0x1188] = [25, 0, 25, 25]
    w[3:5, 0x1057] = 1
    w[3:5, 0xFE5] = 0x91
    w[5:, 0x1747 + 271 // 8] = 128
    w[6, 0x1747 + 279 // 8] = 128
    w[7, 0x1747 + 1231 // 8] = 128
    before = w.copy()
    assert tower_progress(w).tolist() == pytest.approx(
        [0, 0, 4 * np.log(26), 4 * np.log(26), 25, 65, 165, 165]
    )
    assert np.array_equal(w, before)


def test_revisit_cutoff_follows_node_ids_and_survives_resume():
    from tools.rl_train_blood_kanto import eligible_slots

    bank = dict(ids=torch.tensor([513, 576, 577, -1]), gen=2)
    selected = eligible_slots(bank, 1)
    assert selected.tolist() == [True, True, False, False]
    bank["eligible"] = torch.from_numpy(selected)
    assert eligible_slots(bank).tolist() == selected.tolist()
    with pytest.raises(ValueError, match="No retained"):
        eligible_slots(bank, 0)
    with pytest.raises(ValueError, match="Invalid"):
        eligible_slots(bank, 3)


def test_flute_progress_uses_adjacent_live_sprites_and_occupied_bag_slots():
    import numpy as np

    from tools.rl_train_blood_kanto import flute_progress

    w = np.zeros((10, 8192), np.uint8)
    w[:, 0x135E] = 23
    w[:, 0x1361] = 9
    w[:, 0x1362] = 12
    w[:, 0x214:0x216] = [13, 17]
    w[:, 0x110] = 67
    w[1:, 0x14E1] = 1
    w[1, 0x215] = 18
    w[:, 0x1324:0x1326] = [0x49, 1]
    w[3:, 0x131D] = 4
    w[3:, 0xF8B:0xF8D] = [0x1D, 0xD3]
    w[3:, 0x112A] = 4
    w[3:, 0xC28] = 2
    w[4:, 0xC36] = 2
    w[4:, 0xC26] = 1
    w[5:, 0xC2C] = 1
    w[5:, 0xF91] = 0x49
    w[6, 0x1325] = 0
    w[7, 0x1747 + 1166 // 8] = 64
    w[8, 0x135E] = 27
    w[8, 0x1747 + 1224 // 8] = 1
    w[9, 0x1747 + 1166 // 8] = 128
    before = w.copy()
    assert flute_progress(w).tolist() == [0, 0, 0, 50, 56, 61, 0, 65, 65, 0]
    assert np.array_equal(w, before)
    w[7:, 0x1057] = 1
    w[7:, 0xFE5] = 0x84
    assert flute_progress(w)[-3:].tolist() == [78, 78, 0]


def test_branch_timeline_uses_knockouts_and_an_unhashed_trainer_win():
    import numpy as np

    from tools.audit_blood_kanto import branch_timeline

    s = np.zeros((11, SENSES), np.float32)
    s[:, 85] = np.arange(len(s))
    s[:, 0] = 157 / 255
    s[1:7, 56] = 2
    s[1:7, 150] = 38
    s[1:7, 143] = 55
    s[1:7, 59] = 37
    s[1:7, 57] = [82, 0, 0, 82, 0, 0]
    s[2:, 86] = 1
    s[5:, 86] = 2
    s[7:, 81] = 1
    s[9:, 49] = 16
    s[3:, 116] = 1
    record = branch_timeline(s)
    assert record["milestones"] == {"flute": 3}
    assert record["badges"] == [
        dict(
            step=9,
            mask=16,
            map=157,
            trainer=38,
            victory=7,
            knockouts=[
                dict(step=2, species=55, level=37),
                dict(step=5, species=55, level=37),
            ],
        )
    ]
    s[1:7, 56] = 1
    with pytest.raises(AssertionError):
        branch_timeline(s)
    s[1:7, 56] = 2
    s[-1, 49] = 0
    with pytest.raises(AssertionError):
        branch_timeline(s)


def test_catch_progress_requires_a_live_wild_opponent_or_valid_party_slot():
    import numpy as np

    from tools.rl_train_blood_kanto import catch_progress

    w = np.zeros((7, 8192), np.uint8)
    w[:, 0xFE5] = 2
    w[:4, 0x1057] = [0, 2, 1, 1]
    w[:3, 0xFE7] = 30
    w[:, 0x1163] = 1
    w[4:, 0x1165] = 2
    w[4:, 0x116B + 44] = [2, 0, 2]
    w[5:, 0x1163] = 2
    before = w.copy()
    assert catch_progress(w, 2).tolist() == [0, 0, 40, 0, 0, 0, 160]
    assert not catch_progress(w, 3).any()
    assert np.array_equal(before, w)


def test_new_hm_requires_inventory_and_ignores_skills_known_by_any_member():
    import numpy as np

    from tools.rl_train_blood_kanto import new_hm_progress

    w = np.zeros((9, 8192), np.uint8)
    w[:, 0x131D] = 6
    w[:, 0x1328] = 0xC6
    w[1:, 0x1329] = 1
    w[:, 0x1163] = 1
    w[:, 0x1173 + 44] = 57
    w[:, 0xF8B:0xF8D] = [0x1D, 0xD3]
    w[:, 0x112A] = 6
    w[:, 0xC28] = 2
    w[2:, 0xC36] = 3
    w[2:, 0xC26] = 2
    w[3:, 0xC2C] = 2
    w[3:, 0xF91] = 0xC6
    w[4:, 0x10E0] = 57
    w[5:, 0x1163] = 2
    w[6:, 0x1328] = 0xC7
    w[7:, 0x10E0] = 70
    w[8, 0x1057] = 2
    before = w.copy()
    assert new_hm_progress(w).tolist() == [0, 24, 34, 39, 48, 0, 34, 48, 0]
    assert np.array_equal(before, w)


def test_teaching_requires_the_machine_menu_or_a_live_move_on_the_lead():
    import numpy as np

    from tools.rl_train_blood_kanto import tm_progress

    w = np.zeros((7, 8192), np.uint8)
    w[:, 0x131D:0x1320] = [1, 221, 1]
    w[:, 0x10E0] = 72
    w[1:5, 0x107D] = 3
    w[1, 0x131F] = 0
    w[2, 0x1057] = 2
    w[3, 0xF92] = 1
    w[5:, 0x131D] = 0
    w[5:, 0x1176] = 72
    w[6, 0x1163] = 1
    before = w.copy()
    assert tm_progress(w, 21, 72).tolist() == [0, 0, 0, 48, 54, 0, 120]
    np.testing.assert_array_equal(w, before)


def test_saffron_permission_requires_drink_or_guard_flag():
    import numpy as np

    from tools.rl_train_blood_kanto import saffron_access

    w = np.zeros((8, 8192), np.uint8)
    w[:, 0x131D] = 1
    w[:, 0x131E] = [0x3B, 0x3C, 0x3D, 0x3E, 0x3F, 0x3C, 0x3D, 0]
    w[:6, 0x131F] = 1
    w[5, 0x131D] = 0
    w[7, 0x1728] = 0x40
    v = saffron_access(w)
    assert v[1] == v[2] == v[3] < v[7]
    assert (v[[0, 4, 5, 6]] == 0).all() and v[1] > 0


def test_exit_bonus_uses_only_current_warps_and_priorities():
    import numpy as np

    from tools.rl_train_blood_kanto import door_progress

    regions = np.zeros(256)
    regions[[122, 127, 136, 255]] = [1, 2, 3, 4]
    w = np.zeros((6, 8192), np.uint8)
    w[:, 0x135E] = 127
    w[:, 0x13AE] = 1
    w[:, 0x13AF:0x13B3] = [8, 1, 0, 136]
    w[:, 0x1361:0x1363] = [6, 1]
    w[1, 0x1361] = 9
    w[2, 0x13B2] = 122
    w[3, 0x13B2] = 255
    w[4, 0x13AE] = 0
    w[5, 0x13AE] = 2
    w[5, 0x13B3:0x13B7] = [6, 1, 0, 136]
    before = w.copy()
    v = door_progress(w, regions)
    assert 0 < v[0] < v[1] < v[5]
    assert (v[2:5] == 0).all()
    np.testing.assert_array_equal(w, before)


def test_item_ball_requires_live_sprite_or_inventory_slot():
    import numpy as np

    from tools.rl_train_blood_kanto import pickup_progress

    w = np.zeros((7, 8192), np.uint8)
    w[:, 0x14E1] = 1
    w[:, 0x110] = 61
    w[:, 0x1504] = 48
    w[:, 0x214:0x216] = [9, 14]
    w[:, 0x1361:0x1363] = [5, 9]
    w[1, 0x1361] = 10
    w[2, 0x14E1] = 0
    w[3, 0x110] = 24
    w[4, 0x1504] = 43
    w[5:, 0x131E:0x1320] = [48, 1]
    w[6, 0x131D] = 1
    before = w.copy()
    v = pickup_progress(w, 48)
    assert 0 < v[1] < v[0] == v[5] < v[6]
    assert (v[2:5] == 0).all()
    np.testing.assert_array_equal(w, before)


def test_silph_objective_keeps_doors_and_victories_distinct():
    import numpy as np

    from tools.rl_train_blood_kanto import silph_progress

    w = np.zeros((6, 8192), np.uint8)
    for row, event in enumerate([1800, 1801, 1856, 1928, 1935], 1):
        w[row:, 0x1747 + event // 8] |= 1 << (event % 8)
    scores = silph_progress(w)
    assert scores[0] == 0
    assert (np.diff(scores) > 0).all()


@pytest.mark.parametrize(
    ("skill", "move", "flag", "bit", "field"),
    [("surf", 57, 0x1700, 2, 3), ("strength", 70, 0x1728, 1, 5)],
)
def test_field_credit_requires_a_learned_move_and_its_badge(
    skill, move, flag, bit, field
):
    import numpy as np

    from tools.rl_train_blood_kanto import field_progress

    w = np.zeros((7, 8192), np.uint8)
    w[:, 0x1356] = 16 if skill == "surf" else 8
    w[:, 0x1163] = 2
    w[:, 0x1173 + 44 + 3] = move
    w[:, 0x1367] = 0 if skill == "surf" else 17
    w[:, 0xFC6] = 0x14
    w[:, 0xD3D] = field
    w[1:, 0xD41] = 1
    w[2:5, flag] = bit
    w[3, 0x1356] = 0
    w[4, 0x1163] = 1
    w[5, 0xD41] = 255
    w[6, 0x1057] = 2
    v = field_progress(w, skill)
    assert 0 < v[0] == v[5] < v[1] < v[2]
    assert v[3] == v[4] == v[6] == 0


def test_evolution_priority_expires_on_cancellation():
    import numpy as np

    from tools.rl_train_blood_kanto import evolution_progress

    w = np.zeros((6, 8192), np.uint8)
    w[:, 0x116B] = 9
    w[:, 0xCD3] = w[:, 0x1121] = 1
    w[:4, 0x1057] = 2
    w[0, 0xFE7] = 70
    w[1, 0xCD3] = 0
    w[2, 0x1121] = 0
    w[5, 0x116B] = 154
    credit = evolution_progress(w)
    assert (credit[:3] == 0).all()
    assert 0 == credit[4] < credit[3] < credit[5]


def test_gym_credit_tracks_only_a_present_leader_or_completed_badge():
    import numpy as np

    from tools.rl_train_blood_kanto import leader_progress

    w = np.zeros((8, 8192), np.uint8)
    w[:, 0x135E] = 166
    w[:, 0x14E1] = 1
    w[:, 0x1504] = 200 + 39
    w[:, 0x214:0x216] = [12, 12]
    w[:, 0x1361:0x1363] = [8, 7]
    w[1, 0x1362] = 6
    w[2, 0x1362] = 4
    w[3, 0x14E1] = 0
    w[4, 0x1504] = 200 + 38
    w[5, 0x135E] = 165
    w[6, 0x1057] = 2
    w[6, 0x1031] = 39
    w[7, 0x1356] = 64
    before = w.copy()
    v = leader_progress(w)
    assert (v[2:6] == 0).all()
    assert 0 < v[1] < v[0] < v[6] < v[7]
    np.testing.assert_array_equal(w, before)


def test_gate_dialogue_and_lift_selection_can_span_generations():
    import numpy as np

    from tools.rl_train_blood_kanto import door_progress, saffron_access

    w = np.zeros((4, 8192), np.uint8)
    w[:, 0x135E] = [76, 236, 127, 123]
    w[1, 0xC5C:0xC62:2] = [181, 207, 208]
    w[2:, 0xC5C:0xC62:2] = [122, 123, 124]
    assert saffron_access(w).tolist() == [105, 0, 0, 0]
    assert door_progress(w, np.zeros(256)).tolist() == [0, 7, 7, 0]


def test_live_map_changes_affect_only_the_matching_outside_door_and_switch():
    import numpy as np

    from tools.rl_train_blood_kanto import door_progress, statue_progress

    regions = np.zeros(256)
    regions[8] = 100
    w = np.zeros((4, 8192), np.uint8)
    w[:, 0x135E] = 165
    w[:, 0x13AE] = 1
    w[:, 0x13B2] = 255
    w[:, 0x1365] = [8, 10, 255, 0]
    w[:, 0x1367] = 22
    w[:, 0xFC6] = 0x3D
    w[1, 0x1367] = 0
    w[2, 0x1057] = 1
    w[3, 0xFC6] = 1
    before = w.copy()
    assert door_progress(w, regions).tolist() == [20, 0, 0, 0]
    assert statue_progress(w).tolist() == [21, 0, 0, 0]
    np.testing.assert_array_equal(w, before)


def test_boulder_score_requires_space_for_the_push_and_respects_walls():
    import numpy as np

    from gbxcule.rl.blood_kanto_terrain import terrain_distances

    floor = np.ones((5, 8), dtype=bool)
    floor[:, 5] = False
    targets = np.zeros_like(floor)
    targets[2, 3] = True
    distance = terrain_distances(floor, targets, pushing=True)
    assert distance[2, 3] == 0
    assert distance[2, 2] == 1
    assert distance[1, 1] == 3
    assert np.isinf(distance[:, 0]).all()
    assert np.isinf(distance[:, 4:]).all()
    # A player could stand against a wall and walk left, but a boulder
    # next to that wall cannot be pushed away from it.
    floor[2, 2] = False
    blocked = terrain_distances(floor, targets, pushing=True)
    assert np.isinf(blocked[2, 2]) and blocked[2, 1] > distance[2, 1]


def test_rival_approach_needs_both_the_local_encounter_and_waiting_flag():
    import numpy as np

    from tools.rl_train_blood_kanto import rival_progress

    w = np.zeros((4, 8192), np.uint8)
    w[:, 0x135E] = [33, 33, 33, 34]
    w[:, 0x160A] = [0, 4, 4, 4]
    w[:, 0x1747 + 1319 // 8] = [128, 128, 64, 128]
    assert rival_progress(w).tolist() == [0, 26, 0, 0]


def test_cave_bonus_reads_only_active_and_present_boulders(tmp_path, monkeypatch):
    import numpy as np

    from gbxcule.rl.blood_kanto_terrain import CaveBoulders

    monkeypatch.chdir(tmp_path)
    rom = bytearray(0x70000)
    rom[0x17AC:0x17AF] = bytes([5, 0x2D, 255])
    rom[0x6D0C0:0x6D0E0] = bytes([5] * 32)
    rom[0x6D0D4] = 0x2D
    (tmp_path / "red.gb").write_bytes(rom)
    w = np.zeros((7, 8192), np.uint8)
    w[:, 0x135E] = 108
    w[:, 0x1367:0x136A] = [17, 3, 4]
    w[:, 0x6E8 + 4 * 10 + 5] = 1
    w[:, 0x1728] = 1
    w[:, 0x14E1] = 1
    w[:, 0x110] = 63
    w[:, 0x214:0x216] = [6, 6]
    w[1, 0x215] = 7
    w[2, 0x215] = 4
    w[3, 0x1728] = 64
    w[4, 0x14E1] = 0
    w[5, 0x1057] = 2
    w[6, 0x135E] = 197
    before = w.copy()
    scores = CaveBoulders()(w)
    assert 0 < scores[0] < scores[1]
    assert (scores[2:] == 0).all()
    np.testing.assert_array_equal(w, before)


def test_outdoor_distance_respects_one_way_ledges():
    import numpy as np

    from gbxcule.rl.blood_kanto_terrain import terrain_distances

    floor = np.array([[1], [0], [1], [1]], dtype=bool)
    goal = np.array([[0], [0], [0], [1]], dtype=bool)
    ledges = ~floor
    downhill = terrain_distances(floor, goal, ledges=ledges)
    uphill = terrain_distances(floor, goal[::-1], ledges=ledges)
    assert downhill[0, 0] == 2 and np.isinf(uphill[3, 0])


def test_medicine_score_checks_live_stacks_and_restored_health():
    import numpy as np

    from tools.rl_train_blood_kanto import medicine_progress

    w = np.zeros((7, 8192), np.uint8)
    w[:, 0x131D] = 1
    w[:, 0x131E] = 16
    w[:, 0x131F] = [0, 1, 9, 9, 9, 9, 9]
    w[3, 0x131D] = 0
    w[4, 0x131D] = 20
    w[4, 0x131E] = 17
    w[:, 0x118E] = 200
    w[5:, 0x116D] = 200
    w[6, 0x116F] = 0x40
    before = w.copy()
    supply = medicine_progress(w, "buy")
    assert supply[4] < supply[0] == supply[3] < supply[1] < supply[2]
    heal = medicine_progress(w, "heal")
    assert heal[2] == heal[6] < heal[5]
    np.testing.assert_array_equal(w, before)


@pytest.mark.parametrize("flag", [2297, 2302])
def test_league_proof_checks_duplicate_dragonair_and_requires_all_wins(
    monkeypatch, flag
):
    from pathlib import Path

    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "tools"))
    from tools.render_blood_kanto import verify_league

    rows: list[dict[str, object]] = [dict(step=0, battle=0, wins=0, kos=0, hof=0)]
    for species, level in [(22, 58), (89, 56), (89, 56), (171, 60), (66, 62)]:
        rows.append(
            dict(
                step=len(rows),
                wins=0,
                kos=len(rows),
                battle=2,
                trainer=47,
                enemy_species=species,
                enemy_level=level,
                new_event_ids=[],
            )
        )
    rows.append(dict(step=6, map_id=113, wins=1, hof=0, new_event_ids=[flag]))
    verify_league(rows, {flag: 6})
    with pytest.raises(AssertionError):
        verify_league(rows, {flag: 6, 2305: 5})
    rows[3]["enemy_level"] = 55
    with pytest.raises(AssertionError):
        verify_league(rows, {flag: 6})
    rows[3]["enemy_level"] = 56
    rows.append(dict(step=7, hof=1, map_id=118, mask=255))
    with pytest.raises(AssertionError):
        verify_league(rows, {flag: 6})


def test_post_play_proof_reads_the_matching_slot_only(tmp_path, monkeypatch):
    import hashlib
    from pathlib import Path

    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "tools"))
    from tools.verify_blood_kanto import retained_wram

    assert retained_wram(tmp_path, 16) is None
    ram = torch.zeros(2, 24576, dtype=torch.uint8)
    ram[1].fill_(123)
    ram[1, 8192:16384].fill_(42)
    torch.save(
        dict(ids=torch.tensor([17, 16]), bank=dict(ram=ram)),
        tmp_path / "frontier.pt",
    )
    assert retained_wram(tmp_path, 16) == hashlib.sha256(bytes([42]) * 8192).hexdigest()
    assert retained_wram(tmp_path, 15) is None
