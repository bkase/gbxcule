"""Archive integrity and recurrent input contract, independent of a ROM or GPU."""

from __future__ import annotations

import pytest
import torch

from gbxcule.rl.blood_kanto_env import FEATURES, SENSES, check_bank
from gbxcule.rl.blood_kanto_policy import Student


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
