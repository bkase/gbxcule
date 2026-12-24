"""Train one recurrent policy on a selected self-discovered lineage."""

from __future__ import annotations

import argparse
from pathlib import Path

import torch

from gbxcule.rl.blood_cuda import kanto_memory
from gbxcule.rl.blood_kanto_env import ROM_SHA, START_SHA, cpu_phase, share_gpu
from gbxcule.rl.blood_kanto_policy import Student


def load(path):
    return torch.load(path, weights_only=True, map_location="cpu")


def lineage(path: Path, node: int):
    seed = load(path.parent / "seed.pt")
    assert seed["root"] == START_SHA and seed["rom"] == ROM_SHA
    n = seed["actions"].shape[1]
    observations = []
    actions = []
    ancestors = [node]
    while node > n:
        g, i = divmod(node - n - 1, 64)
        part = load(path / f"lineage-{g:05}.pt")
        assert part["ids"][i].item() == node
        obs = part["obs"][:, i]
        if observations:
            torch.testing.assert_close(obs[-1], observations[-1][0], rtol=0, atol=0)
        observations.append(obs)
        actions.append(part["actions"][:, i])
        parent = int(part["parents"][i].item())
        assert 0 < parent < node
        node = parent
        ancestors.append(node)
    assert 1 <= node <= n
    obs = seed["observations"][:, node - 1]
    if observations:
        torch.testing.assert_close(obs[-1], observations[-1][0], rtol=0, atol=0)
    observations.append(obs)
    actions.append(seed["actions"][:, node - 1])
    chain = torch.cat([x[:-1] for x in reversed(observations)] + [observations[0][-1:]])
    labels = torch.cat(actions[::-1])
    assert torch.equal(chain[:, 85], torch.arange(len(chain)))
    assert torch.equal(chain[1:, 16:24].argmax(-1), labels)
    return chain, labels, ancestors[::-1]


def distill(path: Path, node: int, output: Path):
    with cpu_phase():
        obs, labels, ancestors = lineage(path, node)
    print(
        "Validated lineage",
        len(ancestors),
        "branches",
        len(labels),
        "decisions",
        flush=True,
    )
    torch.manual_seed(1204)
    model = Student().cuda()
    opt = torch.optim.AdamW(model.readout.parameters(), lr=0.002, fused=True)
    with torch.no_grad():
        x = model.encode(obs[:-1].cuda())
        batch = torch.cat((x, kanto_memory(x, model.sign)), 1)
    target = labels.long().cuda()
    share_gpu()
    for epoch in range(6400):
        logits = model.readout(batch)
        loss = torch.nn.functional.cross_entropy(logits, target)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        if epoch % 25 == 24:
            with torch.no_grad():
                logits = model.readout(batch)
                correct = logits.gather(1, target[:, None])
                logits.scatter_(1, target[:, None], -torch.inf)
                margin = (correct[:, 0] - logits.max(1).values).min().item()
                error = loss.item()
                print(epoch + 1, error, margin, flush=True)
                # One hard example can destabilize a nearly fitted full
                # batch. Reduce the step size without relaxing the test.
                if error < 0.4:
                    lr = 0.0005 if error < 0.08 else 0.001
                    opt.param_groups[0]["lr"] = min(opt.param_groups[0]["lr"], lr)
                if margin > 1:
                    break
            share_gpu()
    else:
        raise RuntimeError("No greedy fit to elite path")
    torch.save(
        dict(
            model=model.state_dict(),
            root=START_SHA,
            rom=ROM_SHA,
            count=len(labels),
            node=node,
        ),
        output,
    )
    torch.save(
        dict(observations=obs, actions=labels, ancestors=ancestors),
        output.with_suffix(".lineage.pt"),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("node", type=int)
    parser.add_argument("--path", type=Path, default=Path("target/kanto/scout"))
    parser.add_argument("--output", type=Path, default=Path("target/kanto_policy.pt"))
    args = parser.parse_args()
    distill(args.path, args.node, args.output)
