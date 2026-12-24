"""Train one recurrent policy on a selected self-discovered lineage."""

from __future__ import annotations

import argparse
from pathlib import Path

import torch

from gbxcule.rl.blood_kanto_env import ROM_SHA, START_SHA, share_gpu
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
        h = x.new_zeros(1, 512)
        history = []
        for row in x.split(1):
            h = model.memory(row, h)
            history.append(h)
        batch = torch.cat((x, torch.cat(history)), 1)
    target = labels.long().cuda()
    for epoch in range(2400):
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
                print(epoch + 1, loss.item(), margin, flush=True)
                if margin > 1:
                    break
            if (epoch + 1) % 500 == 0:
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
