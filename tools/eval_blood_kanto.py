"""Greedy, continuous neural play. The archive is never loaded during play."""

from __future__ import annotations

import argparse
import base64
import hashlib
import json
import zlib
from pathlib import Path

import numpy as np
import torch

from gbxcule.core.action_codec import POKERED_PUFFER_V1_ID, get_action_codec
from gbxcule.rl.blood_kanto_env import (
    ROM_SHA,
    START_SHA,
    STORY,
    KantoEnv,
    cpu_phase,
    share_gpu,
)
from gbxcule.rl.blood_kanto_policy import Student

ACTIONS = get_action_codec(POKERED_PUFFER_V1_ID).action_names


@torch.no_grad()
def play(checkpoint: Path, record: int, extra: int = 0):
    state = torch.load(checkpoint, map_location="cpu", weights_only=True)
    assert state["root"] == START_SHA and state["rom"] == ROM_SHA
    count = state["count"] + extra
    model = Student()
    model.load_state_dict(state["model"])
    model.cuda().eval()
    env = KantoEnv(1)
    h = torch.zeros(1, 512, device="cuda")
    actions = torch.empty(count, device="cuda", dtype=torch.uint8)
    obs = env.senses.new_empty((count + 1, 160))
    ram = env.wram.new_empty((count + 1, 8192))
    frames = env.wram.new_empty((count * record + 1, 144, 160)) if record else None
    if frames is not None:
        frames[0].copy_(env.base.start_recording())
    obs[0].copy_(env.senses[0])
    ram[0].copy_(env.wram[0])
    prior = torch.cuda.get_sync_debug_mode()
    torch.cuda.set_sync_debug_mode("error")
    for t in range(count):
        logits, h = model(env.senses, h)
        a = logits.argmax(1).byte()
        batch = (
            frames[1 + t * record : 1 + (t + 1) * record]
            if frames is not None
            else None
        )
        env.step(a, record=batch)
        obs[t + 1].copy_(env.senses[0])
        ram[t + 1].copy_(env.wram[0])
        actions[t].copy_(a[0])
        if t % 96 == 95 or t + 1 == count:
            torch.cuda.set_sync_debug_mode("default")
            row = obs[t + 1].cpu()
            print(
                t + 1,
                "map",
                round(float(row[0]) * 255),
                "events/wins/badges/level",
                row[[51, 81, 50, 157]].int().tolist(),
                flush=True,
            )
            if env.live.trapped.item():
                raise RuntimeError("Emulator trapped")
            share_gpu()
            torch.cuda.set_sync_debug_mode("error")
    torch.cuda.set_sync_debug_mode(prior)
    return (
        ram.cpu().numpy(),
        obs.cpu(),
        actions.cpu(),
        frames.cpu().numpy() if frames is not None else None,
    )


def audit(ram, obs, actions):
    steps = []
    initial = seen = trainer_victories = 0
    prev = bytes(8192)
    for t, (memory, s) in enumerate(zip(ram, obs.numpy(), strict=True)):
        w = memory.tobytes()
        flags = int.from_bytes(w[0x1747:0x1887], "little")
        if not t:
            initial = flags
        new_bits = (flags ^ initial) & ~seen
        seen |= new_bits
        count = w[0x131D]
        bag = list(w[0x131E : 0x131E + min(count, 20) * 2 : 2])
        badges = w[0x1356]
        lead = w[0x118C]
        xy = [w[0x1362], w[0x1361]]
        m = w[0x135E]
        hp = int.from_bytes(w[0x116C:0x116E], "big")
        maximum = int.from_bytes(w[0x118D:0x118F], "big")
        assert np.rint(s[:3] * 255).astype(int).tolist() == [m, *xy]
        assert s[[49, 50, 51, 56, 85, 141, 144, 145, 157]].tolist() == [
            badges,
            badges.bit_count(),
            seen.bit_count(),
            w[0x1057],
            t,
            w[0x15A2],
            hp,
            maximum,
            lead,
        ]
        assert bool(s[8]) == (0x46 in bag) and bool(s[9]) == bool(w[0x174E] & 1)
        # The environment's trainer credit is hashed. Separately tally
        # actual victories by the preceding battle type, without hashing.
        if t and int(s[81]) > steps[-1]["wins"] and steps[-1]["battle"] == 2:
            trainer_victories += 1
        # Reversible XOR delta, one full 8 KiB WRAM image per decision.
        delta = (memory ^ np.frombuffer(prev, dtype=np.uint8)).tobytes()
        prev = w
        steps.append(
            dict(
                step=t,
                map_id=m,
                x=xy[0],
                y=xy[1],
                badges=badges.bit_count(),
                mask=badges,
                d74e=w[0x174E],
                tileset=w[0x1367],
                front_tile=w[0xFC6],
                cut_tile=w[0xD4D],
                gym_locks=w[0x1773] & 3,
                bag=bag,
                quantities=list(w[0x131F : 0x131F + 2 * len(bag) : 2]),
                party=w[0x1163],
                surfing=w[0x1700] == 2,
                strength=bool(w[0x1728] & 1),
                guard_pass=bool(w[0x1728] & 64),
                active_species=w[0x1014],
                species=w[0x116B],
                level=lead,
                hp=hp,
                max_hp=maximum,
                moves=list(w[0x1173:0x1177]),
                pp=list(w[0x1188:0x118C]),
                status=w[0x116F],
                exp=int.from_bytes(w[0x1179:0x117C], "big"),
                battle=w[0x1057],
                trainer=w[0x1031],
                trainer_id=w[0x105D],
                enemy_species=w[0xFE5],
                enemy_level=w[0xFF3],
                enemy_hp=int.from_bytes(w[0xFE6:0xFE8], "big"),
                enemy_max=int.from_bytes(w[0xFF4:0xFF6], "big"),
                active_hp=int.from_bytes(w[0x1015:0x1017], "big"),
                active_max=int.from_bytes(w[0x1023:0x1025], "big"),
                active_level=w[0x1022],
                active_moves=list(w[0x101C:0x1020]),
                active_pp=list(w[0x102D:0x1031]),
                stage=int(s[48]),
                milestones=[k for j, k in enumerate(STORY) if s[j + 113]],
                event_bits=seen.bit_count(),
                new_event_ids=[
                    i for i in range(new_bits.bit_length()) if new_bits >> i & 1
                ],
                wins=int(s[81]),
                trainers=int(s[82]),
                trainer_victories=trainer_victories,
                kos=int(s[86]),
                faints=int(s[87]),
                heals=int(s[83]),
                hof=w[0x15A2],
                action=ACTIONS[int(actions[t - 1])] if t else None,
                episode_return=round(float(s[84]), 4),
                wram_sha256=hashlib.sha256(w).hexdigest(),
                wram_xor_zlib=base64.b64encode(zlib.compress(delta, 1)).decode(),
            )
        )
    assert (
        steps[0]["map_id"],
        steps[0]["badges"],
        steps[0]["d74e"],
        steps[0]["level"],
    ) == (40, 0, 0, 5)
    return steps


def evaluate(args):
    ram, obs, actions, frames = play(args.checkpoint, args.record, args.extra)
    with cpu_phase():
        write_results(args, ram, obs, actions, frames)


def write_results(args, ram, obs, actions, frames):
    # Optional training provenance is accessed only after the last decision.
    comparison = None
    if args.audit:
        lineage = torch.load(
            args.checkpoint.with_suffix(".lineage.pt"),
            map_location="cpu",
            weights_only=True,
        )
        n = len(lineage["actions"])
        comparison = dict(
            ancestors=lineage["ancestors"],
            exact_actions=torch.equal(actions[:n], lineage["actions"]),
            exact_observations=torch.equal(obs[: n + 1], lineage["observations"]),
        )
    steps = audit(ram, obs, actions)
    transitions = [
        {
            k: s[k]
            for k in (
                "step",
                "map_id",
                "x",
                "y",
                "level",
                "badges",
                "stage",
                "event_bits",
                "new_event_ids",
            )
        }
        for i, s in enumerate(steps)
        if not i
        or any(
            s[k] != steps[i - 1][k]
            for k in ("map_id", "mask", "stage", "level", "event_bits")
        )
    ]
    result = dict(
        checkpoint_sha256=hashlib.sha256(args.checkpoint.read_bytes()).hexdigest(),
        training_node=torch.load(
            args.checkpoint, map_location="cpu", weights_only=True
        )["node"],
        start_sha256=START_SHA,
        rom_sha256=ROM_SHA,
        policy="greedy",
        steps=len(actions),
        samples_per_decision=args.record,
        comparison=comparison,
        transitions=transitions,
        final={k: v for k, v in steps[-1].items() if k != "wram_xor_zlib"},
    )
    print(json.dumps(result["final"]))
    if comparison:
        print(
            "lineage match",
            comparison["exact_actions"],
            comparison["exact_observations"],
        )
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    args.output.with_suffix(".trace.json").write_text(
        json.dumps(dict(**result, trace=steps)) + "\n"
    )
    if frames is not None:
        np.save(args.output.with_suffix(".frames.npy"), frames)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--checkpoint", type=Path, default=Path("target/kanto_policy.pt")
    )
    parser.add_argument("--output", type=Path, default=Path("target/kanto_eval.json"))
    parser.add_argument(
        "--record", type=int, choices=(0, 1, 2, 3, 4, 6, 8, 12, 24), default=0
    )
    parser.add_argument("--audit", action="store_true")
    parser.add_argument("--extra", type=int, default=0)
    evaluate(parser.parse_args())
