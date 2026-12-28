"""Test unseen takeover timings without changing any cartridge setting."""

import json
import random
from concurrent.futures import ProcessPoolExecutor

from gbxcule.rl.haunted_sm83 import SABOTAGES
from gbxcule.rl.haunted_verify import boot

from .verify import LIMIT, ROM, ROOT, TAKEOVERS, Progress, play


def trial(seed: int):
    rng = random.Random(seed)
    # Translate each contiguous burst as a unit to preserve its duration
    # and button sequence. Generate every button before starting the game.
    keys = bytearray(100_000)
    offsets = []
    end = -1
    for start, key, duration in TAKEOVERS["pyboy"]:
        if start != end:
            offsets.append(rng.randint(-12, 12))
        end = start + duration
        keys[start + offsets[-1] : end + offsets[-1]] = bytes([key]) * duration
    game = boot(ROM.read_bytes(), "ff")
    progress = Progress()
    try:
        for f, _ in play(game, bytes(keys)):
            if progress.update(f, game.memory[0xD057:0xD74F]):
                break
        return dict(
            seed=seed,
            offsets=offsets,
            bursts=game.memory[4, SABOTAGES],
            rival_level=progress.level,
            milestones=progress.milestones,
            map=progress.last_map,
            wild=progress.wild,
        )
    finally:
        game.stop(save=False)


def main():
    with ProcessPoolExecutor(6) as pool:
        rows = list(pool.map(trial, range(32)))
    delivered = [r for r in rows if "delivered" in r["milestones"]]
    report = dict(
        trials=len(rows),
        delivered=len(delivered),
        by_38000=sum(r["milestones"]["delivered"] < LIMIT for r in delivered),
        rival_win_and_delivery=sum(r["rival_level"] >= 6 for r in delivered),
        rows=rows,
    )
    (ROOT / "stress.json").write_text(json.dumps(report, indent=2) + "\n")
    print(
        len(delivered),
        "deliveries,",
        report["rival_win_and_delivery"],
        "with rival win",
    )


if __name__ == "__main__":
    main()
