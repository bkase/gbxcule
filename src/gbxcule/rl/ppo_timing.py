"""Optional CUDA-event profiling for the Warp and Blood PPO trainers."""

from collections import defaultdict

import torch


class Timings:
    """CUDA event pairs, including external event nodes during graph replay."""

    def __init__(self):
        self.start = torch.cuda.Event(enable_timing=True)
        self.events: list[tuple[str, torch.cuda.Event]] = []
        self.end = torch.cuda.Event(enable_timing=True)

    def __call__(self, stage: str):
        event = torch.cuda.Event(enable_timing=True, external=True)
        event.record()
        self.events.append((stage, event))

    def result(self) -> dict[str, float]:
        prev = self.start
        stages = defaultdict(float)
        for label, event in self.events:
            stages[label] += prev.elapsed_time(event)
            prev = event
        stages["ppo"] += prev.elapsed_time(self.end)
        return {k: round(v, 3) for k, v in stages.items()}
