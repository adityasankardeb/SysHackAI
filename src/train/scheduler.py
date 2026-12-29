"""Learning rate schedulers: WSD (MiniCPM, arXiv:2404.06395) and Cosine decay.

Pure Python so schedule curves can be verified without PyTorch.
"""

from __future__ import annotations

import math
from typing import Literal


def get_lr(
    step: int,
    total_steps: int,
    max_lr: float,
    min_lr: float | None = None,
    warmup_ratio: float = 0.05,
    decay_ratio: float = 0.15,
    schedule: Literal["wsd", "cosine"] = "wsd",
) -> float:
    """Compute LR for optimization step in [0, total_steps].

    WSD ("Warmup-Stable-Decay", MiniCPM / arXiv:2410.05192):
      1. Linear warmup: 0 -> max_lr
      2. Stable plateau: constant max_lr (any checkpoint can branch/anneal!)
      3. Rapid decay (1 - sqrt decay): max_lr -> min_lr over final decay_ratio
    """
    if total_steps <= 0:
        return max_lr
    floor = min_lr if min_lr is not None else max_lr * 0.1
    warmup_steps = max(1, int(total_steps * warmup_ratio))

    if step < warmup_steps:
        return max_lr * (step + 1) / warmup_steps

    if schedule == "cosine":
        progress = min(1.0, (step - warmup_steps) / max(1, total_steps - warmup_steps))
        return floor + 0.5 * (max_lr - floor) * (1.0 + math.cos(math.pi * progress))

    # WSD
    decay_steps = max(1, int(total_steps * decay_ratio))
    stable_end = max(warmup_steps, total_steps - decay_steps)
    if step < stable_end:
        return max_lr
    progress = min(1.0, (step - stable_end) / decay_steps)
    # 1 - sqrt cooldown per modern WSD empirical guidance
    factor = 1.0 - math.sqrt(progress)
    return floor + (max_lr - floor) * factor
