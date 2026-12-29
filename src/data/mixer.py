"""Experience replay & curriculum data mixer.

Grounded in Ibrahim et al., "Simple and Scalable Strategies to Continually
Pre-train Large Language Models" (arXiv:2403.08763): mixing 10-25% replay data
into domain-specific streams prevents catastrophic forgetting.
"""

from __future__ import annotations

import random
from dataclasses import dataclass


@dataclass
class MixConfig:
    replay_ratio: float = 0.15
    tier_weights: dict[int, float] | None = None
    seed: int = 42


def mix_curriculum(
    tier_docs: dict[int, list[str]],
    replay_docs: list[str],
    total_samples: int,
    config: MixConfig | None = None,
) -> list[dict[str, object]]:
    """Sample a deterministic curriculum mixture with explicit replay ratio."""
    cfg = config or MixConfig()
    if not 0.0 <= cfg.replay_ratio < 1.0:
        raise ValueError("replay_ratio must be in [0.0, 1.0)")
    rng = random.Random(cfg.seed)

    available_tiers = {t: docs for t, docs in tier_docs.items() if docs}
    if not available_tiers:
        raise ValueError("tier_docs must contain at least one non-empty tier")

    weights = cfg.tier_weights or {t: 1.0 for t in available_tiers}
    tiers = sorted(available_tiers.keys())
    tier_w = [max(0.0, weights.get(t, 0.0)) for t in tiers]
    if sum(tier_w) == 0:
        raise ValueError("Sum of tier_weights must be > 0")

    effective_replay_ratio = cfg.replay_ratio if replay_docs else 0.0
    n_replay = round(total_samples * effective_replay_ratio)
    n_domain = total_samples - n_replay

    output: list[dict[str, object]] = []
    for _ in range(n_domain):
        tier = rng.choices(tiers, weights=tier_w, k=1)[0]
        text = rng.choice(available_tiers[tier])
        output.append({"source": f"tier_{tier}", "is_replay": False, "text": text})
    for _ in range(n_replay):
        text = rng.choice(replay_docs)
        output.append({"source": "replay", "is_replay": True, "text": text})

    rng.shuffle(output)
    return output
