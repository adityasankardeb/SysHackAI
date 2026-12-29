"""GRPO, Dr. GRPO, and DAPO math & objective functions.

Primary sources:
- DeepSeekMath / GRPO (Shao et al., arXiv:2402.03300): group advantage + unbiased KL estimator
- Dr. GRPO (Liu et al., arXiv:2503.20783): remove std-dev normalization & length bias
- DAPO (arXiv:2503.14476): dynamic sampling (drop sigma=0 groups) & clip-higher asymmetric clipping

Implemented in pure NumPy so every equation is independently verified by unit tests.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import numpy as np


@dataclass
class GRPOConfig:
    variant: Literal["grpo", "dr_grpo", "dapo"] = "dapo"
    eps_low: float = 0.20
    eps_high: float = 0.28  # DAPO clip-higher asymmetric upper bound
    beta_kl: float = 0.04
    max_completion_len: int = 512  # Constant denominator for Dr. GRPO / DAPO length-unbiased loss
    eps_std: float = 1e-8


def compute_group_advantages(rewards: np.ndarray, cfg: GRPOConfig) -> np.ndarray | None:
    """Compute per-completion advantages for a single prompt's group of G rewards.

    Returns None when dynamic sampling (DAPO) discards a zero-variance group (sigma == 0).
    """
    r = np.asarray(rewards, dtype=np.float64)
    if r.ndim != 1 or r.size == 0:
        raise ValueError("rewards must be a non-empty 1D array")
    mean = float(np.mean(r))
    std = float(np.std(r))

    if cfg.variant == "dapo" and std < cfg.eps_std:
        # DAPO dynamic sampling: zero-variance groups contribute zero policy gradient
        return None

    if cfg.variant == "grpo":
        return (r - mean) / (std + cfg.eps_std)

    # Dr. GRPO / DAPO: unbiased centered advantage without std distortion
    return r - mean


def schulman_kl_estimator(logp_policy: np.ndarray, logp_ref: np.ndarray) -> np.ndarray:
    """Unbiased, non-negative KL estimator from DeepSeekMath (Schulman 2020):
        KL(pi || ref) ~= (ref/pi) - log(ref/pi) - 1
    Note: log(ref/pi) = logp_ref - logp_policy.
    """
    log_ratio = np.asarray(logp_ref, dtype=np.float64) - np.asarray(logp_policy, dtype=np.float64)
    log_ratio = np.clip(log_ratio, -20.0, 20.0)
    return np.exp(log_ratio) - log_ratio - 1.0


def grpo_policy_loss(
    logp_new: np.ndarray,
    logp_old: np.ndarray,
    logp_ref: np.ndarray,
    advantage: float,
    mask: np.ndarray,
    cfg: GRPOConfig,
) -> dict[str, float]:
    """Compute clipped surrogate loss + KL penalty for a single rollout sequence.

    All arrays have shape (seq_len,); mask is 1.0 for completion tokens, 0.0 for prompt/pad.
    """
    ln = np.asarray(logp_new, dtype=np.float64)
    lo = np.asarray(logp_old, dtype=np.float64)
    lr = np.asarray(logp_ref, dtype=np.float64)
    m = np.asarray(mask, dtype=np.float64)

    ratio = np.exp(np.clip(ln - lo, -20.0, 20.0))
    eps_high = cfg.eps_high if cfg.variant == "dapo" else cfg.eps_low
    clipped = np.clip(ratio, 1.0 - cfg.eps_low, 1.0 + eps_high)

    surr1 = ratio * advantage
    surr2 = clipped * advantage
    pg_term = -np.minimum(surr1, surr2)

    kl_term = schulman_kl_estimator(ln, lr)
    per_tok_loss = (pg_term + cfg.beta_kl * kl_term) * m

    if cfg.variant == "grpo":
        denom = max(1.0, float(np.sum(m)))
    else:
        # Dr. GRPO / DAPO: constant length normalization removes length bias
        denom = float(max(1, cfg.max_completion_len))

    return {
        "loss": float(np.sum(per_tok_loss) / denom),
        "pg_loss": float(np.sum(pg_term * m) / denom),
        "kl": float(np.sum(kl_term * m) / max(1.0, float(np.sum(m)))),
        "clip_frac": float(np.sum(((ratio < 1.0 - cfg.eps_low) | (ratio > 1.0 + eps_high)) * m) / max(1.0, float(np.sum(m)))),
    }
