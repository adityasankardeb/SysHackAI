"""Pure-NumPy mathematical reference implementations for unit-testing core LLM blocks.

Verifies exact mathematical invariants without needing PyTorch installed:
- RMSNorm scale invariance (arXiv:1910.07467)
- RoPE norm preservation & relative position equivariance (arXiv:2104.09864)
- SwiGLU gating (arXiv:2002.05202)
- Grouped-Query Attention head broadcasting & causal masking (arXiv:2305.13245)
"""

from __future__ import annotations

import numpy as np


def rms_norm(x: np.ndarray, weight: np.ndarray, eps: float = 1e-6) -> np.ndarray:
    ms = np.mean(x * x, axis=-1, keepdims=True)
    return (x / np.sqrt(ms + eps)) * weight


def silu(x: np.ndarray) -> np.ndarray:
    return x / (1.0 + np.exp(-x))


def swiglu(x: np.ndarray, w_gate: np.ndarray, w_up: np.ndarray, w_down: np.ndarray) -> np.ndarray:
    return (silu(x @ w_gate) * (x @ w_up)) @ w_down


def rope_freqs(seq_len: int, head_dim: int, theta: float = 10000.0) -> tuple[np.ndarray, np.ndarray]:
    if head_dim % 2 != 0:
        raise ValueError("head_dim must be even for RoPE")
    inv_freq = 1.0 / (theta ** (np.arange(0, head_dim, 2, dtype=np.float64) / head_dim))
    positions = np.arange(seq_len, dtype=np.float64)
    freqs = np.outer(positions, inv_freq)
    return np.cos(freqs), np.sin(freqs)


def apply_rope(x: np.ndarray, cos: np.ndarray, sin: np.ndarray) -> np.ndarray:
    """Apply rotary embedding to x of shape (..., seq_len, head_dim)."""
    x1 = x[..., 0::2]
    x2 = x[..., 1::2]
    # Broadcast cos/sin to (seq_len, head_dim/2)
    c = cos[: x.shape[-2]]
    s = sin[: x.shape[-2]]
    out = np.empty_like(x)
    out[..., 0::2] = x1 * c - x2 * s
    out[..., 1::2] = x1 * s + x2 * c
    return out


def causal_gqa_attention(q: np.ndarray, k: np.ndarray, v: np.ndarray) -> np.ndarray:
    """Causal Grouped-Query Attention reference.

    Shapes:
      q: (batch, n_heads, seq_len, head_dim)
      k, v: (batch, n_kv_heads, seq_len, head_dim)
    """
    b, h_q, seq_len, head_dim = q.shape
    h_kv = k.shape[1]
    assert h_q % h_kv == 0
    groups = h_q // h_kv
    k_rep = np.repeat(k, groups, axis=1)
    v_rep = np.repeat(v, groups, axis=1)

    scores = np.matmul(q, np.swapaxes(k_rep, -1, -2)) / np.sqrt(head_dim)
    mask = np.triu(np.ones((seq_len, seq_len), dtype=bool), k=1)
    scores = np.where(mask, -1e9, scores)
    scores_max = np.max(scores, axis=-1, keepdims=True)
    exp = np.exp(scores - scores_max)
    probs = exp / np.sum(exp, axis=-1, keepdims=True)
    return np.matmul(probs, v_rep)
