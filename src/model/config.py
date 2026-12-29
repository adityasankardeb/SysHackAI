"""Model configuration, presets, parameter counting, and Chinchilla/VRAM math.

Pure Python (no PyTorch dependency) so scaling studies run anywhere.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Literal


def _round_up(x: int, multiple: int) -> int:
    return ((x + multiple - 1) // multiple) * multiple


@dataclass
class TransformerConfig:
    vocab_size: int = 1024
    d_model: int = 384
    n_layers: int = 8
    n_heads: int = 6
    n_kv_heads: int = 2
    max_seq_len: int = 1024
    ffn_hidden: int | None = None
    rope_theta: float = 10000.0
    norm_eps: float = 1e-6
    dropout: float = 0.0
    qkv_bias: bool = False
    tie_embeddings: bool = True
    # Scientific ablation knobs (default = Llama-3 / Qwen2.5 modern recipe)
    norm_type: Literal["rmsnorm", "layernorm"] = "rmsnorm"
    mlp_type: Literal["swiglu", "gelu"] = "swiglu"
    pos_emb_type: Literal["rope", "learned"] = "rope"

    def __post_init__(self) -> None:
        if self.d_model % self.n_heads != 0:
            raise ValueError(f"d_model ({self.d_model}) must be divisible by n_heads ({self.n_heads})")
        if self.n_heads % self.n_kv_heads != 0:
            raise ValueError(f"n_heads ({self.n_heads}) must be divisible by n_kv_heads ({self.n_kv_heads})")
        if self.ffn_hidden is None:
            if self.mlp_type == "swiglu":
                # Shazeer (2020): 8/3 * d_model matches parameter budget of 4 * d_model GELU FFN
                self.ffn_hidden = _round_up(int(self.d_model * 8 / 3), 64)
            else:
                self.ffn_hidden = 4 * self.d_model

    @property
    def head_dim(self) -> int:
        return self.d_model // self.n_heads

    @property
    def n_kv_groups(self) -> int:
        return self.n_heads // self.n_kv_heads

    def estimate_params(self) -> int:
        """Analytical parameter count (exact for bias-free modern Transformer)."""
        d = self.d_model
        h = self.ffn_hidden or (4 * d)
        emb = self.vocab_size * d
        pos = (self.max_seq_len * d) if self.pos_emb_type == "learned" else 0
        out = 0 if self.tie_embeddings else self.vocab_size * d

        # Attention projections
        q_dim = self.n_heads * self.head_dim
        kv_dim = self.n_kv_heads * self.head_dim
        attn = d * q_dim + 2 * d * kv_dim + q_dim * d
        if self.qkv_bias:
            attn += q_dim + 2 * kv_dim

        # MLP
        if self.mlp_type == "swiglu":
            mlp = 3 * d * h  # gate, up, down
        else:
            mlp = 2 * d * h  # up, down

        # Norms (2 per layer + final norm)
        norm_factor = 1 if self.norm_type == "rmsnorm" else 2
        norms = (2 * self.n_layers + 1) * d * norm_factor

        return emb + pos + self.n_layers * (attn + mlp) + norms + out

    def chinchilla_tokens(self, tokens_per_param: float = 20.0) -> int:
        """Hoffmann et al. (2203.15556): ~20 tokens/param for compute-optimal pretraining."""
        return int(self.estimate_params() * tokens_per_param)

    def estimate_training_vram_gb(self, micro_batch: int = 4, seq_len: int | None = None, bf16: bool = True) -> float:
        """Rough VRAM estimate in GiB (weights + grads + AdamW FP32 states + activations)."""
        p = self.estimate_params()
        sl = seq_len or self.max_seq_len
        bytes_per_param_model = 2 if bf16 else 4
        # Weights + grads + AdamW master/m/v (12 bytes FP32)
        static_bytes = p * (bytes_per_param_model * 2 + 12)
        # Rough activation footprint per token-layer (with SDPA/FlashAttention)
        act_bytes_per_el = 2 if bf16 else 4
        act_bytes = micro_batch * sl * self.n_layers * self.d_model * 12 * act_bytes_per_el
        return (static_bytes + act_bytes) / (1024**3)

    def to_dict(self) -> dict:
        return asdict(self)


PRESETS: dict[str, TransformerConfig] = {
    "ablation": TransformerConfig(
        vocab_size=1024, d_model=256, n_layers=6, n_heads=8, n_kv_heads=2, max_seq_len=512
    ),
    "nano": TransformerConfig(
        vocab_size=4096, d_model=384, n_layers=8, n_heads=6, n_kv_heads=2, max_seq_len=1024
    ),
    "small": TransformerConfig(
        vocab_size=8192, d_model=512, n_layers=12, n_heads=8, n_kv_heads=4, max_seq_len=1024
    ),
    "cloud": TransformerConfig(
        vocab_size=32000, d_model=768, n_layers=16, n_heads=12, n_kv_heads=4, max_seq_len=2048, rope_theta=500000.0
    ),
}
