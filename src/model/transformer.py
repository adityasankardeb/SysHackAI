"""Modern decoder-only Transformer implemented from scratch in PyTorch.

Follows Llama 3 / Qwen2.5-Coder architecture with ablation switches:
- Pre-RMSNorm (arXiv:1910.07467) or LayerNorm
- Rotary Position Embeddings / RoPE (arXiv:2104.09864) or learned absolute embeddings
- Grouped-Query Attention / GQA (arXiv:2305.13245) with causal SDPA / FlashAttention-2
- SwiGLU (arXiv:2002.05202) or GELU feed-forward network
"""

from __future__ import annotations

import argparse
import math

try:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
except ImportError as exc:  # pragma: no cover - verified when PyTorch is installed
    torch = None  # type: ignore[assignment]
    nn = None  # type: ignore[assignment]
    F = None  # type: ignore[assignment]
    _TORCH_IMPORT_ERROR = exc

from src.model.config import PRESETS, TransformerConfig


def _require_torch() -> None:
    if torch is None:
        raise ImportError(
            "PyTorch is required for src.model.transformer. "
            "Install it inside E:\\SysHackAI\\.venv with CUDA support (see README.md)."
        ) from _TORCH_IMPORT_ERROR


if torch is not None:

    class RMSNorm(nn.Module):
        def __init__(self, dim: int, eps: float = 1e-6) -> None:
            super().__init__()
            self.eps = eps
            self.weight = nn.Parameter(torch.ones(dim))

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            norm = x.float().pow(2).mean(dim=-1, keepdim=True)
            out = x.float() * torch.rsqrt(norm + self.eps)
            return out.type_as(x) * self.weight


    def precompute_rope(max_seq_len: int, head_dim: int, theta: float) -> tuple[torch.Tensor, torch.Tensor]:
        inv_freq = 1.0 / (theta ** (torch.arange(0, head_dim, 2, dtype=torch.float32) / head_dim))
        pos = torch.arange(max_seq_len, dtype=torch.float32)
        freqs = torch.outer(pos, inv_freq)
        return torch.cos(freqs), torch.sin(freqs)


    def apply_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
        # x: (B, H, T, D)
        t = x.shape[2]
        c = cos[:t].to(dtype=x.dtype, device=x.device).unsqueeze(0).unsqueeze(0)
        s = sin[:t].to(dtype=x.dtype, device=x.device).unsqueeze(0).unsqueeze(0)
        x1 = x[..., 0::2]
        x2 = x[..., 1::2]
        out = torch.empty_like(x)
        out[..., 0::2] = x1 * c - x2 * s
        out[..., 1::2] = x1 * s + x2 * c
        return out


    class CausalGQAAttention(nn.Module):
        def __init__(self, cfg: TransformerConfig) -> None:
            super().__init__()
            self.cfg = cfg
            self.n_heads = cfg.n_heads
            self.n_kv_heads = cfg.n_kv_heads
            self.n_kv_groups = cfg.n_kv_groups
            self.head_dim = cfg.head_dim
            self.dropout = cfg.dropout

            self.q_proj = nn.Linear(cfg.d_model, cfg.n_heads * cfg.head_dim, bias=cfg.qkv_bias)
            self.k_proj = nn.Linear(cfg.d_model, cfg.n_kv_heads * cfg.head_dim, bias=cfg.qkv_bias)
            self.v_proj = nn.Linear(cfg.d_model, cfg.n_kv_heads * cfg.head_dim, bias=cfg.qkv_bias)
            self.o_proj = nn.Linear(cfg.n_heads * cfg.head_dim, cfg.d_model, bias=False)

        def forward(
            self,
            x: torch.Tensor,
            cos: torch.Tensor | None = None,
            sin: torch.Tensor | None = None,
        ) -> torch.Tensor:
            b, t, _ = x.shape
            q = self.q_proj(x).view(b, t, self.n_heads, self.head_dim).transpose(1, 2)
            k = self.k_proj(x).view(b, t, self.n_kv_heads, self.head_dim).transpose(1, 2)
            v = self.v_proj(x).view(b, t, self.n_kv_heads, self.head_dim).transpose(1, 2)

            if cos is not None and sin is not None:
                q = apply_rope(q, cos, sin)
                k = apply_rope(k, cos, sin)

            if self.n_kv_groups > 1:
                k = k.repeat_interleave(self.n_kv_groups, dim=1)
                v = v.repeat_interleave(self.n_kv_groups, dim=1)

            attn_out = F.scaled_dot_product_attention(
                q,
                k,
                v,
                dropout_p=self.dropout if self.training else 0.0,
                is_causal=True,
            )
            attn_out = attn_out.transpose(1, 2).contiguous().view(b, t, self.n_heads * self.head_dim)
            return self.o_proj(attn_out)


    class MLP(nn.Module):
        def __init__(self, cfg: TransformerConfig) -> None:
            super().__init__()
            self.mlp_type = cfg.mlp_type
            hidden = cfg.ffn_hidden or (4 * cfg.d_model)
            if self.mlp_type == "swiglu":
                self.gate_proj = nn.Linear(cfg.d_model, hidden, bias=False)
                self.up_proj = nn.Linear(cfg.d_model, hidden, bias=False)
                self.down_proj = nn.Linear(hidden, cfg.d_model, bias=False)
            else:
                self.up_proj = nn.Linear(cfg.d_model, hidden, bias=False)
                self.down_proj = nn.Linear(hidden, cfg.d_model, bias=False)
            self.drop = nn.Dropout(cfg.dropout)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            if self.mlp_type == "swiglu":
                h = F.silu(self.gate_proj(x)) * self.up_proj(x)
            else:
                h = F.gelu(self.up_proj(x))
            return self.drop(self.down_proj(h))


    class TransformerBlock(nn.Module):
        def __init__(self, cfg: TransformerConfig) -> None:
            super().__init__()
            norm_cls = RMSNorm if cfg.norm_type == "rmsnorm" else nn.LayerNorm
            self.norm1 = norm_cls(cfg.d_model, eps=cfg.norm_eps)
            self.attn = CausalGQAAttention(cfg)
            self.norm2 = norm_cls(cfg.d_model, eps=cfg.norm_eps)
            self.mlp = MLP(cfg)

        def forward(
            self,
            x: torch.Tensor,
            cos: torch.Tensor | None = None,
            sin: torch.Tensor | None = None,
        ) -> torch.Tensor:
            x = x + self.attn(self.norm1(x), cos=cos, sin=sin)
            x = x + self.mlp(self.norm2(x))
            return x


    class SysHackTransformer(nn.Module):
        def __init__(self, cfg: TransformerConfig) -> None:
            super().__init__()
            self.cfg = cfg
            self.tok_emb = nn.Embedding(cfg.vocab_size, cfg.d_model)
            self.pos_emb = (
                nn.Embedding(cfg.max_seq_len, cfg.d_model) if cfg.pos_emb_type == "learned" else None
            )
            self.drop = nn.Dropout(cfg.dropout)
            self.layers = nn.ModuleList([TransformerBlock(cfg) for _ in range(cfg.n_layers)])
            norm_cls = RMSNorm if cfg.norm_type == "rmsnorm" else nn.LayerNorm
            self.final_norm = norm_cls(cfg.d_model, eps=cfg.norm_eps)
            self.lm_head = nn.Linear(cfg.d_model, cfg.vocab_size, bias=False)

            if cfg.tie_embeddings:
                self.lm_head.weight = self.tok_emb.weight

            if cfg.pos_emb_type == "rope":
                cos, sin = precompute_rope(cfg.max_seq_len, cfg.head_dim, cfg.rope_theta)
                self.register_buffer("rope_cos", cos, persistent=False)
                self.register_buffer("rope_sin", sin, persistent=False)
            else:
                self.rope_cos = None
                self.rope_sin = None

            self.apply(self._init_weights)
            # Residual projection scaling per GPT-2/Llama practice
            for name, p in self.named_parameters():
                if name.endswith(("o_proj.weight", "down_proj.weight")):
                    nn.init.normal_(p, mean=0.0, std=0.02 / math.sqrt(2 * cfg.n_layers))

        @staticmethod
        def _init_weights(module: nn.Module) -> None:
            if isinstance(module, (nn.Linear, nn.Embedding)):
                nn.init.normal_(module.weight, mean=0.0, std=0.02)
                if isinstance(module, nn.Linear) and module.bias is not None:
                    nn.init.zeros_(module.bias)

        def forward(
            self,
            idx: torch.Tensor,
            targets: torch.Tensor | None = None,
        ) -> tuple[torch.Tensor, torch.Tensor | None]:
            b, t = idx.shape
            if t > self.cfg.max_seq_len:
                raise ValueError(f"Sequence length {t} exceeds max_seq_len {self.cfg.max_seq_len}")
            x = self.tok_emb(idx)
            if self.pos_emb is not None:
                pos = torch.arange(0, t, device=idx.device)
                x = x + self.pos_emb(pos).unsqueeze(0)
            x = self.drop(x)
            for layer in self.layers:
                x = layer(x, cos=self.rope_cos, sin=self.rope_sin)
            x = self.final_norm(x)
            logits = self.lm_head(x)
            loss = None
            if targets is not None:
                loss = F.cross_entropy(logits.view(-1, logits.size(-1)), targets.view(-1), ignore_index=-100)
            return logits, loss

        @torch.no_grad()
        def generate(
            self,
            idx: torch.Tensor,
            max_new_tokens: int = 128,
            temperature: float = 0.8,
            top_k: int = 40,
        ) -> torch.Tensor:
            for _ in range(max_new_tokens):
                ctx = idx[:, -self.cfg.max_seq_len :]
                logits, _ = self(ctx)
                next_logits = logits[:, -1, :] / max(temperature, 1e-5)
                if top_k > 0:
                    vals, _ = torch.topk(next_logits, min(top_k, next_logits.size(-1)))
                    next_logits[next_logits < vals[:, [-1]]] = float("-inf")
                probs = F.softmax(next_logits, dim=-1)
                next_tok = torch.multinomial(probs, num_samples=1)
                idx = torch.cat([idx, next_tok], dim=1)
            return idx


def main() -> None:
    parser = argparse.ArgumentParser(description="Inspect SysHackTransformer preset stats.")
    parser.add_argument("--preset", choices=sorted(PRESETS.keys()), default="nano")
    parser.add_argument("--micro-batch", type=int, default=4)
    args = parser.parse_args()

    cfg = PRESETS[args.preset]
    est = cfg.estimate_params()
    print(f"Preset: {args.preset}")
    print(f"  arch: norm={cfg.norm_type}, mlp={cfg.mlp_type}, pos={cfg.pos_emb_type}, rope_theta={cfg.rope_theta}")
    print(f"  dims: d_model={cfg.d_model}, layers={cfg.n_layers}, Q={cfg.n_heads}, KV={cfg.n_kv_heads}, ffn={cfg.ffn_hidden}, ctx={cfg.max_seq_len}")
    print(f"  analytical params: {est:,} ({est / 1e6:.2f}M)")
    print(f"  Chinchilla optimal (20 tok/param): {cfg.chinchilla_tokens(20):,} tokens")
    print(f"  Inference-optimal (100 tok/param): {cfg.chinchilla_tokens(100):,} tokens")
    print(f"  Est. training VRAM (bf16, micro_batch={args.micro_batch}): ~{cfg.estimate_training_vram_gb(args.micro_batch):.2f} GiB")

    if torch is not None:
        m = SysHackTransformer(cfg)
        actual = sum(p.numel() for p in m.parameters())
        print(f"  PyTorch exact params: {actual:,} ({actual / 1e6:.2f}M)")
    else:
        print("  (PyTorch not installed yet — analytical estimates shown above.)")


if __name__ == "__main__":
    main()
