"""Real PyTorch parity tests comparing src.model.transformer against src.model.math_ref.

Tests exact numerical equivalence using identical weights and inputs for:
- RMSNorm
- Rotary Position Embeddings (RoPE)
- SwiGLU MLP
- Causal Grouped-Query Attention (GQA)
- Full multi-layer SysHackTransformer forward pass logits
- Causal masking invariance (future tokens never affect past logits)
- Backward pass gradient flow (loss strictly decreases on a toy batch)
"""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.model.config import TransformerConfig
from src.model.math_ref import apply_rope as np_apply_rope
from src.model.math_ref import causal_gqa_attention as np_causal_gqa
from src.model.math_ref import rms_norm as np_rms_norm
from src.model.math_ref import rope_freqs as np_rope_freqs
from src.model.math_ref import swiglu as np_swiglu

try:
    import torch
    from src.model.transformer import (
        CausalGQAAttention,
        MLP,
        RMSNorm,
        SysHackTransformer,
        apply_rope as torch_apply_rope,
        precompute_rope,
    )
except ImportError:
    torch = None  # type: ignore[assignment]


@unittest.skipUnless(torch is not None, "PyTorch not installed in this Python environment")
class TestPyTorchMathParity(unittest.TestCase):
    def setUp(self) -> None:
        torch.manual_seed(1234)
        np.random.seed(1234)
        self.cfg = TransformerConfig(
            vocab_size=64,
            max_seq_len=32,
            d_model=32,
            n_layers=2,
            n_heads=4,
            n_kv_heads=2,
            ffn_hidden=64,
            dropout=0.0,
            norm_type="rmsnorm",
            mlp_type="swiglu",
            pos_emb_type="rope",
            tie_embeddings=True,
            rope_theta=10000.0,
        )

    def test_rmsnorm_parity(self) -> None:
        layer = RMSNorm(32, eps=1e-6)
        with torch.no_grad():
            layer.weight.copy_(torch.randn(32))
        x = torch.randn(2, 7, 32)
        y_pt = layer(x).detach().numpy()
        y_np = np_rms_norm(x.numpy(), layer.weight.detach().numpy(), eps=1e-6)
        np.testing.assert_allclose(y_pt, y_np, atol=1e-5, rtol=1e-5)

    def test_rope_parity(self) -> None:
        seq_len, head_dim = 12, 8
        cos_pt, sin_pt = precompute_rope(seq_len, head_dim, theta=10000.0)
        cos_np, sin_np = np_rope_freqs(seq_len, head_dim, theta=10000.0)
        np.testing.assert_allclose(cos_pt.numpy(), cos_np, atol=1e-5, rtol=1e-5)
        np.testing.assert_allclose(sin_pt.numpy(), sin_np, atol=1e-5, rtol=1e-5)

        x = torch.randn(2, 4, seq_len, head_dim)
        y_pt = torch_apply_rope(x, cos_pt, sin_pt).numpy()
        y_np = np_apply_rope(x.numpy(), cos_np, sin_np)
        np.testing.assert_allclose(y_pt, y_np, atol=1e-5, rtol=1e-5)

    def test_swiglu_mlp_parity(self) -> None:
        mlp = MLP(self.cfg)
        mlp.eval()
        x = torch.randn(2, 5, self.cfg.d_model)
        with torch.no_grad():
            y_pt = mlp(x).numpy()
        # PyTorch nn.Linear stores weights as (out_features, in_features), math_ref expects (in, out)
        y_np = np_swiglu(
            x.numpy(),
            mlp.gate_proj.weight.detach().numpy().T,
            mlp.up_proj.weight.detach().numpy().T,
            mlp.down_proj.weight.detach().numpy().T,
        )
        np.testing.assert_allclose(y_pt, y_np, atol=1e-5, rtol=1e-5)

    def test_causal_gqa_attention_parity(self) -> None:
        attn = CausalGQAAttention(self.cfg)
        attn.eval()
        x = torch.randn(2, 9, self.cfg.d_model)
        cos_pt, sin_pt = precompute_rope(self.cfg.max_seq_len, self.cfg.head_dim, self.cfg.rope_theta)
        with torch.no_grad():
            y_pt = attn(x, cos=cos_pt, sin=sin_pt).numpy()

        x_np = x.numpy()
        b, t, _ = x_np.shape
        q = (x_np @ attn.q_proj.weight.detach().numpy().T).reshape(b, t, self.cfg.n_heads, self.cfg.head_dim).transpose(0, 2, 1, 3)
        k = (x_np @ attn.k_proj.weight.detach().numpy().T).reshape(b, t, self.cfg.n_kv_heads, self.cfg.head_dim).transpose(0, 2, 1, 3)
        v = (x_np @ attn.v_proj.weight.detach().numpy().T).reshape(b, t, self.cfg.n_kv_heads, self.cfg.head_dim).transpose(0, 2, 1, 3)
        cos_np, sin_np = np_rope_freqs(self.cfg.max_seq_len, self.cfg.head_dim, self.cfg.rope_theta)
        q = np_apply_rope(q, cos_np, sin_np)
        k = np_apply_rope(k, cos_np, sin_np)
        ao = np_causal_gqa(q, k, v).transpose(0, 2, 1, 3).reshape(b, t, self.cfg.d_model)
        y_np = ao @ attn.o_proj.weight.detach().numpy().T
        np.testing.assert_allclose(y_pt, y_np, atol=1e-5, rtol=1e-5)

    def test_full_transformer_forward_parity(self) -> None:
        model = SysHackTransformer(self.cfg)
        model.eval()
        idx = torch.tensor([[1, 5, 12, 3, 9, 44, 7]], dtype=torch.long)
        with torch.no_grad():
            logits_pt, _ = model(idx)
            logits_pt = logits_pt.numpy()

        # Run exact pure-NumPy forward pass using identical PyTorch weights
        h = model.tok_emb.weight.detach().numpy()[idx.numpy()]
        cos_np, sin_np = np_rope_freqs(self.cfg.max_seq_len, self.cfg.head_dim, self.cfg.rope_theta)
        b, t, d = h.shape
        for blk in model.layers:
            hn1 = np_rms_norm(h, blk.norm1.weight.detach().numpy(), eps=self.cfg.norm_eps)
            q = (hn1 @ blk.attn.q_proj.weight.detach().numpy().T).reshape(b, t, self.cfg.n_heads, self.cfg.head_dim).transpose(0, 2, 1, 3)
            k = (hn1 @ blk.attn.k_proj.weight.detach().numpy().T).reshape(b, t, self.cfg.n_kv_heads, self.cfg.head_dim).transpose(0, 2, 1, 3)
            v = (hn1 @ blk.attn.v_proj.weight.detach().numpy().T).reshape(b, t, self.cfg.n_kv_heads, self.cfg.head_dim).transpose(0, 2, 1, 3)
            q = np_apply_rope(q, cos_np, sin_np)
            k = np_apply_rope(k, cos_np, sin_np)
            ao = np_causal_gqa(q, k, v).transpose(0, 2, 1, 3).reshape(b, t, d)
            h = h + (ao @ blk.attn.o_proj.weight.detach().numpy().T)

            hn2 = np_rms_norm(h, blk.norm2.weight.detach().numpy(), eps=self.cfg.norm_eps)
            h = h + np_swiglu(
                hn2,
                blk.mlp.gate_proj.weight.detach().numpy().T,
                blk.mlp.up_proj.weight.detach().numpy().T,
                blk.mlp.down_proj.weight.detach().numpy().T,
            )

        h = np_rms_norm(h, model.final_norm.weight.detach().numpy(), eps=self.cfg.norm_eps)
        logits_np = h @ model.lm_head.weight.detach().numpy().T
        np.testing.assert_allclose(logits_pt, logits_np, atol=1e-4, rtol=1e-4)

    def test_causal_invariance_and_gradient_step(self) -> None:
        model = SysHackTransformer(self.cfg)
        model.eval()
        idx1 = torch.tensor([[2, 8, 14, 19, 3, 27]], dtype=torch.long)
        idx2 = torch.tensor([[2, 8, 14, 19, 55, 61]], dtype=torch.long)
        with torch.no_grad():
            l1, _ = model(idx1)
            l2, _ = model(idx2)
        np.testing.assert_allclose(l1[:, :4, :].numpy(), l2[:, :4, :].numpy(), atol=1e-5)

        # Verify real backward pass decreases loss on a toy sequence
        model.train()
        opt = torch.optim.AdamW(model.parameters(), lr=5e-3)
        x = idx1[:, :-1]
        y = idx1[:, 1:]
        _, loss0 = model(x, y)
        assert loss0 is not None
        first_loss = float(loss0.item())
        for _ in range(5):
            opt.zero_grad()
            _, loss = model(x, y)
            assert loss is not None
            loss.backward()
            opt.step()
        _, loss_after = model(x, y)
        assert loss_after is not None
        self.assertLess(float(loss_after.item()), first_loss)


if __name__ == "__main__":
    unittest.main()
