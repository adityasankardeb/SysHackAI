# SysHackAI — Research Synthesis & Scientific Design Document

> **Goal:** Build a rigorous, reproducible AI research laboratory and working codebase for creating a **Systems Engineering AI** — combining:
> 1. **Track A (From-Scratch Science):** A modern decoder-only Transformer, byte-level BPE tokenizer, WSD scheduler, and controlled ablation suite built from random weights so every mechanism is deeply understood and empirically tested.
> 2. **Track B (Practical "Zero → Hacker" Specialist):** Adapting a strong open-weight coding foundation model using curated systems curricula, Continual Pretraining (CPT) with experience replay, QLoRA SFT, **Dr. GRPO / DAPO** reinforcement learning with verifiable compiler/test rewards, and an **EnIGMA / SWE-agent** style Agent-Computer Interface (ACI) operating inside an isolated sandbox.

---

## 1. Hardware Grounding & Compute Budget (Measured on Target Machine)

| Resource | Measured Value | Engineering Implication |
| :--- | :--- | :--- |
| **Drive `E:\`** | **57.5 GiB free** (`61.69 GB`) | Store project, `.venv`, HF/PyTorch/pip caches, datasets, and checkpoints on `E:\` |
| **Drive `C:\`** | **~5.0 GiB free** | **Never** store models, caches, or venvs on `C:\` — use `scripts/activate_env.ps1` |
| **GPU** | **RTX 4050 Laptop (6 GiB VRAM)** | Ada Lovelace (`sm_89`): supports `bf16` natively & SDPA/FlashAttention. Ideal for 1M–50M from-scratch runs + 4-bit QLoRA on 1.5B–3B models |
| **CPU / RAM** | **16 threads / 16 GiB RAM** | Strong for parallel BPE prep, MinHash LSH dedup, compiler-backed RLVR verification, and BM25 RAG |
| **Toolchain** | `gcc` (MinGW UCRT64), `wsl`, `git`, Python 3.14.7 | Enables immediate real C compilation & deterministic unit-test verification; WSL2/Docker recommended for Linux kernel & authorized security labs |

---

## 2. Verified Literature Review (Primary Sources)

### 2.1 Modern Transformer Architecture (Track A)
Every architectural choice follows the consensus of **Llama 3** (*The Llama 3 Herd of Models*, Meta, 2024) and **Qwen2.5-Coder** (*arXiv:2409.12186*):

| Component | Paper | arXiv ID | Core Mechanism / Equation | Why Chosen |
| :--- | :--- | :--- | :--- | :--- |
| **Pre-RMSNorm** | Zhang & Sennrich (2019) | `1910.07467` | $\bar{x}_i = \frac{x_i}{\sqrt{\frac{1}{d}\sum_j x_j^2 + \epsilon}} \cdot g_i$ | Drops mean-centering & bias; faster and numerically stable at high LR |
| **SwiGLU FFN** | Shazeer (2020) | `2002.05202` | $\text{SwiGLU}(x) = (\text{SiLU}(x W_g) \odot x W_u) W_d$ | Gated bilinear interaction consistently beats GELU/ReLU per FLOP (hidden dim $\approx \frac{8}{3}d$, rounded to multiple of 64/128) |
| **RoPE** | Su et al. (2021) | `2104.09864` | Rotate $(q, k)$ pairs by $\theta_k = \text{base}^{-2k/d}$ | Relative positional decay built directly into $q^\top k$; base $\theta$ scales to 500k for long context (Llama 3) |
| **GQA** | Ainslie et al. (2023) | `2305.13245` | $H_q$ query heads share $H_{kv}$ KV heads ($H_q \bmod H_{kv} = 0$) | Shrinks KV cache by $H_q / H_{kv}$ while keeping nearly full MHA quality |
| **FlashAttention-2** | Dao (2023) | `2307.08691` | IO-aware tiled exact attention (`F.scaled_dot_product_attention`) | Avoids materializing $O(L^2)$ attention matrix in HBM; critical on 6 GiB VRAM |

### 2.2 Scaling Laws & Training Dynamics
- **Chinchilla Optimal** — Hoffmann et al., *Training Compute-Optimal LLMs* (`2203.15556`): For fixed training FLOPs $C \approx 6 N D$, optimal token count scales linearly with parameters at **$D \approx 20 N$**.
- **Inference-Optimal Overtraining** — Sardana et al., *Beyond Chinchilla-Optimal* (`2401.00448`): When deployment inference cost matters, training smaller models on **100+ tokens per parameter** dominates total lifecycle cost (why Qwen2.5-Coder and Llama 3 massively overtrain small models).
- **WSD (Warmup-Stable-Decay) LR Schedule** — MiniCPM (`2404.06395`) & *Understanding WSD* (`2410.05192`):
  - **Warmup** linearly from $0 \to \eta_{\max}$, **Stable** plateau at $\eta_{\max}$, **Decay** sharply (linear or 1-sqrt) over the last ~10–15% of steps.
  - Because the stable plateau has no predetermined horizon, you can branch off *any* checkpoint for annealing, continual pretraining, or ablations — matching the "river valley" loss landscape.

### 2.3 Data Quality, Deduplication & Continual Pretraining (Track B)
- **Data Quality > Volume** — Gunasekar et al., *Textbooks Are All You Need* (`2306.11644`), *Phi-1.5* (`2309.05463`), *Phi-3* (`2404.14219`): Self-contained, pedagogically structured "textbook" data and verified exercises let small models outperform models 5–10× larger.
- **Deduplication** — Lee et al., *Deduplicating Training Data Makes Language Models Better* (`2107.06499`): Exact and near-duplicate (MinHash LSH) removal reduces memorization, speeds convergence, and prevents benchmark leakage.
- **Continual Pretraining + Experience Replay** — Ibrahim et al., *Simple and Scalable Strategies to Continually Pre-train LLMs* (`2403.08763`): Mixing **10–25% general/replay data** during domain CPT prevents catastrophic forgetting while preserving full plasticity.

### 2.4 Parameter-Efficient Adaptation & Reasoning via RLVR (Track C)
- **LoRA** — Hu et al. (`2106.09685`) & **QLoRA** — Dettmers et al. (`2305.14314`): 4-bit NormalFloat (NF4) base weights + double quantization + paged optimizers + trainable rank-$r$ adapters $\Delta W = \frac{\alpha}{r} B A$. Enables SFT/RL of 1.5B–3B+ coding models on 6 GiB VRAM.
- **DeepSeekMath / GRPO** — Shao et al. (`2402.03300`): Replaces PPO's critic model with group-normalized rewards over $G$ rollouts per prompt, and adds Schulman's unbiased non-negative KL estimator directly to the loss:
  $$D_{\mathrm{KL}}(\pi_\theta \parallel \pi_{\mathrm{ref}}) = \frac{\pi_{\mathrm{ref}}}{\pi_\theta} - \log \frac{\pi_{\mathrm{ref}}}{\pi_\theta} - 1$$
- **DeepSeek-R1** (`2501.12948`): Pure RL with rule-based verifiable rewards (RLVR) induces emergent self-verification, backtracking, and test-case reasoning.
- **Dr. GRPO** — Liu et al., *Understanding R1-Zero-Like Training* (`2503.20783`): Identifies two subtle biases in original GRPO:
  1. Dividing by sequence length $|o_i|$ biases *wrong* answers to grow longer and *right* answers to shrink unevenly. **Fix:** Normalize by a constant max-length denominator.
  2. Dividing advantage by group $\mathrm{std}(r)$ over-weights near-uniform (too-easy / too-hard) questions. **Fix:** Use centered advantage $A_i = r_i - \mathrm{mean}(r)$.
- **DAPO** (`2503.14476`): Adds **Dynamic Sampling** (skip groups with zero reward variance, $\sigma = 0$) and **Clip-Higher** asymmetric clipping ($\epsilon_{\mathrm{low}} = 0.2, \epsilon_{\mathrm{high}} = 0.28$) to prevent entropy collapse during long reasoning training.
- **Self-Training** — **STaR** (`2203.14465`) & **ReST$^{EM}$** (`2312.06585`): Iteratively generate candidate solutions, filter strictly with deterministic execution/test verifiers, and SFT on verified winning trajectories.

### 2.5 Tool-Using Agents & Systems/Security Benchmarks (Track D)
- **ReAct** (`2210.03629`): Interleave explicit `Thought → Action → Observation` steps to ground reasoning in real tool output.
- **Reflexion** (`2303.11366`): Store concise post-failure reflections in episodic memory for verbal reinforcement without weight updates.
- **SWE-agent & ACI** (`2405.15793`): Purpose-built **Agent-Computer Interfaces** (windowed file viewer, structured compiler/test runner, concise feedback) dramatically outperform raw unmanaged shells.
- **EnIGMA** (`2409.16165`): Interactive tool support (debuggers, binary inspection, network tools) + strict mitigation of *soliloquizing* (hallucinating terminal output instead of executing the tool).
- **Cybench** (`2408.08926`): Structured **subtasks** decompose hard end-to-end systems/security tasks into measurable intermediate milestones.

---

## 3. Model Scaling & Preset Matrix (Track A)

| Preset | `d_model` | Layers | Heads (Q / KV) | Context | Exact Params (`estimate_params`) | Chinchilla Tokens ($20N$) | Est. VRAM (`bf16`, mb=4) | Target Hardware |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **`ablation`** | 256 | 6 | 8 / 2 | 512 | **4.49M** (vocab 1024) | ~89.9M | ~0.14 GiB | Laptop CPU or RTX 4050 (fast experiments) |
| **`nano`** | 384 | 8 | 6 / 2 | 1024 | **14.16M** (vocab 4096) | ~283.2M | ~0.49 GiB | RTX 4050 6 GiB (`bf16`) — primary from-scratch trainer |
| **`small`** | 512 | 12 | 8 / 4 | 1024 | **39.60M** (vocab 8192) | ~791.9M | ~1.15 GiB | RTX 4050 6 GiB (`bf16`) |
| **`cloud`** | 768 | 16 | 12 / 4 | 2048 | **125.26M** (vocab 32000) | ~2.51B | ~4.12 GiB | RTX 4050 (mb=1–2) or Cloud A100/H100 |

> **Note:** Exact parameter counts depend on `vocab_size` and `tie_embeddings`; run `python -m src.model.transformer --preset nano` to print exact counts, FLOPs/token, and estimated VRAM.

---

## 4. Scientific Hypotheses & Pre-Registered Ablations

1. **H1 (Architecture):** SwiGLU + RMSNorm + RoPE achieves lower validation perplexity at fixed FLOPs/step than GELU + LayerNorm + learned absolute positions (`ablation` preset, identical seed & data).
2. **H2 (Schedule):** WSD reaches equal or lower final validation loss than Cosine decay while retaining a reusable stable-phase checkpoint for continual pretraining.
3. **H3 (Data Curation):** MinHash LSH deduplication + quality filtering reduces train-val overlap and improves out-of-sample generalization on held-out systems C code.
4. **H4 (RLVR Variant):** On verifiable compiler/test tasks, Dr. GRPO / DAPO (unbiased advantage, constant length norm, clip-higher, dynamic sampling) reduces degenerate response length drift and stabilizes entropy compared to vanilla GRPO.
5. **H5 (ACI Grounding):** Giving an agent a constrained ACI (`compile_c`, `run_cmd`, `read_file_window`, `search_knowledge`) with anti-soliloquizing checks raises pass@1 on the Systems Skill Ladder compared to one-shot generation.

---

## 5. Safety & Ethics Scope

All security and "hacker-level" systems topics in this repository are strictly limited to:
- Defensive systems engineering (memory safety, sanitizers, fuzzing, hardening, mitigations, root-cause debugging)
- Patching vulnerabilities and verifying security invariants
- Authorized, isolated local sandbox labs (e.g., local containers/VMs, intentionally vulnerable teaching exercises like `pwn.college` / CTFs)

No tooling is designed to target external or unauthorized systems.
