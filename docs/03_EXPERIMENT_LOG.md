# Scientific Experiment Log

Follow strict empirical discipline: **change one variable at a time**, log exact seeds, configs, commit hashes, and hardware metrics. Never promote a model change without comparing against the baseline on the held-out validation set / Systems Skill Ladder.

---

## Experiment Template

```markdown
### EXP-XXX: <Short Title>
- **Date:** YYYY-MM-DD
- **Hypothesis:** What should change and why (cite paper)?
- **Independent Variable:** (e.g., `mlp=swiglu` vs `gelu`)
- **Controlled Variables:** seed, dataset hash, token budget, LR, batch size, preset
- **Command:** `...`
- **Metrics:**
  - Val loss / perplexity:
  - Tokens/sec & peak VRAM:
  - Benchmark pass@1 (by Tier 0–3):
- **Result & Interpretation:** (Confirmed / Rejected / Inconclusive + anomalies)
- **Next Action:**
```

---

## Baseline Queue (Pre-Registered)

| ID | Focus | Comparison | Status |
| :--- | :--- | :--- | :--- |
| **EXP-001** | Tokenizer efficiency | Custom byte-BPE (4k/8k) on Tier 0–3 C/systems seed corpus (chars/token) | Pending |
| **EXP-002** | Modern vs. Legacy Block | `ablation`: (SwiGLU + RMSNorm + RoPE + GQA) vs (GELU + LayerNorm + Learned Pos) | Pending |
| **EXP-003** | LR Schedule | `nano`: WSD (10% decay) vs Cosine decay at identical token budget | Pending |
| **EXP-004** | Data Curation | Raw vs MinHash-dedup + quality-filtered corpus (val loss & overlap) | Pending |
| **EXP-005** | Agent Grounding | One-shot vs ACI+RAG (`src/agent/loop.py`) on `benchmarks/tasks.json` | Pending |
| **EXP-006** | RLVR Algorithm | Vanilla GRPO vs Dr. GRPO + DAPO (length drift & reward curve) | Pending |
