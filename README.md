# SysHackAI — Air-Gapped Defense & Telemetry Systems Engineering AI

> **Primary Base (Defense Engineering AI):** An offline, air-gapped coding assistant for **mission-critical defense & telemetry systems** (sensor/TLV fusion, zero-trust RBAC/CIDR policy guards, sliding-window intrusion detection, tamper-evident audit chains, constant-time auth, and hardened C11). Powered by **Track C** (`Qwen2.5-Coder-1.5B-Instruct` + 4-bit QLoRA + `Dr. GRPO`/ReST^EM compiler-verified RL), measured **before vs after** on **16 held-out `test` C11 tasks** (`scripts/eval_coder_loop.py`) inside a locked-down `--network=none` container.
>
> **Educational Scratch Lab:** **Track A** (`SysHackTransformer`) stays small (`ablation`/`nano`) for learning Transformer internals — it is **not** expected to build defense software.

> Start by reading [docs/01_RESEARCH_SYNTHESIS.md](docs/01_RESEARCH_SYNTHESIS.md) and [docs/02_OFFICIAL_ROADMAP.md](docs/02_OFFICIAL_ROADMAP.md).

---

## Directory Layout

```text
E:\SysHackAI\
├── docs/                  # Literature review (verified arXiv IDs), official roadmap, experiment log
├── curriculum/            # Progressive Tier 0 -> Tier 3 YAML curriculum specification
├── data/
│   └── seed/              # Clean, textbook-quality Tier 0-3 systems engineering corpus (Markdown)
├── src/
│   ├── tokenizer/         # Byte-level BPE tokenizer trained from scratch (pure Python)
│   ├── data/              # Exact + MinHash LSH dedup, educational filter, replay-ratio mixer
│   ├── model/             # Modern Llama-3/Qwen2.5 Transformer (RoPE, GQA, RMSNorm, SwiGLU, SDPA) + ablations
│   ├── train/             # WSD & Cosine LR scheduler, pure-NumPy math refs, PyTorch trainer (bf16/AMP)
│   ├── rl/                # Verifiable compiler/test rewards + GRPO / Dr. GRPO / DAPO math & loss
│   └── agent/             # SWE-agent/EnIGMA-style ACI, pure-Python BM25 RAG, ReAct+Reflexion loop
├── benchmarks/            # 32 C11 tasks (16 train / 16 held-out test) verified via gcc + sanitizers
├── scripts/               # Env isolation (protects C:\!), QLoRA SFT, ReST^EM loop, quickstart
└── tests/                 # Unit tests for math, BPE, dedup, mixer, GRPO/DAPO, verifiers, ACI, RAG
```

---

## Quickstart (Portable Setup)

If your system drive has limited space, keep your virtual environment and caches in the project folder (on Windows, `. .\scripts\activate_env.ps1` pins `PIP_CACHE_DIR`, `HF_HOME`, and `TORCH_HOME` under `.cache/`):

```bash
python -m venv .venv
# Linux/macOS: source .venv/bin/activate
# Windows PowerShell: . .\scripts\activate_env.ps1
pip install -r requirements.txt
```

### 0. Open the Live "Student Desk" Dashboard (Visual Learning Tracker)
Watch your AI study in real time (animated desk, plain-English confusion score, ETA, reading/writing notebook, and Tier 0–3 bookshelf):
```powershell
python -m src.dashboard.server
```
Opens `http://127.0.0.1:8765` in your browser (includes a **Preview Demo** button even before training starts).

### 1. Run Pure-Python / NumPy Verification Suite (No PyTorch Required)
```powershell
python -m unittest discover -s tests -v
```

### 2. Run the Locked-Down Compiler Benchmark Suite (32 C11 Tasks: 16 Train / 16 Held-Out Test)
Untrusted model code executes inside **Docker/Podman** (`--network=none --read-only --cap-drop=ALL --pids-limit=64 --memory=256m --user=65534:65534`) with fixed `-std=c11 -O2 -Wall -Wextra -Werror -fno-common -fstack-protector-strong`, ASan/UBSan sanitizers, separate compilation, and separate-process input/output checking. Without Docker/Podman, execution fails closed unless `--allow-local-unsafe` is explicitly passed for trusted oracle/dev runs:
```powershell
python benchmarks\run_bench.py --oracle --split all --allow-local-unsafe
python scripts\eval_coder_loop.py --submissions .cache\preds.jsonl --split test   # 16 held-out test tasks
python -m src.rl.capstone --oracle --allow-local-unsafe
```

### 3. Train the From-Scratch Byte-Level BPE Tokenizer on Seed Corpus
```powershell
python -m src.tokenizer.bpe --input data\seed --output .cache\tokenizer --vocab-size 1024
```

### 4. Deduplicate, Filter & Mix Training Data (with 15% Replay Ratio)
```powershell
python -m src.data.pipeline --input data\seed --output .cache\dataset --replay-ratio 0.15
```

### 5. Install PyTorch (CUDA) & Train From Scratch (Track A)
```powershell
python -m venv E:\SysHackAI\.venv
. .\scripts\activate_env.ps1
# Choose the CUDA wheel matching your NVIDIA driver (e.g. cu128 / cu126 / cu130):
pip install torch --index-url https://download.pytorch.org/whl/cu128

# Inspect exact parameter count & VRAM estimates:
python -m src.model.transformer --preset ablation
python -m src.model.transformer --preset nano

# Run a controlled from-scratch pretraining run on the seed corpus:
python -m src.train.pretrain --preset ablation --data-dir data\seed --max-steps 200 --schedule wsd
```

### 6. Specialize an Open Coding Model via QLoRA (Track B / C)
```powershell
pip install transformers peft bitsandbytes datasets accelerate
python scripts\train_qlora_sft.py --model Qwen/Qwen2.5-Coder-1.5B-Instruct --dataset .cache\sft_traces.jsonl
```

### 7. Run the Sandboxed Systems Engineering Agent (Track D)
Point to any OpenAI-compatible local server (Ollama, `llama.cpp`, vLLM) or evaluate trajectories:
```powershell
python -m src.agent.loop --base-url http://localhost:11434/v1 --model qwen2.5-coder:3b --task "Write a safe C ring buffer and verify it compiles with gcc -Wall -Wextra -Werror"
```

---

## Core Scientific Papers Implemented
- `1910.07467` **RMSNorm** | `2002.05202` **SwiGLU** | `2104.09864` **RoPE** | `2305.13245` **GQA** | `2307.08691` **FlashAttention-2**
- `2203.15556` **Chinchilla** | `2401.00448` **Beyond Chinchilla** | `2404.06395` **MiniCPM / WSD** | `2410.05192` **Understanding WSD**
- `2107.06499` **MinHash Deduplication** | `2306.11644` **Textbooks Are All You Need (Phi-1)** | `2403.08763` **CPT Replay**
- `2106.09685` **LoRA** | `2305.14314` **QLoRA** | `2402.03300` **GRPO** | `2501.12948` **DeepSeek-R1** | `2503.20783` **Dr. GRPO** | `2503.14476` **DAPO**
- `2203.14465` **STaR** | `2312.06585` **ReST$^{EM}$** | `2210.03629` **ReAct** | `2303.11366` **Reflexion** | `2405.15793` **SWE-agent (ACI)** | `2409.16165` **EnIGMA** | `2408.08926` **Cybench**
