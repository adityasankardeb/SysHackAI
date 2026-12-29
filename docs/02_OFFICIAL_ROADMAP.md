# Official Systems Engineering & AI Training Roadmap (Zero → Hacker Level)

> **Primary Goal:** Build a useful systems-engineering coding assistant via **Track C** (QLoRA + `Dr. GRPO` compiler-verified RL on `Qwen2.5-Coder-1.5B/3B`), measured **before vs after** on the **held-out `test` split** (`scripts/eval_coder_loop.py`) inside a locked-down container. **Track A** remains a small from-scratch educational lab for LLM internals.

This roadmap aligns **authoritative university/community systems curricula** with the **AI training stages** used to build a genuinely capable systems engineering agent.

---

## Phase Map: Human Curriculum ↔ AI Capability Ladder

| Tier | Systems Engineering Curriculum (Official Sources) | AI Data & Labs | Verifiable AI Milestone |
| :--- | :--- | :--- | :--- |
| **Tier 0: Foundations** | • **The Missing Semester (MIT)** — shell, Git, piping, tooling<br>• **K&R C** (*The C Programming Language*) — syntax, types, I/O<br>• **POSIX / man(1)(2)(3)** — files, exit codes, streams | CLI docs, POSIX specs, clean C utilities, compiler error→fix pairs | Writes small Unix tools (`my_wc`, endianness swap, safe string ops) compiling cleanly under `-Wall -Wextra -Werror` |
| **Tier 1: Systems Programming** | • **TeachYourselfCS (Systems track)**<br>• **CS:APP** (Bryant & O'Hallaron) — data representation, stack frames, caching, linking, virtual memory, processes, signals, `malloc`<br>• **OSTEP** (*Operating Systems: Three Easy Pieces*) | Allocator implementations, ring buffers, thread pools, ELF/PE notes, TCP/HTTP parsing exercises | Implements arena/bump allocator, lock-safe ring buffer, mini HTTP request parser, passes deterministic test suites |
| **Tier 2: Internals & Performance** | • **MIT 6.1810 (`xv6`)** — traps, page tables, Copy-on-Write, scheduling, concurrency, journaling FS<br>• **Systems Performance** (Brendan Gregg) — `perf`, `strace`, `gdb`, flame graphs, eBPF | Kernel/OS textbooks, profiling traces, assembly snippets (x86-64/ARM64/RISC-V), deadlock & UB debugging traces | Diagnoses segfaults, integer overflows, alignment bugs, and performance bottlenecks using structured tool observations |
| **Tier 3: Hacker-Level Security (Defensive & Authorized Labs)** | • **pwn.college (ASU)** — program interaction, assembly, memory errors, mitigations (Canary, PIE, DEP/NX, ASLR, RELRO), kernel security<br>• **Linux Kernel Development** (Robert Love) — `task_struct`, SLUB, VFS, RCU, LKMs<br>• **OSS-Fuzz / Syzkaller** — fuzzing & patch verification | Before/after vulnerability patch diffs, sanitizer reports (ASan/UBSan), fuzzing harnesses, authorized CTF subtask writeups (Cybench style) | Audits C code for buffer overflow / integer wrap / command injection, writes clean patches & regression tests, solves isolated local lab challenges |

---

## End-to-End Execution Order

### Stage 0 — Environment Isolation (Protect Drive `C:\`)
1. Run `.\scripts\activate_env.ps1` so all caches (`PIP_CACHE_DIR`, `HF_HOME`, `TORCH_HOME`, `TEMP`) live under `E:\SysHackAI\.cache`.
2. Create `E:\SysHackAI\.venv` and install PyTorch (CUDA wheel matching your driver) + optional QLoRA stack (`transformers`, `peft`, `bitsandbytes`, `datasets`).
3. Verify `python -m pytest` (or `python -m unittest discover -s tests`) passes 100%.

### Stage 1 — Track A: True From-Scratch AI Lab (Learn Every Primitive)
1. Train the **byte-level BPE tokenizer** from scratch on `data/seed/`.
2. Run **scientific ablations** on the `ablation` preset (~6M params):
   - Baseline (GELU + LayerNorm + Learned Pos) vs. Modern (SwiGLU + RMSNorm + RoPE + GQA)
   - Cosine decay vs. WSD schedule
3. Train the **`nano` (~18M)** or **`small` (~48M)** model on curated Tier 0–3 corpora (download permissive/public texts like `xv6`, POSIX docs, GNU docs, C reference repos into `E:\SysHackAI\data\raw`).
4. Record every run in `docs/03_EXPERIMENT_LOG.md`.

### Stage 2 — Track B: Curate & Deduplicate High-Quality Systems Data
1. Run `src/data/dedup.py` (exact SHA-256 + MinHash LSH Jaccard dedup).
2. Run `src/data/filter.py` (quality/educational scoring inspired by *Textbooks Are All You Need*).
3. Mix with **15–20% general code/text replay** using `src/data/mixer.py` to prevent catastrophic forgetting.
4. Keep a **strictly held-out evaluation split** (contamination check against `benchmarks/tasks.json`).

### Stage 3 — Track C: Specialize an Open Coding Model (QLoRA + RLVR)
1. **Baseline Evaluation:** Measure an unmodified model (`Qwen2.5-Coder-1.5B-Instruct` or `3B-Instruct` / local Ollama model) on `benchmarks/run_bench.py`.
2. **SFT via QLoRA (4-bit NF4):** Run `scripts/train_qlora_sft.py` on curated systems engineering + debugging trajectories (fits comfortably on RTX 4050 6 GiB VRAM).
3. **ReST$^{EM}$ / STaR Bootstrapping:** Run `scripts/rest_em_loop.py` — sample solutions, verify with `gcc` + unit tests, keep passing traces, re-SFT.
4. **Dr. GRPO / DAPO (RLVR):** Use `src/rl/grpo.py` + `src/rl/verifiers.py` so the model optimizes directly against real compiler/test/sanitizer rewards (use WSL2/Docker for Linux-native `xv6`, `gdb`, `strace`, ASan, and pwn.college-style local labs).

### Stage 4 — Track D: Interactive Agent Harness (ACI)
1. Run `src/agent/loop.py` with the constrained **Agent-Computer Interface** (`src/agent/aci.py`) and local **BM25 RAG** (`src/agent/rag.py`).
2. Save all agent trajectories to `logs/trajectories.jsonl`.
3. Feed verified winning trajectories back into Stage 3 (continuous self-improvement loop).

### Stage 5 — Move to Linux Sandbox (WSL2 / Docker) for Tier 2–3
- Install Ubuntu in WSL2 (pointing its virtual disk to `E:\` if possible to keep `C:\` free!).
- Add `clang`/`gcc` with `-fsanitize=address,undefined`, `gdb`, `strace`, `perf`, `readelf`, `objdump`, `qemu-system-riscv64` (for `xv6`!), and AFL++/libFuzzer for fuzzing tasks.
