"""The Core Loop: Give a model held-out tasks -> run safely -> cluster failures -> measure retries & repeatability.

Supports:
  1. OpenAI-compatible local server (Ollama / vLLM / llama.cpp) via `--base-url` + `--model`
  2. Local QLoRA adapter via `--hf-adapter`
  3. Pre-generated candidate JSONL via `--submissions`
  4. Reference sanity check via `--oracle`
  5. Repeatability trials (`--trials N`), regression tracking, 6-way failure clustering,
     targeted feedback (`--agent-retries K`), and zero-leakage integrity audit (`--audit-integrity`).
"""

from __future__ import annotations

import argparse
import json
import re
import statistics
import sys
import urllib.request
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.live_feed import emit_live_event
from src.agent.rag import BM25Index
from src.rl.verifiers import VerifyResult, generate_random_cases, verify_c_solution

_CODE_BLOCK_RE = re.compile(r"```(?:c|C)?\s*\n([\s\S]*?)```")
_SOL_LINE_RE = re.compile(r"/work/solution\.c:(\d+):")

FAILURE_CLUSTERS = (
    "syntax_error",
    "wrong_signature",
    "memory_error",
    "edge_case",
    "algorithmic_error",
    "timeout",
)

SYSTEM_MSG = (
    "You are a C11 systems engineer. Output ONLY a single ```c ... ``` block "
    "implementing the requested function(s) with no main(), no printf/puts, "
    "and zero warnings under -Wall -Wextra -Werror."
)


def extract_c_code(reply: str) -> str:
    m = _CODE_BLOCK_RE.search(reply)
    if m:
        return m.group(1).strip() + "\n"
    cleaned = re.sub(r"^\s*```(?:c|C)?\s*\n?", "", reply)
    cleaned = re.sub(r"\n?```\s*$", "", cleaned)
    return cleaned.strip() + "\n"


def classify_failure(stage: str, stderr: str) -> str:
    """Cluster any non-passing outcome into one of 6 mutually exclusive diagnostic categories."""
    low = (stderr or "").lower()
    if stage == "run_timeout" or "timed out" in low:
        return "timeout"
    if stage == "rejected_unsafe_code" and "main()" in low:
        return "wrong_signature"
    if stage == "compile_error":
        sig_markers = (
            "conflicting types for",
            "undefined reference to",
            "too few arguments to function",
            "too many arguments to function",
            "incompatible type for argument",
            "redefinition of",
        )
        if any(m in low for m in sig_markers):
            return "wrong_signature"
        return "syntax_error"
    mem_markers = (
        "addresssanitizer",
        "undefinedbehaviorsanitizer",
        "runtime error:",
        "stack-buffer-overflow",
        "heap-buffer-overflow",
        "use-after-free",
        "null pointer",
        "shift exponent",
        "signed integer overflow",
        "division by zero",
        "sigsegv",
        "segmentation fault",
    )
    if any(m in low for m in mem_markers):
        return "memory_error"
    if stage in ("test_failed", "output_mismatch"):
        edge_re = re.compile(
            r"\b(?:null|empty|odd|cap|uint(?:32|64)_max|int(?:32|64)_(?:min|max)|size_max|65536|256)\b"
            r"|==\s*0(?![0-9a-fx])|,\s*0\s*[,)]|\"\"|trunc|overflow|!trim_ascii_copy|!safe_sub|!align_up|slice_in_bounds\(100,\s*100,\s*0\)"
        )
        if edge_re.search(low):
            return "edge_case"
        return "algorithmic_error"
    return "algorithmic_error"


def format_numbered_code(code: str, stderr: str) -> str:
    hit_lines = {int(m.group(1)) for m in _SOL_LINE_RE.finditer(stderr or "")}
    lines = (code or "").splitlines()
    out = []
    for i, ln in enumerate(lines[:80], 1):
        mark = "-->" if i in hit_lines else "   "
        out.append(f"{mark} {i:2d} | {ln}")
    return "\n".join(out)


def build_targeted_feedback(code: str, res: VerifyResult, task_prompt: str) -> tuple[str, str]:
    """Produce structured, line-numbered diagnostic feedback tailored to the failure cluster."""
    cluster = classify_failure(res.stage, res.stderr)
    numbered = format_numbered_code(code, res.stderr)
    err_txt = (res.stderr or res.stage or "failed")[:900].strip()

    guidance = {
        "syntax_error": (
            "DIAGNOSIS [syntax_error]: Missing C11 header or strict -Werror compiler warning.\n"
            "Fix: Include exact standard headers needed (<stdint.h>, <stdbool.h>, <stddef.h>, <stdlib.h>, <string.h>, <limits.h>) "
            "and fix every error/warning on the marked `-->` line(s)."
        ),
        "wrong_signature": (
            "DIAGNOSIS [wrong_signature]: Signature mismatch or forbidden `main()` definition.\n"
            "Fix: Match the EXACT function name, return type, and parameter types from the prompt. Do NOT write `main()`."
        ),
        "memory_error": (
            "DIAGNOSIS [memory_error]: Runtime ASan/UBSan safety trap triggered on the marked `-->` line.\n"
            "Fix: Check for NULL/bounds before dereferencing, use unsigned/int64_t or pre-checks BEFORE signed overflow can occur, "
            "and guard shift counts (`p == 0 ? 0 : ...`, `n & 31u`)."
        ),
        "edge_case": (
            "DIAGNOSIS [edge_case]: Compiled cleanly, then failed a boundary/edge-case test assertion.\n"
            "Fix: Keep your valid headers and signature. Trace your code line-by-line on the EXACT failing input shown below "
            "(watch NULL, 0, empty inputs, max/min limits, odd lengths, truncation return codes, and `>=` vs `>`), then fix the branch."
        ),
        "algorithmic_error": (
            "DIAGNOSIS [algorithmic_error]: Compiled cleanly, then failed a core logic assertion or output check.\n"
            "Fix: Keep your headers/signature. Trace the failing assertion call step-by-step on your code below "
            "and verify bit order, endianness, sign/unsigned promotion, return convention, or loop bounds."
        ),
        "timeout": (
            "DIAGNOSIS [timeout]: Execution timed out (infinite loop or non-advancing loop cursor).\n"
            "Fix: Verify every loop variable strictly progresses toward its termination bound."
        ),
    }[cluster]

    msg = (
        f"Your previous attempt failed.\n"
        f"{guidance}\n\n"
        f"Error output:\n{err_txt}\n\n"
        f"Your previous solution.c (with line numbers):\n```c\n{numbered}\n```\n\n"
        f"Re-read the task and output ONLY the fixed ```c ... ``` block:\n{task_prompt}"
    )
    return cluster, msg


def verify_benchmark_integrity(root: Path = ROOT) -> dict[str, Any]:
    """Verify zero overlap between the 100 test tasks and training, candidate, RAG, and repair data."""
    tasks = json.loads((root / "benchmarks" / "tasks.json").read_text(encoding="utf-8"))
    train_tasks = [t for t in tasks if t.get("split") == "train"]
    test_tasks = [t for t in tasks if t.get("split") == "test"]
    train_ids = {t["id"] for t in train_tasks}
    test_ids = {t["id"] for t in test_tasks}

    issues: list[str] = []
    if len(test_ids) < 100:
        issues.append(f"Expected >= 100 test tasks, found {len(test_ids)}")
    id_overlap = sorted(train_ids & test_ids)
    if id_overlap:
        issues.append(f"Train/test ID overlap: {id_overlap}")

    norm = lambda s: re.sub(r"\s+", " ", s or "").strip()
    train_prompts = {norm(t["prompt"]) for t in train_tasks}
    train_oracles = {norm(t["oracle"]) for t in train_tasks}
    for t in test_tasks:
        if norm(t["prompt"]) in train_prompts:
            issues.append(f"Test prompt duplicates train prompt: {t['id']}")
        if norm(t["oracle"]) in train_oracles:
            issues.append(f"Test oracle duplicates train oracle: {t['id']}")

    # Audit RAG corpus (data/seed)
    seed_files = sorted((root / "data" / "seed").rglob("*")) if (root / "data" / "seed").is_dir() else []
    seed_txt = "\n".join(p.read_text(encoding="utf-8", errors="replace") for p in seed_files if p.is_file())
    seed_norm = norm(seed_txt)
    for t in test_tasks:
        if t["id"] in seed_txt:
            issues.append(f"Test task ID found in RAG data/seed: {t['id']}")
        if len(norm(t["oracle"])) > 40 and norm(t["oracle"]) in seed_norm:
            issues.append(f"Test oracle found in RAG data/seed: {t['id']}")
        m = re.search(r"`[a-zA-Z_][a-zA-Z0-9_\s\*]+\s+([a-zA-Z_][a-zA-Z0-9_]*)\s*\(", t["prompt"])
        if m and re.search(r"\b" + re.escape(m.group(1)) + r"\s*\(", seed_txt):
            issues.append(f"Test function '{m.group(1)}' found in RAG data/seed: {t['id']}")

    # Audit cached candidate/SFT/repair files if present
    cache_checked: dict[str, int] = {}
    for rel in (".cache/candidates.jsonl", ".cache/sft_traces.jsonl"):
        fp = root / rel
        if fp.is_file():
            rows = 0
            for ln in fp.read_text(encoding="utf-8", errors="replace").splitlines():
                if not ln.strip():
                    continue
                rows += 1
                tid = json.loads(ln).get("task_id", "")
                if tid in test_ids:
                    issues.append(f"Holdout test task {tid} leaked into {rel}")
            cache_checked[rel] = rows

    # Audit training/candidate scripts enforce split == "train"
    for rel in ("scripts/make_candidates.py", "scripts/rest_em_loop.py", "scripts/train_grpo.py"):
        fp = root / rel
        if fp.is_file():
            txt = fp.read_text(encoding="utf-8")
            if '== "train"' not in txt and "== split" not in txt:
                issues.append(f"Script {rel} does not visibly filter split == 'train'")

    return {
        "ok": len(issues) == 0,
        "train_count": len(train_ids),
        "test_count": len(test_ids),
        "seed_files_checked": len([p for p in seed_files if p.is_file()]),
        "cache_files_checked": cache_checked,
        "issues": issues,
    }


def query_model_chat(
    base_url: str,
    model: str,
    messages: list[dict[str, str]],
    temperature: float = 0.0,
    seed: int | None = None,
) -> str:
    url = base_url.rstrip("/") + "/chat/completions"
    payload: dict[str, Any] = {
        "model": model,
        "temperature": temperature,
        "max_tokens": 512,
        "messages": messages,
    }
    if seed is not None:
        payload["seed"] = int(seed)
    req = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=120) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    return extract_c_code(data["choices"][0]["message"]["content"])


def query_model_c(
    base_url: str,
    model: str,
    prompt: str,
    temperature: float = 0.0,
    seed: int | None = None,
) -> str:
    return query_model_chat(
        base_url,
        model,
        [
            {"role": "system", "content": SYSTEM_MSG},
            {"role": "user", "content": prompt},
        ],
        temperature=temperature,
        seed=seed,
    )


def _verify_task(code: str, t: dict[str, Any], allow_local_unsafe: bool) -> VerifyResult:
    if not code:
        return VerifyResult(False, 0.0, False, "missing", "", "Empty solution", 1, "none")
    res = verify_c_solution(
        code,
        t["harness"],
        expected_stdout=t.get("expected_stdout"),
        allow_local_unsafe=allow_local_unsafe,
        forbidden_calls=t.get("forbidden_calls", ()),
        require_sanitizers=not allow_local_unsafe,
    )
    if res.passed and t.get("case_generator") and t.get("stdin_harness"):
        res = verify_c_solution(
            code,
            t["stdin_harness"],
            test_cases=generate_random_cases(t["case_generator"], n=6),
            allow_local_unsafe=allow_local_unsafe,
            forbidden_calls=t.get("forbidden_calls", ()),
            require_sanitizers=not allow_local_unsafe,
        )
    return res


def _stage_rank(cluster: str) -> int:
    """Order severity: passed(4) > runtime edge/algo/mem(2-3) > syntax/signature/timeout(0-1)."""
    return {
        "passed": 4,
        "edge_case": 3,
        "algorithmic_error": 3,
        "memory_error": 2,
        "syntax_error": 1,
        "wrong_signature": 0,
        "timeout": 0,
    }.get(cluster, 1)


def run_single_trial(
    tasks: list[dict[str, Any]],
    *,
    oracle: bool = False,
    submissions: dict[str, str] | None = None,
    base_url: str | None = None,
    model: str | None = None,
    hf_infer_fn: Any = None,
    use_rag: bool = False,
    agent_retries: int = 0,
    temperature: float = 0.0,
    seed: int | None = None,
    allow_local_unsafe: bool = False,
    trial_num: int = 1,
    total_trials: int = 1,
) -> dict[str, Any]:
    rag_index = BM25Index.from_directory(ROOT / "data" / "seed") if use_rag else None
    results: list[dict[str, Any]] = []
    tier_pass: dict[int, int] = defaultdict(int)
    tier_total: dict[int, int] = defaultdict(int)
    passed_final = 0
    passed_attempt_1 = 0
    fixed_by_feedback = 0
    regressed_after_retry: list[str] = []
    stage_regressed_tasks: list[str] = []
    attempts_hist: Counter[str] = Counter()
    init_clusters: Counter[str] = Counter()
    final_clusters: Counter[str] = Counter()
    recovery_by_cluster: dict[str, dict[str, int]] = {
        c: {"total_failed_first": 0, "fixed": 0} for c in FAILURE_CLUSTERS
    }
    recovery_by_stage: dict[str, dict[str, int]] = defaultdict(lambda: {"total_failed_first": 0, "fixed": 0})
    code_by_id: dict[str, str] = {}

    for idx, t in enumerate(tasks, 1):
        tid = t["id"]
        tier = int(t["tier"])
        tier_total[tier] += 1
        prompt = t["prompt"]
        if rag_index is not None:
            notes = "\n\n".join(chunk.text for _, chunk in rag_index.search(prompt, top_k=3))
            if notes:
                prompt = f"Reference notes:\n{notes}\n\nTask:\n{prompt}"

        attempt_history: list[dict[str, Any]] = []
        final_res: VerifyResult | None = None
        code = ""

        if oracle or submissions is not None:
            code = t["oracle"] if oracle else submissions.get(tid, "")
            final_res = _verify_task(code, t, allow_local_unsafe)
            cl = "passed" if final_res.passed else classify_failure(final_res.stage, final_res.stderr)
            attempt_history.append({
                "attempt": 1,
                "stage": final_res.stage,
                "failure_cluster": cl,
                "passed": final_res.passed,
                "stderr_head": (final_res.stderr or "").splitlines()[0][:180] if final_res.stderr else "",
            })
        else:
            messages: list[dict[str, str]] = [
                {"role": "system", "content": SYSTEM_MSG},
                {"role": "user", "content": prompt},
            ]
            max_attempts = 1 + max(0, int(agent_retries))
            for att in range(1, max_attempts + 1):
                emit_live_event(
                    "final_eval" if att == 1 else "repair",
                    f"[Trial {trial_num}/{total_trials}] {tid} ({idx}/{len(tasks)}) · Attempt {att}/{max_attempts}",
                    task_id=tid,
                    progress=idx,
                    total=len(tasks),
                )
                print(f"[eval T{trial_num}] {tid} ({idx}/{len(tasks)}) attempt {att}/{max_attempts}...", flush=True)
                try:
                    if hf_infer_fn is not None:
                        code = hf_infer_fn(messages)
                    else:
                        t_att = temperature if att == 1 else max(0.2, temperature)
                        code = query_model_chat(base_url or "", model or "", messages, temperature=t_att, seed=(seed + att - 1) if seed is not None else None)
                except Exception as exc:
                    print(f"[eval]   warn: {tid} query failed ({exc})", flush=True)
                    code = ""

                v_res = _verify_task(code, t, allow_local_unsafe)
                cl = "passed" if v_res.passed else classify_failure(v_res.stage, v_res.stderr)
                err_head = (v_res.stderr or "").splitlines()[0][:180] if v_res.stderr else ""
                attempt_history.append({
                    "attempt": att,
                    "stage": v_res.stage,
                    "failure_cluster": cl,
                    "passed": v_res.passed,
                    "stderr_head": err_head,
                })
                final_res = v_res
                if v_res.passed or att == max_attempts:
                    break
                _, fb_prompt = build_targeted_feedback(code, v_res, prompt)
                # Keep system + original prompt + latest failed attempt + targeted diagnostic (prevents multi-turn anchor loops)
                messages = [
                    {"role": "system", "content": SYSTEM_MSG},
                    {"role": "user", "content": fb_prompt},
                ]

        assert final_res is not None
        first = attempt_history[0]
        last = attempt_history[-1]
        p1 = bool(first["passed"])
        pf = bool(final_res.passed)
        helped = (not p1) and pf
        regressed = p1 and (not pf)
        stage_regressed = any(
            _stage_rank(attempt_history[i]["failure_cluster"]) < _stage_rank(attempt_history[i - 1]["failure_cluster"])
            for i in range(1, len(attempt_history))
        )
        if regressed:
            regressed_after_retry.append(tid)
        if stage_regressed:
            stage_regressed_tasks.append(tid)

        attempts_used = len(attempt_history)
        if p1:
            passed_attempt_1 += 1
        else:
            init_cl = first["failure_cluster"]
            init_clusters[init_cl] += 1
            recovery_by_cluster[init_cl]["total_failed_first"] += 1
            recovery_by_stage[first["stage"]]["total_failed_first"] += 1
            if pf:
                recovery_by_cluster[init_cl]["fixed"] += 1
                recovery_by_stage[first["stage"]]["fixed"] += 1

        if pf:
            passed_final += 1
            tier_pass[tier] += 1
            attempts_hist[str(attempts_used)] += 1
            if helped:
                fixed_by_feedback += 1
        else:
            final_clusters[last["failure_cluster"]] += 1
            attempts_hist["failed"] += 1

        code_by_id[tid] = code
        results.append({
            "task_id": tid,
            "tier": tier,
            "passed": pf,
            "passed_attempt_1": p1,
            "feedback_helped": helped,
            "regressed_after_retry": regressed,
            "stage_regressed": stage_regressed,
            "attempts_used": attempts_used,
            "initial_stage": first["stage"],
            "initial_cluster": first["failure_cluster"],
            "final_cluster": last["failure_cluster"],
            "stage": final_res.stage,
            "reward": final_res.reward,
            "sandbox": final_res.sandbox,
            "stderr": (final_res.stderr or "")[:500],
            "attempt_history": attempt_history,
        })

    total_n = max(1, len(tasks))
    by_tier = {
        str(k): {"passed": tier_pass[k], "total": tier_total[k]}
        for k in sorted(tier_total)
    }
    return {
        "trial": trial_num,
        "seed": seed,
        "passed": passed_final,
        "total": len(tasks),
        "pass_rate_pct": round(100.0 * passed_final / total_n, 1),
        "by_tier": by_tier,
        "feedback_metrics": {
            "agent_retries": agent_retries,
            "early_stop_on_pass": True,
            "attempt_1_passed": passed_attempt_1,
            "attempt_1_pct": round(100.0 * passed_attempt_1 / total_n, 1),
            "final_passed": passed_final,
            "final_pct": round(100.0 * passed_final / total_n, 1),
            "fixed_by_feedback": fixed_by_feedback,
            "regressed_after_retry": len(regressed_after_retry),
            "regressed_tasks": regressed_after_retry,
            "stage_regressions": len(stage_regressed_tasks),
            "stage_regressed_tasks": stage_regressed_tasks,
            "attempts_histogram": dict(attempts_hist),
            "initial_failure_clusters": dict(init_clusters),
            "final_failure_clusters": dict(final_clusters),
            "recovery_by_cluster": {k: v for k, v in recovery_by_cluster.items() if v["total_failed_first"] > 0},
            "recovery_by_initial_stage": dict(recovery_by_stage),
        },
        "results": results,
        "_code_by_id": code_by_id,
    }


def evaluate_holdout(
    tasks: list[dict[str, Any]],
    code_by_id: dict[str, str],
    allow_local_unsafe: bool = False,
) -> dict[str, Any]:
    """Backwards-compatible single-shot submission evaluator."""
    rep = run_single_trial(tasks, submissions=code_by_id, allow_local_unsafe=allow_local_unsafe)
    rep.pop("_code_by_id", None)
    return rep


def _build_hf_infer_fn(adapter_dir: str, base_hf_model: str):
    import torch
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

    bnb = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_use_double_quant=True, bnb_4bit_compute_dtype=torch.bfloat16)
    tok = AutoTokenizer.from_pretrained(adapter_dir, use_fast=True)
    base_m = AutoModelForCausalLM.from_pretrained(base_hf_model, quantization_config=bnb, device_map="auto", dtype=torch.bfloat16, use_kernels=False)
    model = PeftModel.from_pretrained(base_m, adapter_dir)
    model.eval()

    def infer(messages: list[dict[str, str]]) -> str:
        text = tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        inp = tok(text, return_tensors="pt").to(model.device)
        with torch.no_grad():
            out_ids = model.generate(**inp, max_new_tokens=512, do_sample=False)
        reply = tok.decode(out_ids[0][inp["input_ids"].shape[1]:], skip_special_tokens=True)
        return extract_c_code(reply)

    return infer


def main() -> None:
    parser = argparse.ArgumentParser(description="Held-out coding eval loop with retry telemetry, failure clustering & repeatability.")
    parser.add_argument("--tasks", default=str(ROOT / "benchmarks" / "tasks.json"))
    parser.add_argument("--split", choices=["test", "train", "all"], default="test")
    parser.add_argument("--limit", type=int, default=0, help="Optional cap on number of tasks (0 = all)")
    parser.add_argument("--base-url", help="OpenAI-compatible endpoint (e.g. http://localhost:11434/v1)")
    parser.add_argument("--model", help="Model name for --base-url")
    parser.add_argument("--hf-adapter", help="Path to local QLoRA adapter (e.g. .cache/lora_out/adapter)")
    parser.add_argument("--base-hf-model", default="Qwen/Qwen2.5-Coder-1.5B-Instruct")
    parser.add_argument("--submissions", help="JSONL with {'task_id': ..., 'code': ...}")
    parser.add_argument("--oracle", action="store_true")
    parser.add_argument("--allow-local-unsafe", action="store_true")
    parser.add_argument("--use-rag", action="store_true", help="Prepend top-3 BM25 reference notes from data/seed before each prompt")
    parser.add_argument("--agent-retries", type=int, default=0, help="Self-repair retries using Docker gcc/UBSan/test feedback")
    parser.add_argument("--trials", type=int, default=1, help="Number of independent evaluation trials for repeatability")
    parser.add_argument("--temperature", type=float, default=0.0, help="Sampling temperature for initial attempt")
    parser.add_argument("--seed", type=int, default=42, help="Base seed (incremented per trial)")
    parser.add_argument("--audit-integrity", action="store_true", help="Verify zero benchmark leakage and exit")
    parser.add_argument("--generate-only", help="Save generated submissions JSONL here and exit without running Docker")
    parser.add_argument("--output", default=str(ROOT / ".cache" / "eval_latest.json"))
    parser.add_argument("--compare", help="Optional baseline JSON report to compute Before vs After delta")
    args = parser.parse_args()

    integrity = verify_benchmark_integrity(ROOT)
    if args.audit_integrity:
        print(json.dumps(integrity, indent=2))
        if not integrity["ok"]:
            raise SystemExit(1)
        return
    if not integrity["ok"]:
        raise SystemExit(f"Benchmark integrity check failed: {integrity['issues']}")

    all_tasks = json.loads(Path(args.tasks).read_text(encoding="utf-8"))
    tasks = [t for t in all_tasks if args.split == "all" or t.get("split", "test") == args.split]
    if args.limit and args.limit > 0:
        tasks = tasks[:args.limit]

    submissions_map: dict[str, str] | None = None
    hf_infer_fn = None

    if args.submissions:
        submissions_map = {}
        for line in Path(args.submissions).read_text(encoding="utf-8").splitlines():
            if line.strip():
                row = json.loads(line)
                submissions_map[row["task_id"]] = extract_c_code(row["code"])
    elif args.hf_adapter:
        hf_infer_fn = _build_hf_infer_fn(args.hf_adapter, args.base_hf_model)
    elif not args.oracle and not (args.base_url and args.model):
        raise SystemExit("Pass --oracle, --submissions <jsonl>, --hf-adapter <dir>, or --base-url + --model")

    if args.generate_only:
        if hf_infer_fn is None and not (args.base_url and args.model):
            raise SystemExit("--generate-only requires --hf-adapter or --base-url + --model")
        rag_index = BM25Index.from_directory(ROOT / "data" / "seed") if args.use_rag else None
        sub_out = Path(args.generate_only)
        sub_out.parent.mkdir(parents=True, exist_ok=True)
        with sub_out.open("w", encoding="utf-8") as f:
            for idx, t in enumerate(tasks, 1):
                prompt = t["prompt"]
                if rag_index is not None:
                    notes = "\n\n".join(chunk.text for _, chunk in rag_index.search(prompt, top_k=3))
                    if notes:
                        prompt = f"Reference notes:\n{notes}\n\nTask:\n{prompt}"
                msgs = [{"role": "system", "content": SYSTEM_MSG}, {"role": "user", "content": prompt}]
                code = hf_infer_fn(msgs) if hf_infer_fn is not None else query_model_chat(args.base_url, args.model, msgs, temperature=args.temperature, seed=args.seed)
                f.write(json.dumps({"task_id": t["id"], "code": code}, ensure_ascii=False) + "\n")
                print(f"[generate-only] {t['id']} ({idx}/{len(tasks)})", flush=True)
        return

    trial_reports: list[dict[str, Any]] = []
    n_trials = max(1, int(args.trials))
    for tr in range(1, n_trials + 1):
        rep = run_single_trial(
            tasks,
            oracle=args.oracle,
            submissions=submissions_map,
            base_url=args.base_url,
            model=args.model,
            hf_infer_fn=hf_infer_fn,
            use_rag=args.use_rag,
            agent_retries=args.agent_retries,
            temperature=args.temperature,
            seed=args.seed + tr - 1,
            allow_local_unsafe=args.allow_local_unsafe,
            trial_num=tr,
            total_trials=n_trials,
        )
        rep.pop("_code_by_id", None)
        trial_reports.append(rep)
        fm = rep["feedback_metrics"]
        print(
            f"\n--- Trial {tr}/{n_trials} ({args.split}): "
            f"Attempt 1 = {fm['attempt_1_passed']}/{rep['total']} ({fm['attempt_1_pct']}%) -> "
            f"Final = {rep['passed']}/{rep['total']} ({rep['pass_rate_pct']}%) "
            f"[+{fm['fixed_by_feedback']} fixed, -{fm['regressed_after_retry']} regressed, "
            f"stage_regressions={fm['stage_regressions']}] ---"
        )

    final_report = dict(trial_reports[-1])
    final_report["integrity_audit"] = integrity
    if n_trials > 1:
        p1_pcts = [r["feedback_metrics"]["attempt_1_pct"] for r in trial_reports]
        fin_pcts = [r["pass_rate_pct"] for r in trial_reports]
        fixed_cnts = [r["feedback_metrics"]["fixed_by_feedback"] for r in trial_reports]
        regr_cnts = [r["feedback_metrics"]["regressed_after_retry"] for r in trial_reports]
        pass_counts: Counter[str] = Counter()
        for r in trial_reports:
            for item in r["results"]:
                if item["passed"]:
                    pass_counts[item["task_id"]] += 1
        all_ids = [t["id"] for t in tasks]
        always_pass = [tid for tid in all_ids if pass_counts[tid] == n_trials]
        always_fail = [tid for tid in all_ids if pass_counts[tid] == 0]
        flaky = {tid: pass_counts[tid] for tid in all_ids if 0 < pass_counts[tid] < n_trials}

        final_report["trials_summary"] = {
            "trials": n_trials,
            "temperature": args.temperature,
            "pass_at_1_runs_pct": p1_pcts,
            "pass_at_1_mean_pct": round(statistics.mean(p1_pcts), 2),
            "pass_at_1_stdev_pct": round(statistics.stdev(p1_pcts), 2),
            "final_runs_pct": fin_pcts,
            "final_mean_pct": round(statistics.mean(fin_pcts), 2),
            "final_stdev_pct": round(statistics.stdev(fin_pcts), 2),
            "final_min_pct": min(fin_pcts),
            "final_max_pct": max(fin_pcts),
            "fixed_by_feedback_runs": fixed_cnts,
            "fixed_by_feedback_mean": round(statistics.mean(fixed_cnts), 2),
            "regressed_after_retry_runs": regr_cnts,
            "always_passed_count": len(always_pass),
            "always_failed_count": len(always_fail),
            "flaky_count": len(flaky),
            "flaky_tasks": flaky,
        }
        final_report["all_trials"] = [
            {
                "trial": r["trial"],
                "seed": r["seed"],
                "passed": r["passed"],
                "total": r["total"],
                "pass_rate_pct": r["pass_rate_pct"],
                "feedback_metrics": r["feedback_metrics"],
            }
            for r in trial_reports
        ]

    emit_live_event(
        "final_eval",
        f"Eval done: {final_report['passed']}/{final_report['total']} ({final_report['pass_rate_pct']}%)",
        status="done",
        progress=final_report["total"],
        total=final_report["total"],
    )
    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(final_report, indent=2), encoding="utf-8")

    fm = final_report["feedback_metrics"]
    print(f"\n=== Held-Out Eval ({args.split}): {final_report['passed']}/{final_report['total']} ({final_report['pass_rate_pct']}%) ===")
    for t, counts in final_report["by_tier"].items():
        print(f"  Tier {t}: {counts['passed']}/{counts['total']}")
    print(
        f"  Feedback Impact: Attempt 1 = {fm['attempt_1_passed']}/{final_report['total']} ({fm['attempt_1_pct']}%) "
        f"| Fixed = +{fm['fixed_by_feedback']} | Regressed = -{fm['regressed_after_retry']} "
        f"(stage regressions: {fm['stage_regressions']}) | Hist = {fm['attempts_histogram']}"
    )
    print(f"  Final Failure Clusters:   {fm['final_failure_clusters']}")
    if fm["recovery_by_cluster"]:
        print(f"  Recovery by Cluster:      {fm['recovery_by_cluster']}")
    if "trials_summary" in final_report:
        ts = final_report["trials_summary"]
        print(
            f"\n=== Repeatability ({ts['trials']} trials, temp={ts['temperature']}) ===\n"
            f"  Attempt 1 mean: {ts['pass_at_1_mean_pct']}% +/- {ts['pass_at_1_stdev_pct']}% {ts['pass_at_1_runs_pct']}\n"
            f"  Final mean:     {ts['final_mean_pct']}% +/- {ts['final_stdev_pct']}% (min={ts['final_min_pct']}%, max={ts['final_max_pct']}%) {ts['final_runs_pct']}\n"
            f"  Feedback fixed: mean {ts['fixed_by_feedback_mean']} {ts['fixed_by_feedback_runs']} | Regressed: {ts['regressed_after_retry_runs']}\n"
            f"  Cross-trial consistency: always_pass={ts['always_passed_count']}, flaky={ts['flaky_count']}, always_fail={ts['always_failed_count']}"
        )

    if args.compare:
        base = json.loads(Path(args.compare).read_text(encoding="utf-8"))
        delta = round(final_report["pass_rate_pct"] - float(base.get("pass_rate_pct", 0.0)), 1)
        sign = "+" if delta >= 0 else ""
        print(f"\n=== Before vs After ===\n  Baseline: {base.get('pass_rate_pct', 0.0)}% -> Current: {final_report['pass_rate_pct']}% ({sign}{delta}%)")


if __name__ == "__main__":
    main()
