"""The Core Loop: Give a model a held-out task -> run safely -> score honestly -> compare before vs after.

Supports:
  1. OpenAI-compatible local server (Ollama / vLLM / llama.cpp) via `--base-url` + `--model`
  2. Pre-generated candidate JSONL via `--submissions`
  3. Reference sanity check via `--oracle`
  4. Before-vs-After comparison via `--compare <baseline_report.json>`
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import urllib.request
from collections import defaultdict
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.live_feed import emit_live_event
from src.agent.rag import BM25Index
from src.rl.verifiers import generate_random_cases, verify_c_solution

_CODE_BLOCK_RE = re.compile(r"```(?:c|C)?\s*\n([\s\S]*?)```")


def extract_c_code(reply: str) -> str:
    m = _CODE_BLOCK_RE.search(reply)
    if m:
        return m.group(1).strip() + "\n"
    cleaned = re.sub(r"^\s*```(?:c|C)?\s*\n?", "", reply)
    cleaned = re.sub(r"\n?```\s*$", "", cleaned)
    return cleaned.strip() + "\n"


def query_model_chat(base_url: str, model: str, messages: list[dict[str, str]], temperature: float = 0.0) -> str:
    url = base_url.rstrip("/") + "/chat/completions"
    payload = {
        "model": model,
        "temperature": temperature,
        "max_tokens": 512,
        "messages": messages,
    }
    req = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=120) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    return extract_c_code(data["choices"][0]["message"]["content"])


def query_model_c(base_url: str, model: str, prompt: str, temperature: float = 0.0) -> str:
    return query_model_chat(
        base_url,
        model,
        [
            {
                "role": "system",
                "content": (
                    "You are a C11 systems engineer. Output ONLY a single ```c ... ``` block "
                    "implementing the requested function(s) with no main(), no printf/puts, and zero warnings under -Wall -Wextra -Werror."
                ),
            },
            {"role": "user", "content": prompt},
        ],
        temperature=temperature,
    )


def evaluate_holdout(
    tasks: list[dict[str, Any]],
    code_by_id: dict[str, str],
    allow_local_unsafe: bool = False,
) -> dict[str, Any]:
    results: list[dict[str, Any]] = []
    tier_pass: dict[int, int] = defaultdict(int)
    tier_total: dict[int, int] = defaultdict(int)
    passed = 0

    for t in tasks:
        tid = t["id"]
        tier = int(t["tier"])
        tier_total[tier] += 1
        code = code_by_id.get(tid, "")
        if not code:
            results.append({"task_id": tid, "tier": tier, "passed": False, "reward": 0.0, "stage": "missing"})
            continue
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
        if res.passed:
            passed += 1
            tier_pass[tier] += 1
        results.append({
            "task_id": tid,
            "tier": tier,
            "passed": res.passed,
            "reward": res.reward,
            "stage": res.stage,
            "sandbox": res.sandbox,
            "stderr": res.stderr[:400],
        })

    by_tier = {
        str(k): {"passed": tier_pass[k], "total": tier_total[k]}
        for k in sorted(tier_total)
    }
    return {
        "passed": passed,
        "total": len(tasks),
        "pass_rate_pct": round(100.0 * passed / max(1, len(tasks)), 1),
        "by_tier": by_tier,
        "results": results,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Held-out coding eval loop (Before vs After).")
    parser.add_argument("--tasks", default=str(ROOT / "benchmarks" / "tasks.json"))
    parser.add_argument("--split", choices=["test", "train", "all"], default="test")
    parser.add_argument("--base-url", help="OpenAI-compatible endpoint (e.g. http://localhost:11434/v1)")
    parser.add_argument("--model", help="Model name for --base-url")
    parser.add_argument("--hf-adapter", help="Path to local QLoRA adapter (e.g. .cache/lora_out/adapter)")
    parser.add_argument("--base-hf-model", default="Qwen/Qwen2.5-Coder-1.5B-Instruct")
    parser.add_argument("--submissions", help="JSONL with {'task_id': ..., 'code': ...}")
    parser.add_argument("--oracle", action="store_true")
    parser.add_argument("--allow-local-unsafe", action="store_true")
    parser.add_argument("--use-rag", action="store_true", help="Prepend top-3 BM25 reference notes from data/seed before each prompt")
    parser.add_argument("--agent-retries", type=int, default=0, help="If >0, allow model to read Docker gcc/UBSan stderr and self-repair")
    parser.add_argument("--generate-only", help="Save generated submissions JSONL here and exit without running Docker")
    parser.add_argument("--output", default=str(ROOT / ".cache" / "eval_latest.json"))
    parser.add_argument("--compare", help="Optional baseline JSON report to compute Before vs After delta")
    args = parser.parse_args()

    all_tasks = json.loads(Path(args.tasks).read_text(encoding="utf-8"))
    tasks = [t for t in all_tasks if args.split == "all" or t.get("split", "test") == args.split]

    if args.oracle:
        code_by_id = {t["id"]: t["oracle"] for t in tasks}
    elif args.submissions:
        code_by_id = {}
        for line in Path(args.submissions).read_text(encoding="utf-8").splitlines():
            if line.strip():
                row = json.loads(line)
                code_by_id[row["task_id"]] = extract_c_code(row["code"])
    elif args.hf_adapter:
        import torch
        from peft import PeftModel
        from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

        emit_live_event("final_eval", f"Loading trained LoRA adapter ({args.hf_adapter})...", progress=0, total=len(tasks))
        bnb = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_use_double_quant=True, bnb_4bit_compute_dtype=torch.bfloat16)
        tok = AutoTokenizer.from_pretrained(args.hf_adapter, use_fast=True)
        base_m = AutoModelForCausalLM.from_pretrained(args.base_hf_model, quantization_config=bnb, device_map="auto", dtype=torch.bfloat16, use_kernels=False)
        model = PeftModel.from_pretrained(base_m, args.hf_adapter)
        model.eval()
        rag_index = BM25Index.from_directory(ROOT / "data" / "seed") if args.use_rag else None
        code_by_id = {}
        sys_msg = "You are a C11 systems engineer. Output ONLY a single ```c ... ``` block implementing the requested function(s) with no main(), no printf/puts, and zero warnings under -Wall -Wextra -Werror."
        for idx, t in enumerate(tasks, 1):
            prompt = t["prompt"]
            if rag_index is not None:
                notes = "\n\n".join(chunk.text for _, chunk in rag_index.search(prompt, top_k=3))
                if notes:
                    prompt = f"Reference notes:\n{notes}\n\nTask:\n{prompt}"
            emit_live_event("final_eval", f"Evaluating trained model on {t['id']} ({idx}/{len(tasks)})...", task_id=t["id"], progress=idx, total=len(tasks))
            print(f"[eval-hf] Querying adapter on {t['id']}...", flush=True)
            text = tok.apply_chat_template([{"role": "system", "content": sys_msg}, {"role": "user", "content": prompt}], tokenize=False, add_generation_prompt=True)
            inp = tok(text, return_tensors="pt").to(model.device)
            with torch.no_grad():
                out_ids = model.generate(**inp, max_new_tokens=512, do_sample=False)
            reply = tok.decode(out_ids[0][inp["input_ids"].shape[1]:], skip_special_tokens=True)
            code_by_id[t["id"]] = extract_c_code(reply)
    elif args.base_url and args.model:
        rag_index = BM25Index.from_directory(ROOT / "data" / "seed") if args.use_rag else None
        code_by_id = {}
        for idx, t in enumerate(tasks, 1):
            prompt = t["prompt"]
            if rag_index is not None:
                notes = "\n\n".join(chunk.text for _, chunk in rag_index.search(prompt, top_k=3))
                if notes:
                    prompt = f"Reference notes:\n{notes}\n\nTask:\n{prompt}"
            emit_live_event("final_eval", f"Querying {args.model} on {t['id']} ({idx}/{len(tasks)})...", task_id=t["id"], progress=idx, total=len(tasks))
            print(f"[eval] Querying {args.model} on {t['id']}...", flush=True)
            try:
                code = query_model_c(args.base_url, args.model, prompt)
                sys_msg = (
                    "You are a C11 systems engineer. Output ONLY a single ```c ... ``` block "
                    "implementing the requested function(s) with no main(), no printf/puts, and zero warnings under -Wall -Wextra -Werror."
                )
                for r_idx in range(args.agent_retries):
                    v_res = verify_c_solution(
                        code,
                        t["harness"],
                        expected_stdout=t.get("expected_stdout"),
                        allow_local_unsafe=args.allow_local_unsafe,
                        forbidden_calls=t.get("forbidden_calls", ()),
                        require_sanitizers=not args.allow_local_unsafe,
                    )
                    if v_res.passed and t.get("case_generator") and t.get("stdin_harness"):
                        v_res = verify_c_solution(
                            code,
                            t["stdin_harness"],
                            test_cases=generate_random_cases(t["case_generator"], n=6),
                            allow_local_unsafe=args.allow_local_unsafe,
                            forbidden_calls=t.get("forbidden_calls", ()),
                            require_sanitizers=not args.allow_local_unsafe,
                        )
                    if v_res.passed:
                        break
                    err_txt = (v_res.stderr or v_res.stage or "failed")[:500]
                    emit_live_event("repair", f"Agent fixing {t['id']} (try {r_idx + 1}/{args.agent_retries}: {v_res.stage})...", task_id=t["id"], progress=idx, total=len(tasks))
                    code = query_model_chat(
                        args.base_url,
                        args.model,
                        [
                            {"role": "system", "content": sys_msg},
                            {"role": "user", "content": prompt},
                            {"role": "assistant", "content": f"```c\n{code}\n```"},
                            {"role": "user", "content": f"Your code failed ({v_res.stage}):\n{err_txt}\n\nFix the error and output ONLY one ```c ... ``` block."},
                        ],
                        temperature=0.2,
                    )
                code_by_id[t["id"]] = code
            except Exception as exc:
                print(f"[eval]   warn: {t['id']} failed/timed out ({exc})", flush=True)
                code_by_id[t["id"]] = ""
    else:
        raise SystemExit("Pass --oracle, --submissions <jsonl>, --hf-adapter <dir>, or --base-url + --model")

    if args.generate_only:
        sub_out = Path(args.generate_only)
        sub_out.parent.mkdir(parents=True, exist_ok=True)
        with sub_out.open("w", encoding="utf-8") as f:
            for tid, code in code_by_id.items():
                f.write(json.dumps({"task_id": tid, "code": code}, ensure_ascii=False) + "\n")
        print(f"[eval] saved {len(code_by_id)} generated submissions to {sub_out}")
        return

    report = evaluate_holdout(tasks, code_by_id, allow_local_unsafe=args.allow_local_unsafe)
    emit_live_event("final_eval", f"Final Eval complete: {report['passed']}/{report['total']} ({report['pass_rate_pct']}%)", status="done", progress=report["total"], total=report["total"])
    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2), encoding="utf-8")

    print(f"\n=== Held-Out Eval ({args.split}): {report['passed']}/{report['total']} ({report['pass_rate_pct']}%) ===")
    for t, counts in report["by_tier"].items():
        print(f"  Tier {t}: {counts['passed']}/{counts['total']}")

    if args.compare:
        base = json.loads(Path(args.compare).read_text(encoding="utf-8"))
        delta = round(report["pass_rate_pct"] - float(base.get("pass_rate_pct", 0.0)), 1)
        sign = "+" if delta >= 0 else ""
        print(f"\n=== Before vs After ===\n  Baseline: {base.get('pass_rate_pct', 0.0)}% -> Current: {report['pass_rate_pct']}% ({sign}{delta}%)")


if __name__ == "__main__":
    main()
