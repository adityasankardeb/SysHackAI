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

from src.agent.rag import BM25Index
from src.rl.verifiers import generate_random_cases, verify_c_solution

_CODE_BLOCK_RE = re.compile(r"```(?:c|C)?\s*\n([\s\S]*?)```")


def extract_c_code(reply: str) -> str:
    m = _CODE_BLOCK_RE.search(reply)
    return (m.group(1) if m else reply).strip() + "\n"


def query_model_c(base_url: str, model: str, prompt: str, temperature: float = 0.0) -> str:
    url = base_url.rstrip("/") + "/chat/completions"
    payload = {
        "model": model,
        "temperature": temperature,
        "messages": [
            {
                "role": "system",
                "content": (
                    "You are a C11 systems engineer. Output ONLY a single ```c ... ``` block "
                    "implementing the requested function(s) with no main(), no printf/puts, and zero warnings under -Wall -Wextra -Werror."
                ),
            },
            {"role": "user", "content": prompt},
        ],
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
    parser.add_argument("--submissions", help="JSONL with {'task_id': ..., 'code': ...}")
    parser.add_argument("--oracle", action="store_true")
    parser.add_argument("--allow-local-unsafe", action="store_true")
    parser.add_argument("--use-rag", action="store_true", help="Prepend top-3 BM25 reference notes from data/seed before each prompt")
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
    elif args.base_url and args.model:
        rag_index = BM25Index.from_directory(ROOT / "data" / "seed") if args.use_rag else None
        code_by_id = {}
        for t in tasks:
            prompt = t["prompt"]
            if rag_index is not None:
                notes = "\n\n".join(chunk.text for _, chunk in rag_index.search(prompt, top_k=3))
                if notes:
                    prompt = f"Reference notes:\n{notes}\n\nTask:\n{prompt}"
            print(f"[eval] Querying {args.model} on {t['id']}...", flush=True)
            code_by_id[t["id"]] = query_model_c(args.base_url, args.model, prompt)
    else:
        raise SystemExit("Pass --oracle, --submissions <jsonl>, or --base-url + --model")

    report = evaluate_holdout(tasks, code_by_id, allow_local_unsafe=args.allow_local_unsafe)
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
