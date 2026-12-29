"""Ask an OpenAI-compatible model for multiple candidate C solutions on training tasks only."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.eval_coder_loop import query_model_c, query_model_chat
from scripts.live_feed import emit_live_event
from src.rl.verifiers import verify_c_solution

SYSTEM_MSG = (
    "You are a C11 systems engineer. Output ONLY a single ```c ... ``` block "
    "implementing the requested function(s) with no main(), no printf/puts, and zero warnings under -Wall -Wextra -Werror."
)


def main() -> None:
    p = argparse.ArgumentParser(description="Sample candidate C solutions on split='train' tasks only.")
    p.add_argument("--base-url", default="http://localhost:11434/v1")
    p.add_argument("--model", required=True)
    p.add_argument("--tasks", default=str(ROOT / "benchmarks" / "tasks.json"))
    p.add_argument("--samples", type=int, default=8)
    p.add_argument("--repair-retries", type=int, default=1, help="Self-repair retries using Docker gcc/UBSan stderr")
    p.add_argument("--output", default=str(ROOT / ".cache" / "candidates.jsonl"))
    args = p.parse_args()

    tasks = [t for t in json.loads(Path(args.tasks).read_text(encoding="utf-8")) if t.get("split", "test") == "train"]
    total_calls = len(tasks) * args.samples
    call_idx = 0
    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    emit_live_event("practice", f"Starting practice + self-repair on {len(tasks)} training tasks ({total_calls} attempts)...", progress=0, total=total_calls)
    with out.open("w", encoding="utf-8") as f:
        for task in tasks:
            seen: set[str] = set()
            for s_idx in range(1, args.samples + 1):
                call_idx += 1
                emit_live_event(
                    "practice",
                    f"Generating attempt {s_idx}/{args.samples} for {task['id']}...",
                    task_id=task["id"],
                    progress=call_idx,
                    total=total_calls,
                )
                code = query_model_c(args.base_url, args.model, task["prompt"], temperature=0.8)
                for r_idx in range(args.repair_retries):
                    res = verify_c_solution(
                        solution_code=code,
                        harness_code=task["harness"],
                        expected_stdout=task.get("expected_stdout"),
                        forbidden_calls=task.get("forbidden_calls", ()),
                        require_sanitizers=True,
                    )
                    if res.passed:
                        break
                    err_txt = (res.stderr or res.stage or "failed")[:500]
                    emit_live_event(
                        "repair",
                        f"Self-repairing {task['id']} ({res.stage})...",
                        task_id=task["id"],
                        progress=call_idx,
                        total=total_calls,
                    )
                    code = query_model_chat(
                        args.base_url,
                        args.model,
                        [
                            {"role": "system", "content": SYSTEM_MSG},
                            {"role": "user", "content": task["prompt"]},
                            {"role": "assistant", "content": f"```c\n{code}\n```"},
                            {"role": "user", "content": f"Your code failed ({res.stage}):\n{err_txt}\n\nFix it (make sure all needed headers like <stdint.h>, <stdbool.h>, <stddef.h> are included) and output ONLY one ```c ... ``` block."},
                        ],
                        temperature=0.4,
                    )
                if code not in seen:
                    seen.add(code)
                    f.write(json.dumps({"task_id": task["id"], "code": code}, ensure_ascii=False) + "\n")
                    f.flush()
                    emit_live_event(
                        "practice",
                        f"Saved unique solution #{len(seen)} for {task['id']}",
                        task_id=task["id"],
                        status="ok",
                        progress=call_idx,
                        total=total_calls,
                        code_preview=code,
                    )
            print(task["id"], len(seen), "answers", flush=True)
    emit_live_event("practice", f"Practice complete ({total_calls} attempts generated).", status="done", progress=total_calls, total=total_calls)


if __name__ == "__main__":
    main()
