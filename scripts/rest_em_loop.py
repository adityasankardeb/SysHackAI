"""ReST^EM / STaR rejection-sampling filter for self-improvement.

Grounded in Singh et al. (arXiv:2312.06585) and Zelikman et al. (arXiv:2203.14465):
Reads candidate task solutions (JSONL) ONLY for `split == "train"` tasks (never
leaking held-out `test` tasks into SFT!), verifies each via the locked-down
compiler/nonce verifier, and writes passing examples into an SFT JSONL dataset.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from scripts.live_feed import emit_live_event
from src.rl.verifiers import verify_c_solution


def filter_verified_trajectories(
    candidates_jsonl: Path,
    tasks_json: Path,
    out_jsonl: Path,
    split: str = "train",
    allow_local_unsafe: bool = False,
) -> dict[str, int]:
    all_tasks = json.loads(tasks_json.read_text(encoding="utf-8"))
    tasks = {
        t["id"]: t
        for t in all_tasks
        if split == "all" or t.get("split", "test") == split
    }
    total = 0
    kept = 0
    skipped_holdout = 0
    out_jsonl.parent.mkdir(parents=True, exist_ok=True)

    with candidates_jsonl.open("r", encoding="utf-8") as fin, out_jsonl.open("w", encoding="utf-8") as fout:
        raw_lines = [ln.strip() for ln in fin if ln.strip()]
        total_lines = len(raw_lines)
        emit_live_event("docker_filter", f"Verifying {total_lines} candidate solutions in Docker (ASan+UBSan)...", progress=0, total=total_lines)
        for line in raw_lines:
            row = json.loads(line)
            total += 1
            task = tasks.get(row["task_id"])
            if not task:
                skipped_holdout += 1
                continue
            emit_live_event("docker_filter", f"Testing {task['id']} in sealed Docker ({total}/{total_lines})...", task_id=task["id"], progress=total, total=total_lines)
            res = verify_c_solution(
                solution_code=row["code"],
                harness_code=task["harness"],
                expected_stdout=task.get("expected_stdout"),
                allow_local_unsafe=allow_local_unsafe,
                forbidden_calls=task.get("forbidden_calls", ()),
                require_sanitizers=not allow_local_unsafe,
            )
            if res.passed:
                kept += 1
                sft_row = {
                    "task_id": task["id"],
                    "tier": task["tier"],
                    "prompt": task["prompt"],
                    "completion": row.get("reasoning", "") + "\n```c\n" + row["code"] + "\n```",
                }
                fout.write(json.dumps(sft_row, ensure_ascii=False) + "\n")
                fout.flush()
                emit_live_event("docker_filter", f"PASS {task['id']} — kept #{kept}", task_id=task["id"], status="pass", progress=total, total=total_lines, code_preview=row["code"])
            else:
                emit_live_event("docker_filter", f"FAIL {task['id']} ({res.stage})", task_id=task["id"], status="fail", progress=total, total=total_lines)

    emit_live_event("docker_filter", f"Docker filter complete: {kept}/{total} passed.", status="done", progress=total, total=total)
    return {"total_candidates": total, "skipped_holdout": skipped_holdout, "verified_kept": kept}


def main() -> None:
    parser = argparse.ArgumentParser(description="Filter candidate C solutions via locked-down verifier for ReST^EM SFT.")
    parser.add_argument("--candidates", required=True)
    parser.add_argument("--tasks", default="benchmarks/tasks.json")
    parser.add_argument("--output", default=".cache/sft_traces.jsonl")
    parser.add_argument("--split", choices=["train", "all"], default="train", help="Keep train tasks only (never leak test!)")
    parser.add_argument("--allow-local-unsafe", action="store_true")
    args = parser.parse_args()
    stats = filter_verified_trajectories(
        Path(args.candidates),
        Path(args.tasks),
        Path(args.output),
        split=args.split,
        allow_local_unsafe=args.allow_local_unsafe,
    )
    print(json.dumps(stats, indent=2))


if __name__ == "__main__":
    main()
