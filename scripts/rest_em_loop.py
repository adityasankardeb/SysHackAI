"""ReST^EM / STaR rejection-sampling filter for self-improvement.

Grounded in Singh et al. (arXiv:2312.06585) and Zelikman et al. (arXiv:2203.14465):
Reads candidate task solutions (JSONL), verifies each against real gcc + unit tests,
and writes ONLY verified passing examples into an SFT-ready JSONL dataset.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from src.rl.verifiers import verify_c_solution


def filter_verified_trajectories(candidates_jsonl: Path, tasks_json: Path, out_jsonl: Path) -> dict[str, int]:
    tasks = {t["id"]: t for t in json.loads(tasks_json.read_text(encoding="utf-8"))}
    total = 0
    kept = 0
    out_jsonl.parent.mkdir(parents=True, exist_ok=True)

    with candidates_jsonl.open("r", encoding="utf-8") as fin, out_jsonl.open("w", encoding="utf-8") as fout:
        for line in fin:
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            total += 1
            task = tasks.get(row["task_id"])
            if not task:
                continue
            res = verify_c_solution(
                solution_code=row["code"],
                harness_code=task["harness"],
                expected_stdout=task.get("expected_stdout"),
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

    return {"total_candidates": total, "verified_kept": kept}


def main() -> None:
    parser = argparse.ArgumentParser(description="Filter candidate C solutions via gcc/tests for ReST^EM SFT.")
    parser.add_argument("--candidates", required=True)
    parser.add_argument("--tasks", default="benchmarks/tasks.json")
    parser.add_argument("--output", default=".cache/sft_traces.jsonl")
    args = parser.parse_args()
    stats = filter_verified_trajectories(Path(args.candidates), Path(args.tasks), Path(args.output))
    print(json.dumps(stats, indent=2))


if __name__ == "__main__":
    main()
