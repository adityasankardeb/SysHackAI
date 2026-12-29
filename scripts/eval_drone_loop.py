"""Held-out evaluation loop for non-lethal PX4/MAVSDK drone tasks."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.drone.sim_verifier import verify_drone_mission


def main() -> None:
    p = argparse.ArgumentParser(description="Evaluate MAVSDK-Python flight scripts on non-lethal drone tasks.")
    p.add_argument("--tasks", default=str(ROOT / "benchmarks" / "drone_tasks.json"))
    p.add_argument("--split", choices=["test", "train", "all"], default="test")
    p.add_argument("--submissions", required=True, help="JSONL with {'task_id': ..., 'code': ...}")
    p.add_argument("--output", default=str(ROOT / ".cache" / "drone_eval_latest.json"))
    args = p.parse_args()

    all_tasks = json.loads(Path(args.tasks).read_text(encoding="utf-8"))
    tasks = [t for t in all_tasks if args.split == "all" or t.get("split", "test") == args.split]
    code_by_id = {}
    for line in Path(args.submissions).read_text(encoding="utf-8").splitlines():
        if line.strip():
            row = json.loads(line)
            code_by_id[row["task_id"]] = row["code"]

    passed = 0
    results = []
    for t in tasks:
        code = code_by_id.get(t["id"], "")
        if not code:
            results.append({"task_id": t["id"], "passed": False, "stage": "missing", "reward": 0.0})
            continue
        res = verify_drone_mission(code, t["spec"])
        if res.passed:
            passed += 1
        results.append({"task_id": t["id"], "passed": res.passed, "stage": res.stage, "reward": res.reward, "reason": res.reason})

    report = {
        "split": args.split,
        "passed": passed,
        "total": len(tasks),
        "pass_rate_pct": round(100.0 * passed / max(1, len(tasks)), 1),
        "results": results,
    }
    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"=== Drone Held-Out Eval ({args.split}): {passed}/{len(tasks)} ({report['pass_rate_pct']}%) ===")


if __name__ == "__main__":
    main()
