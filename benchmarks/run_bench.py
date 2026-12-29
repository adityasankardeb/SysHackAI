"""Run the SysHackAI Systems Skill-Ladder Benchmark Suite (Tier 0 -> Tier 3)."""

from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.rl.verifiers import generate_random_cases, verify_c_solution


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate solutions on the compiler-backed Systems Skill Ladder.")
    parser.add_argument("--tasks", default=str(ROOT / "benchmarks" / "tasks.json"))
    parser.add_argument("--oracle", action="store_true", help="Run built-in reference oracle solutions to verify harnesses")
    parser.add_argument("--submissions", help="JSONL file with {'task_id': ..., 'code': ...}")
    parser.add_argument("--split", choices=["all", "train", "test"], default="all", help="Evaluate only train, held-out test, or all tasks")
    parser.add_argument("--allow-local-unsafe", action="store_true", help="Allow bare-host execution when Docker/Podman is unavailable (trusted code only)")
    args = parser.parse_args()

    tasks = json.loads(Path(args.tasks).read_text(encoding="utf-8"))
    if args.split != "all":
        tasks = [t for t in tasks if t.get("split", "test") == args.split]
    if args.oracle:
        code_by_id = {t["id"]: t["oracle"] for t in tasks}
    elif args.submissions:
        code_by_id = {}
        for line in Path(args.submissions).read_text(encoding="utf-8").splitlines():
            if line.strip():
                row = json.loads(line)
                code_by_id[row["task_id"]] = row["code"]
    else:
        raise SystemExit("Specify --oracle or --submissions <path.jsonl>")

    tier_pass: dict[int, int] = defaultdict(int)
    tier_total: dict[int, int] = defaultdict(int)
    passed = 0

    for t in tasks:
        tid = t["id"]
        tier = int(t["tier"])
        tier_total[tier] += 1
        code = code_by_id.get(tid, "")
        if not code:
            print(f"[MISS] T{tier} {tid}: no submission")
            continue
        res = verify_c_solution(
            code,
            t["harness"],
            expected_stdout=t.get("expected_stdout"),
            allow_local_unsafe=args.allow_local_unsafe,
            forbidden_calls=t.get("forbidden_calls", ()),
            require_sanitizers=not args.allow_local_unsafe,
        )
        if res.passed and t.get("case_generator") and t.get("stdin_harness"):
            res = verify_c_solution(
                code,
                t["stdin_harness"],
                test_cases=generate_random_cases(t["case_generator"], n=6),
                allow_local_unsafe=args.allow_local_unsafe,
                forbidden_calls=t.get("forbidden_calls", ()),
                require_sanitizers=not args.allow_local_unsafe,
            )
        status = "PASS" if res.passed else f"FAIL ({res.stage})"
        print(f"[{status}] T{tier} {tid} — reward={res.reward:.2f}")
        if not res.passed and res.stderr:
            print(f"    stderr: {res.stderr.splitlines()[0]}")
        if res.passed:
            passed += 1
            tier_pass[tier] += 1

    print("\n=== Summary ===")
    print(f"Overall: {passed}/{len(tasks)} ({100.0 * passed / max(1, len(tasks)):.1f}%)")
    by_tier = {}
    for tier in sorted(tier_total):
        print(f"  Tier {tier}: {tier_pass[tier]}/{tier_total[tier]}")
        by_tier[str(tier)] = {"passed": tier_pass[tier], "total": tier_total[tier]}

    # Save latest benchmark summary for the Student Desk Bookshelf
    bench_out = ROOT / ".cache" / "bench_latest.json"
    bench_out.parent.mkdir(parents=True, exist_ok=True)
    bench_out.write_text(
        json.dumps(
            {
                "mode": "oracle" if args.oracle else "submission",
                "passed": passed,
                "total": len(tasks),
                "by_tier": by_tier,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    if passed != len(tasks) and args.oracle:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
