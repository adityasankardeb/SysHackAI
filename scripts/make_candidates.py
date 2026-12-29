"""Ask an OpenAI-compatible model for multiple candidate C solutions on training tasks only."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.eval_coder_loop import query_model_c


def main() -> None:
    p = argparse.ArgumentParser(description="Sample candidate C solutions on split='train' tasks only.")
    p.add_argument("--base-url", default="http://localhost:11434/v1")
    p.add_argument("--model", required=True)
    p.add_argument("--tasks", default=str(ROOT / "benchmarks" / "tasks.json"))
    p.add_argument("--samples", type=int, default=8)
    p.add_argument("--output", default=str(ROOT / ".cache" / "candidates.jsonl"))
    args = p.parse_args()

    tasks = json.loads(Path(args.tasks).read_text(encoding="utf-8"))
    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8") as f:
        for task in tasks:
            if task.get("split", "test") != "train":
                continue
            seen: set[str] = set()
            for _ in range(args.samples):
                code = query_model_c(args.base_url, args.model, task["prompt"], temperature=0.8)
                if code not in seen:
                    seen.add(code)
                    f.write(json.dumps({"task_id": task["id"], "code": code}, ensure_ascii=False) + "\n")
            print(task["id"], len(seen), "answers", flush=True)


if __name__ == "__main__":
    main()
