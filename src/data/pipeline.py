"""End-to-end data curation CLI: ingest -> dedup -> quality filter -> mix -> JSONL."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from src.data.dedup import MinHashDeduplicator
from src.data.filter import quality_score
from src.data.mixer import MixConfig, mix_curriculum


def _infer_tier(path: Path) -> int:
    name = path.name.lower()
    for t in (0, 1, 2, 3):
        if f"tier{t}" in name or f"tier_{t}" in name:
            return t
    return 0


def run_pipeline(input_dir: Path, output_dir: Path, min_score: float = 0.35, replay_ratio: float = 0.15) -> dict:
    raw_items: list[tuple[int, str, str]] = []
    for ext in ("*.md", "*.txt", "*.c", "*.h", "*.py"):
        for fp in sorted(input_dir.rglob(ext)):
            text = fp.read_text(encoding="utf-8", errors="ignore")
            raw_items.append((_infer_tier(fp), str(fp), text))

    if not raw_items:
        raise SystemExit(f"No documents found in {input_dir}")

    deduper = MinHashDeduplicator()
    docs_only = [item[2] for item in raw_items]
    kept_texts, dstats = deduper.deduplicate(docs_only)

    # Map kept texts back to tiers via exact lookup
    tier_by_text: dict[str, int] = {}
    for tier, _, text in raw_items:
        tier_by_text.setdefault(text, tier)

    tier_docs: dict[int, list[str]] = {0: [], 1: [], 2: [], 3: []}
    scored_kept = 0
    for text in kept_texts:
        sc = quality_score(text)
        if sc >= min_score:
            tier_docs[tier_by_text.get(text, 0)].append(text)
            scored_kept += 1

    # Use Tier 0 as default light replay pool when no external replay corpus is passed
    replay_pool = list(tier_docs[0]) if replay_ratio > 0 else []
    mixed = mix_curriculum(
        tier_docs=tier_docs,
        replay_docs=replay_pool,
        total_samples=max(scored_kept, 16),
        config=MixConfig(replay_ratio=replay_ratio),
    )

    output_dir.mkdir(parents=True, exist_ok=True)
    out_jsonl = output_dir / "train.jsonl"
    with out_jsonl.open("w", encoding="utf-8") as f:
        for row in mixed:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")

    summary = {
        "input_docs": dstats.total,
        "after_dedup": dstats.kept,
        "exact_removed": dstats.exact_removed,
        "fuzzy_removed": dstats.fuzzy_removed,
        "after_quality_filter": scored_kept,
        "mixed_samples": len(mixed),
        "replay_ratio": replay_ratio,
        "output_file": str(out_jsonl),
    }
    (output_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Curate, deduplicate, filter, and mix systems training data.")
    parser.add_argument("--input", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--min-score", type=float, default=0.35)
    parser.add_argument("--replay-ratio", type=float, default=0.15)
    args = parser.parse_args()
    summary = run_pipeline(Path(args.input), Path(args.output), args.min_score, args.replay_ratio)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
