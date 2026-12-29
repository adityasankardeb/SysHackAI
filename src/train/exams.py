"""Standardized interval exam suite for Track A models & standalone checkpoints.

Evaluates three objective, standard metrics at configurable training intervals:
1. Bits-Per-Byte (BPB) on strictly unseen systems-engineering prose (tokenizer-independent!).
2. Log-Likelihood Multiple-Choice Exam (HellaSwag/ARC/MMLU style) across Tiers 0-3 + NASA SE.
3. Code Safety Preference Accuracy (does the model prefer safe C over vulnerable/UB C?).

Computes an easy-to-read composite score (0-100%) and letter grade for the Student Desk.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

DEFAULT_EXAMS_PATH = Path(__file__).resolve().parent.parent.parent / "benchmarks" / "standard_exams.json"


def letter_grade(score_pct: float, safety_acc: float | None = None) -> str:
    """NASA Flight-Software Entrance grading curve (no participation trophies!).

    To earn A+/A honors, code safety accuracy must ALSO be >= 90% (zero critical-safety blind spots).
    """
    if score_pct >= 97.0 and (safety_acc is None or safety_acc >= 0.90):
        return "A+"
    if score_pct >= 93.0 and (safety_acc is None or safety_acc >= 0.90):
        return "A"
    if score_pct >= 85.0:
        return "B"
    if score_pct >= 78.0:
        return "C"
    return "F"


def compute_bpb(total_loss_nats: float, num_tokens: int, num_bytes: int) -> float:
    """Convert token-level cross-entropy (nats) to tokenizer-independent Bits-Per-Byte."""
    if num_bytes <= 0 or num_tokens <= 0:
        return float("nan")
    return (total_loss_nats * num_tokens) / (math.log(2.0) * num_bytes)


def compute_composite_score(mcq_acc: float, safety_acc: float, bpb: float) -> float:
    """Blend MCQ (45%), Safety preference (35%), and compression BPB (20%) into 0-100%."""
    # Map BPB in [1.0, 8.0] -> [1.0, 0.0] (8.0 is random byte entropy)
    bpb_norm = max(0.0, min(1.0, (8.0 - bpb) / 7.0)) if math.isfinite(bpb) else 0.0
    score = 100.0 * (0.45 * mcq_acc + 0.35 * safety_acc + 0.20 * bpb_norm)
    return round(score, 1)


def run_standard_exam_torch(
    model: Any,
    tokenizer: Any,
    device: str,
    use_bf16: bool = False,
    exams_path: Path = DEFAULT_EXAMS_PATH,
    step: int = 0,
    split: str = "all",
) -> dict[str, Any]:
    """Run the standardized exam suite on a PyTorch SysHackTransformer.

    Use split='train' during training/curriculum so held-out split='test'
    questions remain strictly unseen until final evaluation.
    """
    import torch
    import torch.nn.functional as F

    data = json.loads(exams_path.read_text(encoding="utf-8"))
    mcqs = [q for q in data["mcq"] if split == "all" or q.get("split", "test") == split]
    pairs = [p for p in data["safety_pairs"] if split == "all" or p.get("split", "test") == split]
    was_training = model.training
    model.eval()
    max_len = model.cfg.max_seq_len

    def mean_nll(prefix_ids: list[int], cont_ids: list[int]) -> tuple[float, int]:
        full = (prefix_ids + cont_ids)[-max_len:]
        if len(full) < 2 or not cont_ids:
            return 10.0, 0
        scored_len = min(len(cont_ids), len(full) - 1)
        x = torch.tensor([full[:-1]], dtype=torch.long, device=device)
        y = torch.tensor([full[1:]], dtype=torch.long, device=device)
        with torch.no_grad():
            with torch.amp.autocast(device_type=device, dtype=torch.bfloat16, enabled=use_bf16):
                logits, _ = model(x)
                losses = F.cross_entropy(logits.view(-1, logits.size(-1)), y.view(-1), reduction="none")
        tail = losses[-scored_len:]
        return float(tail.mean().item()), scored_len

    # 1. Unseen BPB Probe
    probe_text = str(data["unseen_probe"])
    probe_bytes = len(probe_text.encode("utf-8"))
    probe_ids = tokenizer.encode(probe_text, add_bos=True)
    probe_nll, scored_toks = mean_nll(probe_ids[:1], probe_ids[1:])
    bpb = compute_bpb(probe_nll, scored_toks, probe_bytes)

    # 2. Log-Likelihood Multiple-Choice Exam
    mcq_correct = 0
    by_tier: dict[str, dict[str, int]] = {}
    for q in mcqs:
        tier_k = str(q["tier"])
        by_tier.setdefault(tier_k, {"passed": 0, "total": 0})
        by_tier[tier_k]["total"] += 1
        p_ids = tokenizer.encode(q["prompt"], add_bos=True)
        scores = [mean_nll(p_ids, tokenizer.encode(c))[0] for c in q["choices"]]
        pred = min(range(len(scores)), key=lambda i: scores[i])
        if pred == int(q["answer_idx"]):
            mcq_correct += 1
            by_tier[tier_k]["passed"] += 1
    mcq_total = len(mcqs)
    mcq_acc = mcq_correct / max(1, mcq_total)

    # 3. Safe vs Vulnerable C Preference Exam
    safety_correct = 0
    for pair in pairs:
        bos = [tokenizer.bos_id]
        nll_safe, _ = mean_nll(bos, tokenizer.encode(pair["safe"]))
        nll_unsafe, _ = mean_nll(bos, tokenizer.encode(pair["unsafe"]))
        if nll_safe < nll_unsafe:
            safety_correct += 1
    safety_total = len(pairs)
    safety_acc = safety_correct / max(1, safety_total)

    score_pct = compute_composite_score(mcq_acc, safety_acc, bpb)
    if was_training:
        model.train()

    return {
        "step": step,
        "bpb": round(bpb, 3),
        "mcq_correct": mcq_correct,
        "mcq_total": mcq_total,
        "mcq_acc": round(mcq_acc, 4),
        "safety_correct": safety_correct,
        "safety_total": safety_total,
        "safety_acc": round(safety_acc, 4),
        "score_pct": score_pct,
        "grade": letter_grade(score_pct, safety_acc=safety_acc),
        "by_tier": by_tier,
    }
