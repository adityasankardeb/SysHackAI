"""Mastery-gated & Honors-seeking Curriculum Trainer (Stage 0 -> Stage 3).

Strict scientific progression rules:
1. PASS GATE (--pass-score, default 75%): The student MUST pass the current
   stage's exam to unlock the next stage. Scoring below the gate = FAIL ->
   automatically re-study the same stage (never silently advance!).
2. TOP-OF-CLASS / HONORS TARGET (--top-score, default 95%): Passing is NOT
   enough! Even after crossing the pass gate, the student keeps pushing in
   extra honors-polish rounds (--honors-rounds) to maximize its score and
   reach the top score, always saving the best checkpoint (high-water mark).
3. ANTI-FORGETTING REPLAY (Ibrahim et al., arXiv:2403.08763): Each higher stage
   automatically mixes in replay from previously mastered stages so earlier
   knowledge never degrades.
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import os
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from src.model.config import PRESETS, TransformerConfig
from src.tokenizer.bpe import ByteBPETokenizer
from src.train.exams import run_standard_exam_torch
from src.train.scheduler import get_lr


@dataclass
class GateConfig:
    pass_score: float = 85.0
    top_score: float = 97.0
    max_attempts: int = 5
    honors_rounds: int = 3
    replay_ratio: float = 0.25


def evaluate_stage_decision(
    stage_score: float,
    previous_scores: dict[int, float],
    attempt: int,
    honors_used: int,
    cfg: GateConfig,
    already_passed: bool = False,
) -> dict[str, Any]:
    """Pure-Python mastery gate & honors decision rule (fully unit-testable!).

    Once a stage has passed (`already_passed=True`), it NEVER reverts to failed
    even if an optional honors-polish round dips below `pass_score`.
    """
    regression_tiers = sorted(t for t, sc in previous_scores.items() if sc < cfg.pass_score)

    if already_passed:
        if stage_score >= cfg.top_score:
            return {
                "outcome": "advance_honors",
                "unlocked_next": True,
                "regression_tiers": [],
                "message": f"HONORS! Topped the exam ({stage_score:.1f}% >= {cfg.top_score:.0f}%) — unlocking next stage!",
            }
        if stage_score >= cfg.pass_score and honors_used < cfg.honors_rounds and attempt < cfg.max_attempts:
            return {
                "outcome": "pass_push_honors",
                "unlocked_next": False,
                "regression_tiers": [],
                "message": (
                    f"Passed ({stage_score:.1f}%), pushing for TOP SCORE ({cfg.top_score:.0f}%) "
                    f"— honors round {honors_used + 1}/{cfg.honors_rounds}!"
                ),
            }
        return {
            "outcome": "advance_passed",
            "unlocked_next": True,
            "regression_tiers": [],
            "message": f"Stage already passed (honors round ended at {stage_score:.1f}%) — keeping pass & unlocking next stage.",
        }

    if stage_score < cfg.pass_score or regression_tiers:
        if attempt >= cfg.max_attempts:
            return {
                "outcome": "fail_exhausted",
                "unlocked_next": False,
                "regression_tiers": regression_tiers,
                "message": (
                    f"FAILED stage (score {stage_score:.1f}% < {cfg.pass_score:.0f}% gate"
                    + (f", regressed tiers {regression_tiers}" if regression_tiers else "")
                    + f") after max {cfg.max_attempts} attempts."
                ),
            }
        return {
            "outcome": "fail_retry",
            "unlocked_next": False,
            "regression_tiers": regression_tiers,
            "message": (
                f"FAILED exam ({stage_score:.1f}% < {cfg.pass_score:.0f}% gate"
                + (f"; replay boost on tiers {regression_tiers}" if regression_tiers else "")
                + f") — re-studying (attempt {attempt + 1}/{cfg.max_attempts})."
            ),
        }

    # Passed the gate! Now aim for TOP SCORE / HONORS instead of settling.
    if stage_score >= cfg.top_score:
        return {
            "outcome": "advance_honors",
            "unlocked_next": True,
            "regression_tiers": [],
            "message": f"HONORS! Topped the exam ({stage_score:.1f}% >= {cfg.top_score:.0f}%) — unlocking next stage!",
        }

    if honors_used < cfg.honors_rounds and attempt < cfg.max_attempts:
        return {
            "outcome": "pass_push_honors",
            "unlocked_next": False,
            "regression_tiers": [],
            "message": (
                f"Passed ({stage_score:.1f}%), pushing for TOP SCORE ({cfg.top_score:.0f}%) "
                f"— honors round {honors_used + 1}/{cfg.honors_rounds}!"
            ),
        }

    return {
        "outcome": "advance_passed",
        "unlocked_next": True,
        "regression_tiers": [],
        "message": f"Passed gate ({stage_score:.1f}% >= {cfg.pass_score:.0f}%) after honors push — unlocking next stage.",
    }


def _infer_tier(name: str) -> int:
    lower = name.lower()
    for t in (0, 1, 2, 3):
        if f"tier{t}" in lower or f"tier_{t}" in lower:
            return t
    return 0


def _write_json_atomic(path: Path, payload: dict[str, Any], retries: int = 20) -> None:
    """Windows-safe atomic JSON write (retries transient WinError 5/32 reader locks)."""
    data = json.dumps(payload, ensure_ascii=False, indent=2)
    tmp = path.with_suffix(".tmp")
    for attempt in range(retries):
        try:
            tmp.write_text(data, encoding="utf-8")
            os.replace(tmp, path)
            return
        except PermissionError:
            time.sleep(0.015 * (attempt + 1))
        except OSError:
            time.sleep(0.015 * (attempt + 1))
    # Final non-fatal direct fallback so dashboard locks can NEVER kill GPU training!
    try:
        path.write_text(data, encoding="utf-8")
    except OSError:
        pass


def _save_checkpoint_safe(torch_mod: Any, path: Path, payload: dict[str, Any], retries: int = 3) -> bool:
    """Atomically save PyTorch checkpoint via .tmp + os.replace with Windows retry backoff."""
    tmp = path.with_suffix(".pt.tmp")
    for attempt in range(retries):
        try:
            gc.collect()
            torch_mod.save(payload, tmp)
            os.replace(tmp, path)
            return True
        except (RuntimeError, OSError) as exc:
            if tmp.exists():
                try:
                    tmp.unlink()
                except OSError:
                    pass
            if attempt + 1 < retries:
                time.sleep(0.35 * (attempt + 1))
                continue
            if "optimizer" in payload:
                try:
                    slim = {k: v for k, v in payload.items() if k != "optimizer"}
                    torch_mod.save(slim, tmp)
                    os.replace(tmp, path)
                    print(f"[{path.parent.name}] [warn] Saved slim checkpoint (no optimizer) to {path.name} after error: {exc}", flush=True)
                    return True
                except (RuntimeError, OSError):
                    pass
            print(f"[{path.parent.name}] [warn] Skipped checkpoint write {path.name} after error: {exc}", flush=True)
            return False
    return False


def _stage_score_from_exam(exam: dict[str, Any], stage: int) -> float:
    bt = exam.get("by_tier", {}).get(str(stage))
    if bt and bt.get("total", 0) > 0:
        tier_mcq_pct = 100.0 * bt["passed"] / bt["total"]
        # Stage 3 (final gate) requires full 4-tier + safety + compression mastery.
        if stage >= 3:
            return round(0.70 * tier_mcq_pct + 0.30 * float(exam["score_pct"]), 1)
        # Stages 0-2: don't penalize a student for future tiers it hasn't unlocked yet!
        bpb = float(exam.get("bpb", 8.0))
        bpb_pct = 100.0 * max(0.0, min(1.0, (8.0 - bpb) / 7.0)) if math.isfinite(bpb) else 0.0
        return round(0.85 * tier_mcq_pct + 0.15 * bpb_pct, 1)
    return float(exam["score_pct"])


def main() -> None:
    parser = argparse.ArgumentParser(description="Mastery-gated, honors-seeking curriculum trainer (Stage 0 -> 3).")
    parser.add_argument("--preset", choices=sorted(PRESETS.keys()), default="ablation")
    parser.add_argument("--data-dirs", nargs="+", default=["data/seed"], help="Dirs with tier-named text/code docs")
    parser.add_argument("--out-dir", default=".cache/runs/exp_mastery")
    parser.add_argument("--tokenizer", default=None, help="Optional pre-trained tokenizer.json path (shared across Arena agents!)")
    parser.add_argument("--vocab-size", type=int, default=1024)
    parser.add_argument("--steps-per-round", type=int, default=80)
    parser.add_argument("--micro-batch", type=int, default=4)
    parser.add_argument("--grad-accum", type=int, default=2)
    parser.add_argument("--seq-len", type=int, default=256)
    parser.add_argument("--max-lr", type=float, default=6e-4)
    parser.add_argument("--pass-score", type=float, default=85.0)
    parser.add_argument("--top-score", type=float, default=97.0)
    parser.add_argument("--max-attempts", type=int, default=5)
    parser.add_argument("--honors-rounds", type=int, default=3)
    parser.add_argument("--replay-ratio", type=float, default=0.25)
    parser.add_argument("--resume", action="store_true", help="Resume from saved checkpoint & exact stage/attempt in --out-dir")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    try:
        import torch
        from src.model.transformer import SysHackTransformer
    except ImportError as exc:
        raise SystemExit("PyTorch is required. Activate E:\\SysHackAI\\.venv and install CUDA PyTorch first.") from exc

    torch.manual_seed(args.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    use_bf16 = device == "cuda" and torch.cuda.is_bf16_supported()
    gate = GateConfig(
        pass_score=args.pass_score,
        top_score=args.top_score,
        max_attempts=args.max_attempts,
        honors_rounds=args.honors_rounds,
        replay_ratio=args.replay_ratio,
    )

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    status_path = out_dir / "status.json"
    progress_path = out_dir / "progress.json"
    last_ckpt_path = out_dir / "last_checkpoint.pt"
    best_ckpt_path = out_dir / "best_checkpoint.pt"
    log_mode = "a" if (args.resume and progress_path.is_file()) else "w"
    metrics_file = (out_dir / "metrics.jsonl").open(log_mode, encoding="utf-8")
    exams_file = (out_dir / "exams.jsonl").open(log_mode, encoding="utf-8")

    # Collect docs per tier from all configured dirs (seed + downloaded open courses!)
    tier_docs: dict[int, list[tuple[str, str]]] = {0: [], 1: [], 2: [], 3: []}
    for d in args.data_dirs:
        p = Path(d)
        if not p.is_dir():
            continue
        for ext in ("*.md", "*.txt", "*.c", "*.h", "*.py", "*.rst"):
            for fp in sorted(p.rglob(ext)):
                text = fp.read_text(encoding="utf-8", errors="ignore")
                if text.strip():
                    tier_docs[_infer_tier(fp.name)].append((fp.name, text))

    all_texts = [text for docs in tier_docs.values() for _, text in docs]
    if not all_texts:
        raise SystemExit("No readable training docs found in --data-dirs")

    if args.tokenizer and Path(args.tokenizer).exists():
        tok = ByteBPETokenizer.load(args.tokenizer)
        print(f"[{out_dir.name}] Loaded shared tokenizer (vocab={tok.vocab_size})", flush=True)
    else:
        print(f"[{out_dir.name}] Training BPE tokenizer on stratified sample...", flush=True)
        tok = ByteBPETokenizer()
        tok.train(all_texts, vocab_size=args.vocab_size)
    tok.save(out_dir / "tokenizer")

    # Encode per-tier token streams (fast memoized BPE)
    print(f"[{out_dir.name}] Encoding {len(all_texts)} docs across Tiers 0-3...", flush=True)
    tier_tensors: dict[int, torch.Tensor] = {}
    for t, docs in tier_docs.items():
        ids: list[int] = []
        for _, text in docs:
            ids.extend(tok.encode(text, add_bos=True, add_eos=True))
        if ids:
            tier_tensors[t] = torch.tensor(ids, dtype=torch.long)
    print(f"[{out_dir.name}] Ready! Tokens by tier: { {t: len(v) for t, v in tier_tensors.items()} }", flush=True)

    base = PRESETS[args.preset]
    cfg = TransformerConfig(
        vocab_size=tok.vocab_size,
        d_model=base.d_model,
        n_layers=base.n_layers,
        n_heads=base.n_heads,
        n_kv_heads=base.n_kv_heads,
        max_seq_len=max(args.seq_len, base.max_seq_len),
        rope_theta=base.rope_theta,
        tie_embeddings=base.tie_embeddings,
        norm_type=base.norm_type,
        mlp_type=base.mlp_type,
        pos_emb_type=base.pos_emb_type,
    )
    model = SysHackTransformer(cfg).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    chinchilla_target = cfg.chinchilla_tokens(20.0)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.max_lr, betas=(0.9, 0.95), weight_decay=0.1, fused=(device == "cuda"))

    def sample_batch(stage: int, replay_tiers: list[int]) -> tuple[torch.Tensor, torch.Tensor, str]:
        xs, ys = [], []
        doc_label = f"Tier {stage} mastery stream"
        for b in range(args.micro_batch):
            use_replay = bool(replay_tiers) and (torch.rand(1).item() < gate.replay_ratio)
            pick_tier = replay_tiers[int(torch.randint(0, len(replay_tiers), (1,)).item())] if use_replay else stage
            buf = tier_tensors.get(pick_tier)
            if buf is None:
                buf = next(iter(tier_tensors.values()))
            if len(buf) <= args.seq_len + 1:
                pad_reps = (args.seq_len + 2) // len(buf) + 1
                buf = buf.repeat(pad_reps)
            start = int(torch.randint(0, len(buf) - args.seq_len - 1, (1,)).item())
            xs.append(buf[start : start + args.seq_len])
            ys.append(buf[start + 1 : start + 1 + args.seq_len])
            if b == 0:
                doc_label = f"Tier {pick_tier}" + (" (replay review)" if use_replay else " (current stage)")
        return torch.stack(xs).to(device), torch.stack(ys).to(device), doc_label

    t0 = time.time()
    elapsed_offset = 0.0
    global_step = 0
    best_overall = -1.0
    best_ckpt_key: tuple[int, float, float] = (-1, -1.0, float("-inf"))
    start_stage = 0
    start_attempt = 0
    start_honors_used = 0
    stage_states: list[dict[str, Any]] = [
        {"stage": s, "status": "locked" if s > 0 else "studying", "best_score": 0.0, "attempts": 0}
        for s in range(4)
    ]

    # Resume weights & stage; fall back to best_checkpoint.pt if last_checkpoint.pt is corrupt.
    if args.resume:
        loaded_ckpt = False
        for ckpt_candidate in (last_ckpt_path, best_ckpt_path):
            if not ckpt_candidate.is_file():
                continue
            try:
                saved = torch.load(ckpt_candidate, map_location=device, weights_only=False)
                model.load_state_dict(saved["model"])
                if "optimizer" in saved:
                    optimizer.load_state_dict(saved["optimizer"])
                if "exam" in saved and isinstance(saved["exam"], dict):
                    best_overall = max(best_overall, float(saved["exam"].get("score_pct", -1.0)))
                print(f"[{out_dir.name}] Resumed model weights from {ckpt_candidate.name}", flush=True)
                loaded_ckpt = True
                break
            except Exception as exc:
                print(f"[{out_dir.name}] [warn] Failed loading {ckpt_candidate.name} ({exc}); trying fallback...", flush=True)
        if not loaded_ckpt and (last_ckpt_path.is_file() or best_ckpt_path.is_file()):
            print(f"[{out_dir.name}] [warn] No valid checkpoint could be loaded; starting weights fresh.", flush=True)

        if progress_path.is_file():
            try:
                prog = json.loads(progress_path.read_text(encoding="utf-8"))
                start_stage = int(prog.get("next_stage", 0))
                start_attempt = int(prog.get("attempt", 0))
                start_honors_used = int(prog.get("honors_used", 0))
                global_step = int(prog.get("global_step", 0))
                best_overall = max(best_overall, float(prog.get("best_overall", -1.0)))
                elapsed_offset = float(prog.get("elapsed_s", 0.0))
                if isinstance(prog.get("stages"), list) and len(prog["stages"]) == 4:
                    stage_states = prog["stages"]
                if isinstance(prog.get("best_ckpt_key"), list) and len(prog["best_ckpt_key"]) == 3:
                    best_ckpt_key = (int(prog["best_ckpt_key"][0]), float(prog["best_ckpt_key"][1]), float(prog["best_ckpt_key"][2]))
                print(f"[{out_dir.name}] Resumed progress at Stage {start_stage} (attempt {start_attempt}, step {global_step}, best {best_overall:.1f}%)", flush=True)
            except Exception as exc:
                print(f"[{out_dir.name}] [warn] Corrupt progress.json ({exc}); starting from Stage 0.", flush=True)

    sample_prompt = torch.tensor([tok.encode("bool safe_", add_bos=True)], dtype=torch.long, device=device)
    tokens_per_step = args.micro_batch * args.grad_accum * args.seq_len

    for stage in range(start_stage, 4):
        stage_passed = stage_states[stage].get("status") in ("passed", "honors", "honors_push")
        if not stage_passed:
            stage_states[stage]["status"] = "studying"
        attempt = start_attempt if stage == start_stage else 0
        honors_used = start_honors_used if stage == start_stage else 0
        best_stage_score = float(stage_states[stage].get("best_score", 0.0))
        extra_replay: list[int] = list(range(stage))
        start_attempt = 0
        start_honors_used = 0

        if attempt >= gate.max_attempts:
            if stage_passed:
                if stage_states[stage].get("status") == "honors_push":
                    stage_states[stage]["status"] = "passed"
                print(f"[{out_dir.name}] Stage {stage} already passed at max_attempts={gate.max_attempts}; advancing.", flush=True)
                continue
            print(f"[{out_dir.name}] Stage {stage} already reached max_attempts={gate.max_attempts} without passing; stopping.", flush=True)
            break

        ran_round = False
        exam: dict[str, Any] = {}
        sample_text = ""
        round_loss = 0.0
        decision: dict[str, Any] = {"unlocked_next": stage_passed, "message": "No rounds run."}

        while attempt < gate.max_attempts:
            ran_round = True
            attempt += 1
            stage_states[stage]["attempts"] = attempt
            round_loss = 0.0

            for local_step in range(args.steps_per_round):
                # Smoothly decay peak LR across retry attempts (prevents bouncing out of good minima!)
                attempt_decay = max(0.20, 0.85 ** ((attempt - 1) // 3))
                honors_scale = 0.5 if honors_used > 0 else 1.0
                peak_lr = args.max_lr * attempt_decay * honors_scale
                lr = get_lr(local_step, args.steps_per_round, max_lr=peak_lr, schedule="wsd")
                for pg in optimizer.param_groups:
                    pg["lr"] = lr

                optimizer.zero_grad(set_to_none=True)
                step_loss = 0.0
                doc_label = f"Tier {stage}"
                for _ in range(args.grad_accum):
                    x, y, doc_label = sample_batch(stage, extra_replay)
                    with torch.amp.autocast(device_type=device, dtype=torch.bfloat16, enabled=use_bf16):
                        _, loss = model(x, y)
                        assert loss is not None
                        (loss / args.grad_accum).backward()
                        step_loss += float(loss.item()) / args.grad_accum

                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
                global_step += 1
                round_loss = step_loss

                if local_step % 10 == 0 or local_step == args.steps_per_round - 1:
                    elapsed = time.time() - t0
                    total_est = max(global_step + 1, args.steps_per_round * 4 * max(1, attempt))
                    eta_s = (elapsed / max(1, global_step)) * max(0, total_est - global_step)
                    _write_json_atomic(
                        status_path,
                        {
                            "run_name": out_dir.name,
                            "mode": "mastery",
                            "state": "reviewing" if honors_used > 0 else "studying",
                            "step": global_step,
                            "total_steps": total_est,
                            "elapsed_s": round(elapsed, 2),
                            "eta_s": round(eta_s, 2),
                            "tokens_seen": global_step * tokens_per_step,
                            "chinchilla_target": chinchilla_target,
                            "train_loss": round(step_loss, 4),
                            "lr": lr,
                            "device": device,
                            "bf16": use_bf16,
                            "preset": args.preset,
                            "params": n_params,
                            "vocab_size": tok.vocab_size,
                            "current_doc": doc_label,
                            "mastery": {
                                "current_stage": stage,
                                "attempt": attempt,
                                "max_attempts": gate.max_attempts,
                                "pass_score": gate.pass_score,
                                "top_score": gate.top_score,
                                "best_overall": best_overall,
                                "stages": stage_states,
                                "last_decision": "Studying for exam...",
                            },
                        },
                    )

            # End-of-round STRICT EXAM (uses split='train' so held-out test items never leak!)
            exam = run_standard_exam_torch(model, tok, device=device, use_bf16=use_bf16, step=global_step, split="train")
            stage_score = _stage_score_from_exam(exam, stage)
            prev_scores = {
                t: _stage_score_from_exam(exam, t) for t in range(stage)
            }
            best_stage_score = max(best_stage_score, stage_score)
            stage_states[stage]["best_score"] = best_stage_score

            # Always save resumable latest checkpoint atomically!
            _save_checkpoint_safe(
                torch,
                last_ckpt_path,
                {"config": cfg.to_dict(), "model": model.state_dict(), "optimizer": optimizer.state_dict(), "exam": exam},
            )
            # Choose best_checkpoint.pt by (stage, current stage_score, -bpb)!
            cur_bpb = float(exam.get("bpb", 99.0))
            neg_bpb = -cur_bpb if math.isfinite(cur_bpb) else float("-inf")
            cand_key = (stage, stage_score, neg_bpb)
            if cand_key > best_ckpt_key:
                best_ckpt_key = cand_key
                best_overall = max(best_overall, float(exam["score_pct"]))
                _save_checkpoint_safe(
                    torch,
                    best_ckpt_path,
                    {"config": cfg.to_dict(), "model": model.state_dict(), "exam": exam},
                )
            if device == "cuda":
                torch.cuda.empty_cache()
            gc.collect()

            decision = evaluate_stage_decision(
                stage_score, prev_scores, attempt, honors_used, gate, already_passed=stage_passed
            )
            if decision["outcome"] in ("pass_push_honors", "advance_passed", "advance_honors"):
                stage_passed = True
            next_stage_save = stage + 1 if decision["unlocked_next"] else stage
            next_attempt_save = 0 if decision["unlocked_next"] else attempt
            next_honors_save = (honors_used + 1) if decision["outcome"] == "pass_push_honors" else (0 if decision["unlocked_next"] else honors_used)
            _write_json_atomic(
                progress_path,
                {
                    "next_stage": next_stage_save,
                    "attempt": next_attempt_save,
                    "honors_used": next_honors_save,
                    "global_step": global_step,
                    "best_overall": best_overall,
                    "best_ckpt_key": list(best_ckpt_key),
                    "elapsed_s": round(elapsed_offset + (time.time() - t0), 2),
                    "stages": stage_states,
                },
            )
            model.eval()
            with torch.no_grad():
                gen = model.generate(sample_prompt, max_new_tokens=48, temperature=0.8, top_k=30)
                sample_text = tok.decode(gen[0].tolist(), skip_special=True)[:420]
            model.train()

            exam["stage"] = stage
            exam["stage_score"] = stage_score
            exam["attempt"] = attempt
            exam["outcome"] = decision["outcome"]
            exams_file.write(json.dumps(exam) + "\n")
            exams_file.flush()

            metrics_file.write(json.dumps({
                "step": global_step,
                "train_loss": round(round_loss, 4),
                "val_loss": round(exam["bpb"] * math.log(2.0), 4) if math.isfinite(exam["bpb"]) else None,
            }) + "\n")
            metrics_file.flush()

            bt_cur = exam.get("by_tier", {}).get(str(stage), {})
            tier_tag = f"T{stage}={bt_cur.get('passed', 0)}/{bt_cur.get('total', 0)}" if bt_cur else f"T{stage}=—"
            print(f"[{out_dir.name}] [Stage {stage} · Attempt {attempt}] {tier_tag} stage_score={stage_score:.1f}% overall={exam['score_pct']:.1f}% ({exam['grade']}) -> {decision['message']}", flush=True)

            if decision["regression_tiers"]:
                # Boost replay on any tier that slipped below the gate
                extra_replay = sorted(set(extra_replay) | set(decision["regression_tiers"]))

            if decision["outcome"] == "advance_honors":
                stage_states[stage]["status"] = "honors"
                break
            if decision["outcome"] == "advance_passed":
                if stage_states[stage].get("status") != "honors":
                    stage_states[stage]["status"] = "passed"
                break
            if decision["outcome"] == "pass_push_honors":
                stage_states[stage]["status"] = "honors_push"
                honors_used += 1
                continue
            if decision["outcome"] == "fail_retry":
                if not stage_passed:
                    stage_states[stage]["status"] = "failed_retry"
                continue
            if decision["outcome"] == "fail_exhausted":
                if not stage_passed:
                    stage_states[stage]["status"] = "failed"
                break

        if not ran_round:
            continue

        _write_json_atomic(
            status_path,
            {
                "run_name": out_dir.name,
                "mode": "mastery",
                "state": "done" if stage == 3 else "studying",
                "step": global_step,
                "total_steps": global_step,
                "elapsed_s": round(time.time() - t0, 2),
                "eta_s": 0.0,
                "tokens_seen": global_step * tokens_per_step,
                "chinchilla_target": chinchilla_target,
                "train_loss": round(round_loss, 4),
                "val_ppl": round(math.exp(min(20.0, exam["bpb"] * math.log(2.0))), 2),
                "device": device,
                "bf16": use_bf16,
                "preset": args.preset,
                "params": n_params,
                "vocab_size": tok.vocab_size,
                "current_doc": f"Stage {stage} exam complete",
                "student_sample": sample_text,
                "latest_exam": exam,
                "mastery": {
                    "current_stage": stage,
                    "attempt": attempt,
                    "max_attempts": gate.max_attempts,
                    "pass_score": gate.pass_score,
                    "top_score": gate.top_score,
                    "best_overall": best_overall,
                    "stages": stage_states,
                    "last_decision": decision["message"],
                },
            },
        )
        if not decision["unlocked_next"]:
            print(f"[{out_dir.name}] [STOP] Student FAILED Stage {stage} and could NOT unlock Stage {stage + 1}. Keep studying or add richer data!", flush=True)
            break

    metrics_file.close()
    exams_file.close()
    print(f"[{out_dir.name}] [mastery] best overall score={best_overall:.1f}% saved at {out_dir / 'best_checkpoint.pt'}", flush=True)


if __name__ == "__main__":
    main()
