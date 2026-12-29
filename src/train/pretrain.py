"""Track A pretraining script for SysHackTransformer (RTX 4050 6 GB friendly).

Features:
- Byte-level BPE training/loading on demand
- bf16 mixed precision (Ada Lovelace Tensor Cores)
- AdamW with proper weight-decay grouping (no decay on norms/biases)
- WSD or Cosine LR schedule with branchable stable-phase checkpoints
- Ablation CLI flags (--norm, --mlp, --pos-emb)
- Live Student Desk telemetry (status.json + metrics.jsonl + reading/writing snippets)
"""

from __future__ import annotations

import argparse
import json
import math
import os
import time
from pathlib import Path

from src.model.config import PRESETS, TransformerConfig
from src.tokenizer.bpe import ByteBPETokenizer
from src.train.exams import run_standard_exam_torch
from src.train.scheduler import get_lr


def _write_json_atomic(path: Path, payload: dict, retries: int = 20) -> None:
    data = json.dumps(payload, ensure_ascii=False, indent=2)
    tmp = path.with_suffix(".tmp")
    for attempt in range(retries):
        try:
            tmp.write_text(data, encoding="utf-8")
            os.replace(tmp, path)
            return
        except OSError:
            time.sleep(0.015 * (attempt + 1))
    try:
        path.write_text(data, encoding="utf-8")
    except OSError:
        pass


def _load_named_docs(input_dir: Path) -> list[tuple[str, str]]:
    docs: list[tuple[str, str]] = []
    for ext in ("*.md", "*.txt", "*.c", "*.h", "*.py", "*.rs", "*.S", "*.asm"):
        for fp in sorted(input_dir.rglob(ext)):
            docs.append((fp.name, fp.read_text(encoding="utf-8", errors="ignore")))
    return docs


def _wsd_phase(step: int, total_steps: int, warmup_ratio: float = 0.05, decay_ratio: float = 0.15) -> str:
    warmup_steps = max(1, int(total_steps * warmup_ratio))
    decay_steps = max(1, int(total_steps * decay_ratio))
    stable_end = max(warmup_steps, total_steps - decay_steps)
    if step >= total_steps - 1:
        return "done"
    if step < warmup_steps:
        return "warmup"
    if step >= stable_end:
        return "reviewing"
    return "studying"


def main() -> None:
    parser = argparse.ArgumentParser(description="Pretrain SysHackTransformer from scratch.")
    parser.add_argument("--preset", choices=sorted(PRESETS.keys()), default="ablation")
    parser.add_argument("--data-dir", default="data/seed")
    parser.add_argument("--out-dir", default=".cache/runs/exp_default")
    parser.add_argument("--vocab-size", type=int, default=1024)
    parser.add_argument("--max-steps", type=int, default=200)
    parser.add_argument("--micro-batch", type=int, default=4)
    parser.add_argument("--grad-accum", type=int, default=4)
    parser.add_argument("--seq-len", type=int, default=256)
    parser.add_argument("--max-lr", type=float, default=6e-4)
    parser.add_argument("--weight-decay", type=float, default=0.1)
    parser.add_argument("--schedule", choices=["wsd", "cosine"], default="wsd")
    parser.add_argument("--norm", choices=["rmsnorm", "layernorm"], default=None)
    parser.add_argument("--mlp", choices=["swiglu", "gelu"], default=None)
    parser.add_argument("--pos-emb", choices=["rope", "learned"], default=None)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--eval-every", type=int, default=20)
    parser.add_argument("--exam-every", type=int, default=50, help="Run standard interval exam every N steps (0 to disable)")
    parser.add_argument("--sample-tokens", type=int, default=48)
    args = parser.parse_args()

    try:
        import torch
        from src.model.transformer import SysHackTransformer
    except ImportError as exc:
        raise SystemExit(
            "PyTorch is not installed yet. Run inside E:\\SysHackAI\\.venv after installing CUDA PyTorch."
        ) from exc

    torch.manual_seed(args.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    use_bf16 = device == "cuda" and torch.cuda.is_bf16_supported()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    status_path = out_dir / "status.json"

    # 1. Load named corpus docs & track token boundaries so the Student Desk shows what doc is being read
    named_docs = _load_named_docs(Path(args.data_dir))
    if not named_docs:
        raise SystemExit(f"No training texts found in {args.data_dir}")
    texts = [t for _, t in named_docs]
    tok = ByteBPETokenizer()
    tok.train(texts, vocab_size=args.vocab_size)
    tok.save(out_dir / "tokenizer")

    all_ids: list[int] = []
    doc_spans: list[tuple[int, int, str]] = []
    for name, text in named_docs:
        ids = tok.encode(text, add_bos=True, add_eos=True)
        start = len(all_ids)
        all_ids.extend(ids)
        doc_spans.append((start, len(all_ids), name))

    def doc_for_offset(pos: int) -> str:
        for s, e, name in doc_spans:
            if s <= pos < e:
                return name
        return named_docs[0][0]

    tensor = torch.tensor(all_ids, dtype=torch.long)
    split = max(args.seq_len + 2, int(len(tensor) * 0.9))
    train_data = tensor[:split]
    val_data = tensor[split:]
    if len(val_data) <= args.seq_len + 2:
        raise ValueError(
            f"Validation split too small ({len(val_data)} tokens <= seq_len+2={args.seq_len + 2}). "
            "Add more training text or reduce --seq-len instead of leaking training tokens into validation."
        )

    def get_batch(data: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, int]:
        max_start = max(1, len(data) - args.seq_len - 1)
        starts = torch.randint(0, max_start, (args.micro_batch,))
        x = torch.stack([data[s : s + args.seq_len] for s in starts]).to(device)
        y = torch.stack([data[s + 1 : s + 1 + args.seq_len] for s in starts]).to(device)
        return x, y, int(starts[0].item())

    # 2. Build model from preset + optional ablation overrides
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
        norm_type=args.norm or base.norm_type,
        mlp_type=args.mlp or base.mlp_type,
        pos_emb_type=args.pos_emb or base.pos_emb_type,
    )
    model = SysHackTransformer(cfg).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    chinchilla_target = cfg.chinchilla_tokens(20.0)
    tokens_per_step = args.micro_batch * args.grad_accum * args.seq_len
    print(f"[train] device={device} bf16={use_bf16} params={n_params:,} tokens={len(all_ids):,} schedule={args.schedule}")

    decay_params = [p for n, p in model.named_parameters() if p.requires_grad and p.dim() >= 2 and "norm" not in n]
    nodecay_params = [p for n, p in model.named_parameters() if p.requires_grad and (p.dim() < 2 or "norm" in n)]
    optimizer = torch.optim.AdamW(
        [{"params": decay_params, "weight_decay": args.weight_decay}, {"params": nodecay_params, "weight_decay": 0.0}],
        lr=args.max_lr,
        betas=(0.9, 0.95),
        fused=(device == "cuda"),
    )

    metrics_file = (out_dir / "metrics.jsonl").open("w", encoding="utf-8")
    exams_file = (out_dir / "exams.jsonl").open("w", encoding="utf-8")
    t0 = time.time()
    last_val_loss: float | None = None
    last_val_ppl: float | None = None
    last_exam: dict | None = None
    last_sample: str = ""
    sample_prompt = torch.tensor([tok.encode("bool safe_", add_bos=True)], dtype=torch.long, device=device)

    for step in range(args.max_steps):
        lr = get_lr(step, args.max_steps, max_lr=args.max_lr, schedule=args.schedule)
        for pg in optimizer.param_groups:
            pg["lr"] = lr

        optimizer.zero_grad(set_to_none=True)
        step_loss = 0.0
        last_start_pos = 0
        for _ in range(args.grad_accum):
            x, y, start_pos = get_batch(train_data)
            last_start_pos = start_pos
            with torch.amp.autocast(device_type=device, dtype=torch.bfloat16, enabled=use_bf16):
                _, loss = model(x, y)
                assert loss is not None
                (loss / args.grad_accum).backward()
                step_loss += float(loss.item()) / args.grad_accum

        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()

        elapsed = time.time() - t0
        steps_done = step + 1
        eta_s = (elapsed / steps_done) * max(0, args.max_steps - steps_done)
        snippet_ids = train_data[last_start_pos : min(len(train_data), last_start_pos + 120)].tolist()
        reading_snippet = tok.decode(snippet_ids, skip_special=True).strip()[:420]
        current_doc = doc_for_offset(last_start_pos)

        if step % args.eval_every == 0 or step == args.max_steps - 1:
            model.eval()
            with torch.no_grad():
                vx, vy, _ = get_batch(val_data)
                with torch.amp.autocast(device_type=device, dtype=torch.bfloat16, enabled=use_bf16):
                    _, vloss = model(vx, vy)
                last_val_loss = float(vloss.item()) if vloss is not None else float("nan")
                last_val_ppl = math.exp(min(20.0, last_val_loss))
                if args.sample_tokens > 0:
                    gen = model.generate(sample_prompt, max_new_tokens=args.sample_tokens, temperature=0.8, top_k=30)
                    last_sample = tok.decode(gen[0].tolist(), skip_special=True)[:420]
            model.train()
            row = {
                "step": steps_done,
                "total_steps": args.max_steps,
                "lr": round(lr, 7),
                "train_loss": round(step_loss, 4),
                "val_loss": round(last_val_loss, 4),
                "val_ppl": round(last_val_ppl, 2),
                "elapsed_s": round(elapsed, 2),
            }
            metrics_file.write(json.dumps(row) + "\n")
            metrics_file.flush()
            print(row)

        if args.exam_every > 0 and (step == 0 or steps_done % args.exam_every == 0 or steps_done == args.max_steps):
            last_exam = run_standard_exam_torch(
                model=model, tokenizer=tok, device=device, use_bf16=use_bf16, step=steps_done
            )
            exams_file.write(json.dumps(last_exam) + "\n")
            exams_file.flush()
            print(f"[exam @ step {steps_done}] grade={last_exam['grade']} score={last_exam['score_pct']}% bpb={last_exam['bpb']} mcq={last_exam['mcq_correct']}/{last_exam['mcq_total']} safety={last_exam['safety_correct']}/{last_exam['safety_total']}")

        phase = _wsd_phase(step, args.max_steps) if args.schedule == "wsd" else (
            "done" if steps_done >= args.max_steps else ("warmup" if step < max(1, int(args.max_steps * 0.05)) else "studying")
        )
        _write_json_atomic(
            status_path,
            {
                "run_name": out_dir.name,
                "state": phase,
                "step": steps_done,
                "total_steps": args.max_steps,
                "elapsed_s": round(elapsed, 2),
                "eta_s": round(eta_s, 2),
                "tokens_seen": steps_done * tokens_per_step,
                "tokens_total": args.max_steps * tokens_per_step,
                "chinchilla_target": chinchilla_target,
                "train_loss": round(step_loss, 4),
                "val_loss": round(last_val_loss, 4) if last_val_loss is not None else None,
                "val_ppl": round(last_val_ppl, 2) if last_val_ppl is not None else None,
                "lr": lr,
                "schedule": args.schedule,
                "device": device,
                "bf16": use_bf16,
                "preset": args.preset,
                "params": n_params,
                "vocab_size": tok.vocab_size,
                "current_doc": current_doc,
                "reading_snippet": reading_snippet,
                "student_sample": last_sample,
                "latest_exam": last_exam,
            },
        )

    metrics_file.close()
    exams_file.close()
    ckpt_path = out_dir / "checkpoint.pt"
    torch.save({"config": cfg.to_dict(), "model": model.state_dict(), "args": vars(args)}, ckpt_path)
    print(f"[train] saved checkpoint to {ckpt_path}")


if __name__ == "__main__":
    main()
