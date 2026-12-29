"""QLoRA 4-bit SFT script tuned for RTX 4050 Laptop GPU (6 GiB VRAM)."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.live_feed import emit_live_event

SYSTEM = (
    "You are a C11 systems engineer. Output ONLY a single ```c ... ``` block "
    "implementing the requested function(s) with no main(), no printf/puts, "
    "and zero warnings under -Wall -Wextra -Werror."
)


def main() -> None:
    parser = argparse.ArgumentParser(description="4-bit QLoRA SFT for systems engineering specialization.")
    parser.add_argument("--model", default="Qwen/Qwen2.5-Coder-1.5B-Instruct")
    parser.add_argument("--dataset", required=True, help="JSONL with {'prompt': ..., 'completion': ...}")
    parser.add_argument("--output", default=".cache/lora_out")
    parser.add_argument("--max-seq-len", type=int, default=1024)
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--lora-r", type=int, default=16)
    parser.add_argument("--lora-alpha", type=int, default=32)
    args = parser.parse_args()

    try:
        import torch
        from datasets import load_dataset
        from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
        from transformers import (
            AutoModelForCausalLM,
            AutoTokenizer,
            BitsAndBytesConfig,
            DataCollatorForLanguageModeling,
            Trainer,
            TrainingArguments,
        )
    except ImportError as exc:
        raise SystemExit(
            "Install QLoRA deps inside your venv first:\n"
            "  pip install transformers peft bitsandbytes datasets accelerate"
        ) from exc

    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_use_double_quant=True,
        bnb_4bit_compute_dtype=torch.bfloat16,
    )
    tokenizer = AutoTokenizer.from_pretrained(args.model, use_fast=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    emit_live_event("gpu_train", f"Loading 4-bit QLoRA model ({args.model}) on RTX 4050...", progress=0, total=1)
    model = AutoModelForCausalLM.from_pretrained(
        args.model,
        quantization_config=bnb_config,
        device_map="auto",
        dtype=torch.bfloat16,
        use_kernels=False,
    )
    model = prepare_model_for_kbit_training(model)
    lora_cfg = LoraConfig(
        r=args.lora_r,
        lora_alpha=args.lora_alpha,
        lora_dropout=0.05,
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
        bias="none",
        task_type="CAUSAL_LM",
    )
    model = get_peft_model(model, lora_cfg)
    model.print_trainable_parameters()

    ds = load_dataset("json", data_files=args.dataset, split="train")

    def format_and_tok(row: dict) -> dict:
        if "prompt" in row and "completion" in row:
            messages = [
                {"role": "system", "content": SYSTEM},
                {"role": "user", "content": row["prompt"]},
                {"role": "assistant", "content": row["completion"].strip()},
            ]
            text = tokenizer.apply_chat_template(messages, tokenize=False)
            return tokenizer(text, truncation=True, max_length=args.max_seq_len, add_special_tokens=False)
        return tokenizer(row["text"], truncation=True, max_length=args.max_seq_len)

    if "task_id" in ds.column_names and len(set(ds["task_id"])) >= 5:
        unique_ids = sorted(set(ds["task_id"]))
        import random
        rng = random.Random(42)
        rng.shuffle(unique_ids)
        n_eval = max(1, int(len(unique_ids) * 0.1))
        eval_ids = set(unique_ids[:n_eval])
        train_ds = ds.filter(lambda r: r["task_id"] not in eval_ids).map(format_and_tok, remove_columns=ds.column_names)
        eval_ds = ds.filter(lambda r: r["task_id"] in eval_ids).map(format_and_tok, remove_columns=ds.column_names)
    else:
        tok_ds = ds.map(format_and_tok, remove_columns=ds.column_names)
        train_ds, eval_ds = tok_ds, None

    out_dir = Path(args.output)
    out_dir.mkdir(parents=True, exist_ok=True)

    train_args = TrainingArguments(
        output_dir=str(out_dir),
        per_device_train_batch_size=1,
        gradient_accumulation_steps=4,
        num_train_epochs=args.epochs,
        learning_rate=args.lr,
        lr_scheduler_type="cosine",
        warmup_steps=1,
        bf16=torch.cuda.is_bf16_supported(),
        gradient_checkpointing=True,
        optim="paged_adamw_8bit",
        logging_steps=1,
        eval_strategy="epoch" if eval_ds is not None else "no",
        save_strategy="epoch",
        report_to="none",
    )
    trainer = Trainer(
        model=model,
        args=train_args,
        train_dataset=train_ds,
        eval_dataset=eval_ds,
        data_collator=DataCollatorForLanguageModeling(tokenizer, mlm=False),
    )
    emit_live_event("gpu_train", f"Training QLoRA on {len(train_ds)} verified examples ({args.epochs} epochs)...", progress=1, total=2)
    trainer.train()
    model.save_pretrained(str(out_dir / "adapter"))
    tokenizer.save_pretrained(str(out_dir / "adapter"))
    emit_live_event("gpu_train", f"Saved LoRA adapter to {out_dir / 'adapter'}", status="done", progress=2, total=2)
    print(f"[qlora] saved adapter to {out_dir / 'adapter'}")


if __name__ == "__main__":
    main()
