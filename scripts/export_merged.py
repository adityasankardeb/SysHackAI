"""Merge a trained LoRA adapter back into the base HuggingFace model for GGUF/Ollama export."""

from __future__ import annotations

import argparse
from pathlib import Path


def main() -> None:
    p = argparse.ArgumentParser(description="Merge LoRA adapter into FP16 base model.")
    p.add_argument("--base", default="Qwen/Qwen2.5-Coder-1.5B-Instruct")
    p.add_argument("--adapter", default=".cache/lora_out/adapter")
    p.add_argument("--out", default=".cache/merged")
    args = p.parse_args()

    import torch
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    base = AutoModelForCausalLM.from_pretrained(args.base, torch_dtype=torch.float16)
    merged = PeftModel.from_pretrained(base, args.adapter).merge_and_unload()
    merged.save_pretrained(str(out))
    AutoTokenizer.from_pretrained(args.adapter).save_pretrained(str(out))
    print(f"[export] merged model saved to {out}")


if __name__ == "__main__":
    main()
