"""Compiler-verified Dr. GRPO reinforcement learning via HuggingFace TRL."""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.eval_coder_loop import extract_c_code
from src.rl.verifiers import verify_c_solution

MODEL = ".cache/merged"
SYSTEM = (
    "You are a C11 systems engineer. Output ONLY a single ```c ... ``` block "
    "implementing the requested function(s) with no main(), no printf/puts, "
    "and zero warnings under -Wall -Wextra -Werror."
)


def compiler_reward(completions, harness, expected_stdout, forbidden, **kwargs):
    rewards = []
    for completion, h, expected, banned in zip(completions, harness, expected_stdout, forbidden):
        text = completion[0]["content"] if isinstance(completion, list) else str(completion)
        code = extract_c_code(text)
        result = verify_c_solution(
            code,
            h,
            expected_stdout=expected,
            forbidden_calls=banned.split(),
        )
        rewards.append(result.reward)
    return rewards


def main() -> None:
    import torch
    from datasets import Dataset
    from peft import LoraConfig
    from transformers import AutoModelForCausalLM, BitsAndBytesConfig
    from trl import GRPOConfig, GRPOTrainer

    with open(ROOT / "benchmarks" / "tasks.json", encoding="utf-8") as f:
        tasks = json.load(f)
    rows = [
        {
            "prompt": [{"role": "system", "content": SYSTEM}, {"role": "user", "content": t["prompt"]}],
            "harness": t["harness"],
            "expected_stdout": t["expected_stdout"],
            "forbidden": " ".join(t.get("forbidden_calls", [])),
        }
        for t in tasks
        if t.get("split", "test") == "train"
    ]

    quant = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_compute_dtype=torch.bfloat16)
    model = AutoModelForCausalLM.from_pretrained(MODEL, quantization_config=quant, device_map="auto")
    config = GRPOConfig(
        output_dir=".cache/grpo_out",
        loss_type="dr_grpo",
        scale_rewards=False,
        beta=0.04,
        num_generations=4,
        per_device_train_batch_size=4,
        max_completion_length=512,
        gradient_checkpointing=True,
    )
    trainer = GRPOTrainer(
        model=model,
        reward_funcs=compiler_reward,
        args=config,
        train_dataset=Dataset.from_list(rows),
        peft_config=LoraConfig(r=16, lora_alpha=32, target_modules="all-linear", task_type="CAUSAL_LM"),
    )
    trainer.train()
    trainer.save_model(".cache/grpo_out/adapter")


if __name__ == "__main__":
    main()
