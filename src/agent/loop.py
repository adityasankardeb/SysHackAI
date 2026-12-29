"""ReAct + Reflexion agent loop using any OpenAI-compatible local/cloud endpoint.

Enforces EnIGMA anti-soliloquizing discipline: parses one explicit <tool_call> JSON
block per step, executes it in SystemsACI, and injects the real <tool_result>.
Saves full trajectories to JSONL for ReST^EM / SFT self-improvement.
"""

from __future__ import annotations

import argparse
import json
import re
import urllib.request
from pathlib import Path
from typing import Any

from src.agent.aci import SystemsACI

_TOOL_CALL_RE = re.compile(r"<tool_call>\s*(\{.*?\})\s*</tool_call>", re.DOTALL)
_DONE_RE = re.compile(r"<done>(.*?)</done>", re.DOTALL)

SYSTEM_PROMPT = f"""You are a disciplined systems engineering AI operating inside a sandboxed ACI.
Available tools:
{SystemsACI.tool_specs_json()}

Rules (anti-soliloquizing):
1. Never fabricate compiler output, test results, or file contents.
2. Each turn, think briefly inside <think>...</think>, then emit EXACTLY ONE:
   - <tool_call>{{"tool": "...", "args": {{...}}}}</tool_call>
   - OR <done>concise final summary once verified</done>
3. Always compile C code with -Wall -Wextra -Werror and run it before declaring done.
"""


def _chat_completion(base_url: str, model: str, messages: list[dict[str, str]], api_key: str = "local") -> str:
    url = base_url.rstrip("/") + "/chat/completions"
    payload = json.dumps({"model": model, "messages": messages, "temperature": 0.2}).encode("utf-8")
    req = urllib.request.Request(
        url,
        data=payload,
        headers={"Content-Type": "application/json", "Authorization": f"Bearer {api_key}"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=120) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    return str(data["choices"][0]["message"]["content"])


def parse_tool_call(text: str) -> tuple[str, dict[str, Any]] | None:
    match = _TOOL_CALL_RE.search(text)
    if not match:
        return None
    obj = json.loads(match.group(1))
    return str(obj["tool"]), dict(obj.get("args", {}))


def run_agent(
    task: str,
    base_url: str,
    model: str,
    workspace_dir: Path,
    knowledge_dir: Path | None = None,
    max_steps: int = 12,
    log_path: Path | None = None,
) -> dict[str, Any]:
    aci = SystemsACI(workspace_dir=workspace_dir, knowledge_dir=knowledge_dir)
    messages: list[dict[str, str]] = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": task},
    ]
    steps: list[dict[str, Any]] = []
    finished = False
    compiled = False
    ran = False

    for step_idx in range(max_steps):
        reply = _chat_completion(base_url, model, messages)
        messages.append({"role": "assistant", "content": reply})

        done_m = _DONE_RE.search(reply)
        if done_m:
            if compiled and ran:
                steps.append({"step": step_idx, "assistant": reply, "done": done_m.group(1).strip()})
                finished = True
                break
            messages.append({"role": "user", "content": "<tool_result>Not accepted: compile and run your code first.</tool_result>"})
            steps.append({"step": step_idx, "assistant": reply, "error": "done_without_compile_and_run"})
            continue

        try:
            call = parse_tool_call(reply)
        except Exception as exc:
            obs = f"Invalid <tool_call> JSON: {exc}. Emit a single valid JSON object inside <tool_call>...</tool_call>."
            messages.append({"role": "user", "content": f"<tool_result>{obs}</tool_result>"})
            steps.append({"step": step_idx, "assistant": reply, "error": obs})
            continue

        if call is None:
            obs = "No <tool_call> or <done> found. Do not guess outputs; invoke a tool or finish with <done>."
            messages.append({"role": "user", "content": f"<tool_result>{obs}</tool_result>"})
            steps.append({"step": step_idx, "assistant": reply, "error": obs})
            continue

        tool_name, args = call
        result = aci.execute(tool_name, args)
        if tool_name == "write_file" and result.ok:
            compiled, ran = False, False
        elif tool_name == "compile_c":
            compiled, ran = result.ok, False
        elif tool_name == "run_binary":
            ran = compiled and result.ok
        messages.append({"role": "user", "content": f"<tool_result>{result.observation}</tool_result>"})
        steps.append({"step": step_idx, "tool": tool_name, "args": args, "ok": result.ok, "obs": result.observation})

    trajectory = {"task": task, "model": model, "finished": finished, "steps": steps}
    if log_path is not None:
        log_path.parent.mkdir(parents=True, exist_ok=True)
        with log_path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(trajectory, ensure_ascii=False) + "\n")
    return trajectory


def main() -> None:
    parser = argparse.ArgumentParser(description="Run SysHackAI ReAct+ACI agent loop.")
    parser.add_argument("--base-url", default="http://localhost:11434/v1")
    parser.add_argument("--model", required=True)
    parser.add_argument("--task", required=True)
    parser.add_argument("--workspace", default=".cache/agent_workspace")
    parser.add_argument("--knowledge", default="data/seed")
    parser.add_argument("--log", default=".cache/logs/trajectories.jsonl")
    parser.add_argument("--max-steps", type=int, default=12)
    args = parser.parse_args()
    traj = run_agent(
        task=args.task,
        base_url=args.base_url,
        model=args.model,
        workspace_dir=Path(args.workspace),
        knowledge_dir=Path(args.knowledge),
        max_steps=args.max_steps,
        log_path=Path(args.log),
    )
    print(f"Finished={traj['finished']} | steps={len(traj['steps'])} | log={args.log}")


if __name__ == "__main__":
    main()
