"""Agent-Computer Interface (ACI) for systems engineering tasks.

Grounded in SWE-agent (arXiv:2405.15793) and EnIGMA (arXiv:2409.16165):
- Structured, bounded tools instead of raw unmanaged shell interaction
- Strict path confinement to sandbox workspace directory
- Output truncation & deterministic timeouts to prevent context blowout
- Local BM25 RAG lookup over curated curriculum docs
"""

from __future__ import annotations

import json
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from src.agent.rag import BM25Index
from src.rl.verifiers import find_c_compiler

MAX_OBS_CHARS = 4000


@dataclass
class ToolResult:
    tool: str
    ok: bool
    observation: str


class SystemsACI:
    """Constrained, safe ACI confined to a single workspace directory."""

    def __init__(self, workspace_dir: str | Path, knowledge_dir: str | Path | None = None) -> None:
        self.workspace = Path(workspace_dir).resolve()
        self.workspace.mkdir(parents=True, exist_ok=True)
        self.rag = BM25Index.from_directory(knowledge_dir) if knowledge_dir else None

    def _safe_path(self, rel_path: str) -> Path:
        target = (self.workspace / rel_path).resolve()
        if target != self.workspace and self.workspace not in target.parents:
            raise ValueError(f"Path escapes sandbox workspace: {rel_path}")
        return target

    @staticmethod
    def _truncate(text: str, limit: int = MAX_OBS_CHARS) -> str:
        if len(text) <= limit:
            return text
        half = limit // 2
        return f"{text[:half]}\n...[truncated {len(text) - limit} chars]...\n{text[-half:]}"

    def execute(self, tool_name: str, args: dict[str, Any]) -> ToolResult:
        try:
            if tool_name == "write_file":
                p = self._safe_path(str(args["path"]))
                p.parent.mkdir(parents=True, exist_ok=True)
                content = str(args["content"])
                p.write_text(content, encoding="utf-8")
                return ToolResult(tool_name, True, f"Wrote {len(content)} bytes to {p.relative_to(self.workspace)}")

            if tool_name == "read_file_window":
                p = self._safe_path(str(args["path"]))
                start = max(1, int(args.get("start_line", 1)))
                end = int(args.get("end_line", start + 120))
                lines = p.read_text(encoding="utf-8", errors="replace").splitlines()
                slice_lines = [f"{i:4d}: {lines[i - 1]}" for i in range(start, min(end, len(lines)) + 1)]
                body = "\n".join(slice_lines) if slice_lines else "(empty range)"
                return ToolResult(tool_name, True, self._truncate(f"[{p.name} lines {start}-{min(end, len(lines))} of {len(lines)}]\n{body}"))

            if tool_name == "compile_c":
                compiler = find_c_compiler()
                if compiler is None:
                    return ToolResult(tool_name, False, "Error: gcc/clang not found on PATH")
                sources = [str(self._safe_path(str(s))) for s in args["sources"]]
                out_path = self._safe_path(str(args.get("output", "a.out")))
                flags = list(args.get("flags", ["-std=c11", "-Wall", "-Wextra", "-Werror"]))
                res = subprocess.run(
                    [compiler, *flags, *sources, "-o", str(out_path)],
                    cwd=self.workspace,
                    capture_output=True,
                    text=True,
                    timeout=10,
                )
                ok = res.returncode == 0
                obs = "Compilation succeeded." if ok else f"Compile error (rc={res.returncode}):\n{res.stderr}"
                return ToolResult(tool_name, ok, self._truncate(obs))

            if tool_name == "run_binary":
                binary = self._safe_path(str(args["path"]))
                cmd_args = [str(a) for a in args.get("args", [])]
                res = subprocess.run(
                    [str(binary), *cmd_args],
                    cwd=self.workspace,
                    input=str(args.get("stdin", "")),
                    capture_output=True,
                    text=True,
                    timeout=float(args.get("timeout_s", 5.0)),
                )
                obs = f"exit={res.returncode}\nstdout:\n{res.stdout}\nstderr:\n{res.stderr}"
                return ToolResult(tool_name, res.returncode == 0, self._truncate(obs))

            if tool_name == "search_knowledge":
                if self.rag is None:
                    return ToolResult(tool_name, False, "No knowledge index configured.")
                hits = self.rag.search(str(args["query"]), top_k=int(args.get("top_k", 3)))
                if not hits:
                    return ToolResult(tool_name, True, "No relevant documentation hits.")
                formatted = [f"--- [{score:.2f}] {chunk.source} ---\n{chunk.text}" for score, chunk in hits]
                return ToolResult(tool_name, True, self._truncate("\n\n".join(formatted)))

            return ToolResult(tool_name, False, f"Unknown tool: {tool_name}")
        except Exception as exc:
            return ToolResult(tool_name, False, f"Tool error ({type(exc).__name__}): {exc}")

    @staticmethod
    def tool_specs_json() -> str:
        specs = [
            {"name": "write_file", "args": {"path": "str", "content": "str"}},
            {"name": "read_file_window", "args": {"path": "str", "start_line": "int", "end_line": "int"}},
            {"name": "compile_c", "args": {"sources": ["str"], "output": "str", "flags": ["str"]}},
            {"name": "run_binary", "args": {"path": "str", "args": ["str"], "stdin": "str"}},
            {"name": "search_knowledge", "args": {"query": "str", "top_k": "int"}},
        ]
        return json.dumps(specs, indent=2)
