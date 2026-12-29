"""Agent-Computer Interface (ACI) for systems engineering tasks.

Grounded in SWE-agent (arXiv:2405.15793) and EnIGMA (arXiv:2409.16165).

HONEST SECURITY BOUNDARY:
- `write_file` / `read_file_window` enforce lexical + resolved path confinement
  to `workspace_dir` (and reject symlink escapes).
- `compile_c` / `run_binary` enforce OS-level filesystem & network isolation
  ONLY when Docker or Podman is available (`--network=none --cap-drop=ALL
  --security-opt=no-new-privileges --pids-limit=64 --memory=256m --cpus=1.0
  --user=65534:65534`, mounting only `workspace_dir` at `/work`).
- Without a container runtime, `compile_c` / `run_binary` FAIL CLOSED unless
  `allow_local_unsafe=True` is explicitly passed (bare-host execution CANNOT
  stop a compiled C binary from opening files outside `workspace_dir`!).
- Caller-supplied compiler flags are rejected; only `FIXED_CFLAGS` are used.
"""

from __future__ import annotations

import json
import os
import shlex
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from src.agent.rag import BM25Index
from src.rl.verifiers import (
    DEFAULT_CONTAINER_IMAGE,
    FIXED_CFLAGS,
    SAN_FLAGS,
    detect_container_runtime,
    find_c_compiler,
)

MAX_OBS_CHARS = 4000


@dataclass
class ToolResult:
    tool: str
    ok: bool
    observation: str


class SystemsACI:
    """Structured ACI; enforces container isolation for compile/run when available."""

    def __init__(
        self,
        workspace_dir: str | Path,
        knowledge_dir: str | Path | None = None,
        allow_local_unsafe: bool | None = None,
    ) -> None:
        self.workspace = Path(workspace_dir).resolve()
        self.workspace.mkdir(parents=True, exist_ok=True)
        self.rag = BM25Index.from_directory(knowledge_dir) if knowledge_dir else None
        if allow_local_unsafe is None:
            allow_local_unsafe = os.environ.get("SYSHACK_ALLOW_LOCAL_UNSAFE", "0") == "1"
        self.allow_local_unsafe = bool(allow_local_unsafe)

    def _safe_path(self, rel_path: str) -> Path:
        raw = self.workspace / rel_path
        target = raw.resolve()
        if target != self.workspace and self.workspace not in target.parents:
            raise ValueError(f"Path escapes sandbox workspace: {rel_path}")
        if raw.is_symlink():
            raise ValueError(f"Symlinks are not allowed inside workspace: {rel_path}")
        return target

    @staticmethod
    def _truncate(text: str, limit: int = MAX_OBS_CHARS) -> str:
        if len(text) <= limit:
            return text
        half = limit // 2
        return f"{text[:half]}\n...[truncated {len(text) - limit} chars]...\n{text[-half:]}"

    def _pack_workspace_b64(self) -> str:
        import base64, io, tarfile
        buf = io.BytesIO()
        with tarfile.open(fileobj=buf, mode="w:gz") as tf:
            for p in sorted(self.workspace.rglob("*")):
                if p.is_file() and not p.is_symlink() and p.stat().st_size <= 2_000_000:
                    tf.add(p, arcname=p.relative_to(self.workspace).as_posix())
        return base64.b64encode(buf.getvalue()).decode("ascii")

    def _run_in_container(self, runtime: str, shell_cmd: str, stdin_data: str = "", timeout_s: float = 10.0) -> subprocess.CompletedProcess[str]:
        import math, uuid
        uid_arg = f"{os.getuid()}:{os.getgid()}" if (hasattr(os, "getuid") and os.getuid() != 0) else "65534:65534"
        cname = f"syshack_aci_{uuid.uuid4().hex[:12]}"
        sec_limit = max(1, int(math.ceil(timeout_s)))
        if os.name == "nt":
            # Stage workspace via base64 tar env on Windows to avoid Docker /host_mnt/e stale file handle
            ws_b64 = self._pack_workspace_b64()
            wrapped = (
                f"mkdir -p /tmp/work && cd /tmp/work && "
                f"printf '%s' \"$SYSHACK_WS_B64\" | base64 -d | tar -xzf - && "
                f"timeout -s KILL {sec_limit}s sh -c {shlex.quote(shell_cmd)}"
            )
            cmd = [
                runtime, "run", "--rm", "-i",
                "--name", cname,
                "--network=none",
                "--read-only",
                "--tmpfs", "/tmp:rw,exec,size=64m,mode=1777",
                "--cap-drop=ALL",
                "--security-opt=no-new-privileges",
                "--pids-limit=64",
                "--memory=256m",
                "--cpus=1.0",
                f"--user={uid_arg}",
                "-e", f"SYSHACK_WS_B64={ws_b64}",
                "-w", "/tmp",
                DEFAULT_CONTAINER_IMAGE,
                "sh", "-c", wrapped,
            ]
        else:
            cmd = [
                runtime, "run", "--rm", "-i",
                "--name", cname,
                "--network=none",
                "--read-only",
                "--tmpfs", "/tmp:rw,noexec,size=16m,mode=1777",
                "--cap-drop=ALL",
                "--security-opt=no-new-privileges",
                "--pids-limit=64",
                "--memory=256m",
                "--cpus=1.0",
                f"--user={uid_arg}",
                "-v", f"{self.workspace}:/work:rw",
                "-w", "/work",
                DEFAULT_CONTAINER_IMAGE,
                "sh", "-c", f"timeout -s KILL {sec_limit}s sh -c {shlex.quote(shell_cmd)}",
            ]
        try:
            return subprocess.run(cmd, input=stdin_data, capture_output=True, text=True, timeout=timeout_s + 5.0)
        except subprocess.TimeoutExpired:
            try:
                subprocess.run([runtime, "rm", "-f", cname], capture_output=True, text=True, timeout=5.0)
            except Exception:
                pass
            raise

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
                if "flags" in args and args["flags"]:
                    return ToolResult(tool_name, False, "Error: custom compiler flags are disallowed; FIXED_CFLAGS are enforced.")
                sources = [self._safe_path(str(s)).relative_to(self.workspace).as_posix() for s in args["sources"]]
                out_rel = self._safe_path(str(args.get("output", "a.out"))).relative_to(self.workspace).as_posix()
                runtime = detect_container_runtime()
                if runtime is not None:
                    cflags = " ".join((*FIXED_CFLAGS, *SAN_FLAGS))
                    srcs = " ".join(shlex.quote(s) for s in sources)
                    if os.name == "nt":
                        cmd_c = f"gcc {cflags} {srcs} -o {shlex.quote(out_rel)} && printf '__BIN_B64__\\n' && base64 {shlex.quote(out_rel)}"
                        res = self._run_in_container(runtime, cmd_c, timeout_s=15.0)
                        if res.returncode == 0 and "__BIN_B64__" in res.stdout:
                            import base64
                            b64_part = res.stdout.split("__BIN_B64__", 1)[1].strip()
                            out_p = self._safe_path(out_rel)
                            out_p.parent.mkdir(parents=True, exist_ok=True)
                            out_p.write_bytes(base64.b64decode(b64_part))
                    else:
                        res = self._run_in_container(runtime, f"gcc {cflags} {srcs} -o {shlex.quote(out_rel)}", timeout_s=15.0)
                elif self.allow_local_unsafe:
                    compiler = find_c_compiler()
                    if compiler is None:
                        return ToolResult(tool_name, False, "Error: gcc/clang not found on PATH")
                    res = subprocess.run(
                        [compiler, *FIXED_CFLAGS, *[str(self.workspace / s) for s in sources], "-o", str(self.workspace / out_rel)],
                        cwd=self.workspace,
                        capture_output=True,
                        text=True,
                        timeout=10,
                    )
                else:
                    return ToolResult(
                        tool_name, False,
                        "Sandbox required: no Docker/Podman runtime available. Refusing bare-host compile_c.",
                    )
                ok = res.returncode == 0
                obs = "Compilation succeeded." if ok else f"Compile error (rc={res.returncode}):\n{res.stderr}"
                return ToolResult(tool_name, ok, self._truncate(obs))

            if tool_name == "run_binary":
                bin_rel = self._safe_path(str(args["path"])).relative_to(self.workspace).as_posix()
                cmd_args = [str(a) for a in args.get("args", [])]
                stdin_data = str(args.get("stdin", ""))
                timeout_s = float(args.get("timeout_s", 5.0))
                runtime = detect_container_runtime()
                if runtime is not None:
                    quoted_args = " ".join(shlex.quote(a) for a in cmd_args)
                    res = self._run_in_container(
                        runtime,
                        f"chmod +x {shlex.quote(bin_rel)} && ASAN_OPTIONS=detect_leaks=0 {shlex.quote('./' + bin_rel)} {quoted_args}",
                        stdin_data=stdin_data,
                        timeout_s=timeout_s * 3.0,
                    )
                elif self.allow_local_unsafe:
                    res = subprocess.run(
                        [str(self.workspace / bin_rel), *cmd_args],
                        cwd=self.workspace,
                        input=stdin_data,
                        capture_output=True,
                        text=True,
                        timeout=timeout_s,
                    )
                else:
                    return ToolResult(
                        tool_name, False,
                        "Sandbox required: no Docker/Podman runtime available. Refusing unconfined bare-host run_binary.",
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
            {"name": "compile_c", "args": {"sources": ["str"], "output": "str"}},
            {"name": "run_binary", "args": {"path": "str", "args": ["str"], "stdin": "str"}},
            {"name": "search_knowledge", "args": {"query": "str", "top_k": "int"}},
        ]
        return json.dumps(specs, indent=2)
