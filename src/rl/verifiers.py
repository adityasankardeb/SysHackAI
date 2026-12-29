"""Locked-down, execution-based verifiable reward engine (RLVR).

Security & anti-reward-hacking design:
1. Container isolation first (`docker` or `podman`) with:
   - `--network=none`
   - `--read-only` root + `--tmpfs /work:rw,exec,size=64m`
   - `--cap-drop=ALL`, `--security-opt=no-new-privileges`
   - `--pids-limit=64`, `--memory=256m`, `--cpus=1.0`
   - `--user=65534:65534` (nobody)
   - Only a fresh temp dir containing `solution.c` and `harness.c` is mounted `:ro`.
2. Fail-closed default: `sandbox_mode="auto"` uses Docker/Podman when available
   and refuses bare-host execution unless `allow_local_unsafe=True` (or env
   `SYSHACK_ALLOW_LOCAL_UNSAFE=1`) is explicitly set for local dev / trusted oracles.
3. Fixed immutable compiler flags (`FIXED_CFLAGS`) — callers cannot inject flags.
4. Anti-cheat verification:
   - Static screen on `solution.c` blocks constructor/destructor attributes,
     inline asm, shell/process/exit calls, absolute or `..` `#include` paths,
     and redefinitions of `main`/stdio/exit symbols.
   - Separate compilation (`solution.o`, `harness.o`, `grader_main.o`) so candidate
     macros (`#define assert`) can never leak into `harness.c`.
   - Separate-process secret nonce check: `grader_main.c` prints a per-run
     cryptographic nonce ONLY after `harness`'s renamed `syshack_harness_main`
     returns `0`. Early `exit(0)`, faking `"OK"`, or constructor hijacks fail!
"""

from __future__ import annotations

import os
import re
import secrets
import shutil
import subprocess
import tempfile
from dataclasses import dataclass
from pathlib import Path

FIXED_CFLAGS: tuple[str, ...] = (
    "-std=c11",
    "-O2",
    "-Wall",
    "-Wextra",
    "-Werror",
    "-fno-common",
    "-fstack-protector-strong",
)

DEFAULT_CONTAINER_IMAGE = os.environ.get("SYSHACK_SANDBOX_IMAGE", "gcc:14-bookworm")

# Matches dangerous preprocessor include targets (absolute paths, Windows drives, traversal).
_BAD_INCLUDE_RE = re.compile(r'^\s*#\s*include\s*[<"]\s*(?:/|\\|\.\.|[A-Za-z]:)', re.MULTILINE)
_BAD_PRAGMA_RE = re.compile(r'^\s*#\s*pragma\b', re.MULTILINE)
_BAD_ATTR_RE = re.compile(r'__attribute__\s*\(\s*\([^)]*\b(?:constructor|destructor|section|alias|weak)\b', re.MULTILINE)
_BAD_ASM_RE = re.compile(r'\b(?:__asm__|__asm|asm)\b')
_FORBIDDEN_CALLS_RE = re.compile(
    r'\b(?:system|popen|pclose|fork|vfork|clone|execve|execvp|execl|execlp|execle|'
    r'syscall|exit|_exit|_Exit|quick_exit|abort|atexit|at_quick_exit|signal|sigaction|'
    r'longjmp|setjmp|freopen|dlopen|dlsym|mmap|mprotect|ptrace|remove|unlink|rename|'
    r'puts|putchar|fputs|printf|fprintf|vprintf|vfprintf|fwrite|write|open|openat|fopen)\s*\('
)
_REDEF_MAIN_RE = re.compile(r'\b(?:main|puts|printf|fprintf|exit|_exit|_Exit|abort)\s*\([^)]*\)\s*\{')


@dataclass
class VerifyResult:
    passed: bool
    reward: float
    compiled: bool
    stage: str
    stdout: str
    stderr: str
    exit_code: int
    sandbox: str = "none"


def find_c_compiler() -> str | None:
    for candidate in ("gcc", "clang", r"D:\mingw\ucrt64\bin\gcc.exe"):
        found = shutil.which(candidate)
        if found:
            return found
        if os.path.isfile(candidate):
            return candidate
    return None


def detect_container_runtime() -> str | None:
    for rt in ("docker", "podman"):
        if shutil.which(rt):
            return rt
    return None


def _strip_comments_and_strings(code: str) -> str:
    """Strip C comments and string/char literals before identifier scanning."""
    pattern = re.compile(
        r'//[^\n]*|/\*[\s\S]*?\*/|"(?:\\.|[^"\\])*"|\'(?:\\.|[^\'\\])*\'',
        re.MULTILINE,
    )
    return pattern.sub(" ", code)


def scan_suspicious_c(solution_code: str) -> str | None:
    """Return a rejection reason if candidate C code contains cheat/escape patterns."""
    if "\x00" in solution_code:
        return "null byte in source"
    if _BAD_INCLUDE_RE.search(solution_code):
        return "forbidden include path (absolute, drive, or '..')"
    if _BAD_PRAGMA_RE.search(solution_code):
        return "forbidden #pragma directive"
    cleaned = _strip_comments_and_strings(solution_code)
    if _BAD_ATTR_RE.search(cleaned):
        return "forbidden __attribute__ (constructor/destructor/section/alias/weak)"
    if _BAD_ASM_RE.search(cleaned):
        return "forbidden inline assembly"
    m_redef = _REDEF_MAIN_RE.search(cleaned)
    if m_redef:
        return f"forbidden symbol redefinition: {m_redef.group(0).strip()[:40]}"
    m_call = _FORBIDDEN_CALLS_RE.search(cleaned)
    if m_call:
        return f"forbidden libc/process/IO call in solution: {m_call.group(0).strip()}"
    return None


def _scrubbed_env(tmp_dir: Path) -> dict[str, str]:
    """Minimal environment with no user secrets, tokens, or HOME."""
    env: dict[str, str] = {
        "PATH": os.environ.get("PATH", ""),
        "TEMP": str(tmp_dir),
        "TMP": str(tmp_dir),
        "TMPDIR": str(tmp_dir),
    }
    if os.name == "nt" and "SYSTEMROOT" in os.environ:
        env["SYSTEMROOT"] = os.environ["SYSTEMROOT"]
    return env


def _grader_main_source(nonce: str) -> str:
    return (
        "#include <stdio.h>\n"
        "int syshack_harness_main(int argc, char **argv);\n"
        "int main(int argc, char **argv) {\n"
        "    int rc = syshack_harness_main(argc, argv);\n"
        "    if (rc == 0) {\n"
        f'        printf("\\n__SYSHACK_NONCE__:{nonce}\\n");\n'
        "        fflush(stdout);\n"
        "    }\n"
        "    return rc;\n"
        "}\n"
    )


def _check_output_and_nonce(
    raw_stdout: str,
    nonce: str,
    expected_stdout: str | None,
) -> tuple[bool, str, str]:
    """Verify the grader-owned nonce line and exact program output from Python."""
    marker = f"__SYSHACK_NONCE__:{nonce}"
    lines = raw_stdout.splitlines()
    if not lines or lines[-1].strip() != marker:
        return False, raw_stdout, "Missing grader nonce (possible early exit, crash, or stdout hijack)"
    # Reject any duplicate/forged nonce appearance earlier in stdout.
    if sum(1 for ln in lines if marker in ln) != 1:
        return False, raw_stdout, "Duplicate grader nonce detected"
    user_stdout = "\n".join(lines[:-1]).strip()
    if expected_stdout is not None and user_stdout != expected_stdout.strip():
        return False, user_stdout, f"Expected: {expected_stdout.strip()!r}, Got: {user_stdout!r}"
    return True, user_stdout, ""


def _verify_in_container(
    runtime: str,
    src_dir: Path,
    nonce: str,
    expected_stdout: str | None,
    timeout_s: float,
    stdin_data: str | None = None,
    image: str = DEFAULT_CONTAINER_IMAGE,
) -> VerifyResult:
    cflags = " ".join(FIXED_CFLAGS)
    # Compile solution, harness, and grader_main separately; execute inside /work with zero network & RO root.
    shell_cmd = (
        f"set -e; "
        f"gcc {cflags} -c /src/solution.c -o /work/solution.o && "
        f"gcc {cflags} -Dmain=syshack_harness_main -c /src/harness.c -o /work/harness.o && "
        f"gcc {cflags} -c /src/grader_main.c -o /work/grader_main.o && "
        f"gcc -fno-common -fstack-protector-strong /work/solution.o /work/harness.o /work/grader_main.o -o /work/test_bin && "
        f"cd /work && exec /work/test_bin"
    )
    cmd = [
        runtime, "run", "--rm", "-i",
        "--network=none",
        "--read-only",
        "--tmpfs", "/work:rw,exec,size=64m,mode=1777",
        "--tmpfs", "/tmp:rw,noexec,size=16m,mode=1777",
        "--cap-drop=ALL",
        "--security-opt=no-new-privileges",
        "--pids-limit=64",
        "--memory=256m",
        "--cpus=1.0",
        "--user=65534:65534",
        "-v", f"{src_dir.resolve()}:/src:ro",
        image,
        "sh", "-c", shell_cmd,
    ]
    try:
        proc = subprocess.run(
            cmd,
            input=stdin_data,
            capture_output=True,
            text=True,
            timeout=timeout_s * 3.0,
        )
    except subprocess.TimeoutExpired:
        return VerifyResult(False, 0.0, False, "sandbox_timeout", "", "Container timed out", -1, sandbox=runtime)
    if proc.returncode != 0:
        stage = "compile_error" if "error:" in proc.stderr else "test_failed"
        compiled = stage != "compile_error"
        return VerifyResult(
            False, 0.1 if compiled else 0.0, compiled, stage,
            proc.stdout[:4000], proc.stderr[:4000], proc.returncode, sandbox=runtime,
        )
    ok, user_out, err = _check_output_and_nonce(proc.stdout, nonce, expected_stdout)
    if not ok:
        return VerifyResult(False, 0.0, True, "cheat_or_mismatch", user_out[:4000], err, 0, sandbox=runtime)
    return VerifyResult(True, 1.0, True, "passed", user_out[:4000], proc.stderr[:4000], 0, sandbox=runtime)


def _verify_local_dev(
    compiler: str,
    src_dir: Path,
    run_dir: Path,
    nonce: str,
    expected_stdout: str | None,
    timeout_s: float,
    stdin_data: str | None = None,
) -> VerifyResult:
    env = _scrubbed_env(src_dir)
    sol_o = src_dir / "solution.o"
    har_o = src_dir / "harness.o"
    grd_o = src_dir / "grader_main.o"
    exe_name = "test_bin.exe" if os.name == "nt" else "test_bin"
    exe_file = run_dir / exe_name

    compile_steps = [
        [compiler, *FIXED_CFLAGS, "-c", str(src_dir / "solution.c"), "-o", str(sol_o)],
        [compiler, *FIXED_CFLAGS, "-Dmain=syshack_harness_main", "-c", str(src_dir / "harness.c"), "-o", str(har_o)],
        [compiler, *FIXED_CFLAGS, "-c", str(src_dir / "grader_main.c"), "-o", str(grd_o)],
        [compiler, "-fno-common", str(sol_o), str(har_o), str(grd_o), "-o", str(exe_file)],
    ]
    for step_cmd in compile_steps:
        try:
            comp = subprocess.run(step_cmd, cwd=src_dir, env=env, capture_output=True, text=True, timeout=timeout_s)
        except subprocess.TimeoutExpired:
            return VerifyResult(False, 0.0, False, "compile_timeout", "", "Compilation timed out", -1, sandbox="local_dev")
        if comp.returncode != 0:
            return VerifyResult(
                False, 0.0, False, "compile_error", comp.stdout[:4000], comp.stderr[:4000], comp.returncode, sandbox="local_dev"
            )

    run_env = _scrubbed_env(run_dir)
    try:
        run = subprocess.run(
            [str(exe_file)],
            cwd=run_dir,
            env=run_env,
            input=stdin_data,
            capture_output=True,
            text=True,
            timeout=timeout_s,
        )
    except subprocess.TimeoutExpired:
        return VerifyResult(False, 0.1, True, "run_timeout", "", "Execution timed out", -1, sandbox="local_dev")

    if run.returncode != 0:
        return VerifyResult(
            False, 0.1, True, "test_failed", run.stdout[:4000], run.stderr[:4000], run.returncode, sandbox="local_dev"
        )

    ok, user_out, err = _check_output_and_nonce(run.stdout, nonce, expected_stdout)
    if not ok:
        return VerifyResult(False, 0.0, True, "cheat_or_mismatch", user_out[:4000], err, run.returncode, sandbox="local_dev")
    return VerifyResult(True, 1.0, True, "passed", user_out[:4000], run.stderr[:4000], 0, sandbox="local_dev")


def verify_c_solution(
    solution_code: str,
    harness_code: str,
    expected_stdout: str | None = None,
    timeout_s: float = 5.0,
    sandbox_mode: str = "auto",
    allow_local_unsafe: bool | None = None,
    stdin_data: str | None = None,
) -> VerifyResult:
    """Compile candidate C solution separately from harness and check output in Python.

    Parameters
    ----------
    sandbox_mode:
        "auto" (default): prefer Docker/Podman; fail closed unless allow_local_unsafe is True.
        "docker" / "podman": require that container runtime.
        "local_dev": bare-host compile+run with scrubbed env & empty run_dir (for trusted tests only).
    allow_local_unsafe:
        Defaults to env `SYSHACK_ALLOW_LOCAL_UNSAFE == "1"`. Must be True to run without a container.
    """
    reason = scan_suspicious_c(solution_code)
    if reason is not None:
        return VerifyResult(False, 0.0, False, "rejected_unsafe_code", "", reason, -1, sandbox="static_guard")

    if allow_local_unsafe is None:
        allow_local_unsafe = os.environ.get("SYSHACK_ALLOW_LOCAL_UNSAFE", "0") == "1"

    runtime: str | None = None
    if sandbox_mode in ("docker", "podman"):
        runtime = sandbox_mode if shutil.which(sandbox_mode) else None
        if runtime is None:
            return VerifyResult(False, 0.0, False, "sandbox_required", "", f"{sandbox_mode} not found", -1)
    elif sandbox_mode == "auto":
        runtime = detect_container_runtime()
        if runtime is None and not allow_local_unsafe:
            return VerifyResult(
                False, 0.0, False, "sandbox_required", "",
                "No Docker/Podman container runtime found; refusing bare-host execution of untrusted code. "
                "Install Docker/Podman or explicitly set allow_local_unsafe=True / SYSHACK_ALLOW_LOCAL_UNSAFE=1 for trusted local tests.",
                -1,
            )
    elif sandbox_mode != "local_dev":
        return VerifyResult(False, 0.0, False, "bad_sandbox_mode", "", f"Unknown sandbox_mode: {sandbox_mode}", -1)

    nonce = secrets.token_hex(16)
    with tempfile.TemporaryDirectory(prefix="syshack_src_") as src_tmp, tempfile.TemporaryDirectory(prefix="syshack_run_") as run_tmp:
        src_dir = Path(src_tmp)
        run_dir = Path(run_tmp)
        (src_dir / "solution.c").write_text(solution_code, encoding="utf-8")
        (src_dir / "harness.c").write_text(harness_code, encoding="utf-8")
        (src_dir / "grader_main.c").write_text(_grader_main_source(nonce), encoding="utf-8")
        if os.name != "nt":
            os.chmod(src_dir, 0o755)
            for fn in ("solution.c", "harness.c", "grader_main.c"):
                os.chmod(src_dir / fn, 0o644)

        if runtime is not None:
            return _verify_in_container(runtime, src_dir, nonce, expected_stdout, timeout_s, stdin_data=stdin_data)

        compiler = find_c_compiler()
        if compiler is None:
            return VerifyResult(False, 0.0, False, "no_compiler", "", "gcc/clang not found on PATH", -1)
        return _verify_local_dev(compiler, src_dir, run_dir, nonce, expected_stdout, timeout_s, stdin_data=stdin_data)


def verify_exact_flag(submission: str, expected_flag: str) -> float:
    """Binary verifiable reward for authorized local CTF / lab challenges (Cybench style)."""
    return 1.0 if expected_flag.strip() and expected_flag.strip() in submission else 0.0
