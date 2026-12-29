"""Locked-down, execution-based verifiable reward engine (RLVR).

Key guarantees:
1. NO secret nonce in candidate memory when using `test_cases`:
   - Candidate C code + a minimal stdin/stdout driver run in an isolated
     process/container with ZERO access to expected answers.
   - The separate Python verifier generates randomized inputs per run, pipes
     them over `stdin`, reads `stdout`, and computes pass/fail in Python.
   - Scanning `.rodata`/stack/`/proc/self/mem` cannot forge answers that do
     not exist in the child process.
2. Container isolation (`docker` / `podman`) with:
   - `--network=none`, `--read-only`, `--cap-drop=ALL`, `--security-opt=no-new-privileges`
   - `--pids-limit=64`, `--memory=256m`, `--cpus=1.0`, `--user=65534:65534`
   - Enforced container-side timeout (`timeout -s KILL <sec>s`) PLUS
     `docker rm -f <name>` on host timeout so infinite loops cannot linger.
3. Fail-closed default: without Docker/Podman, refuses bare-host execution
   unless `allow_local_unsafe=True` (or `SYSHACK_ALLOW_LOCAL_UNSAFE=1`).
4. Fixed immutable compiler flags (`FIXED_CFLAGS`) and separate `.o` compilation.
"""

from __future__ import annotations

import base64
import math
import os
import re
import secrets
import shutil
import subprocess
import tempfile
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

FIXED_CFLAGS: tuple[str, ...] = (
    "-std=c11",
    "-O2",
    "-Wall",
    "-Wextra",
    "-Werror",
    "-fno-common",
    "-fstack-protector-strong",
)

SAN_FLAGS: tuple[str, ...] = (
    "-fsanitize=address,undefined",
    "-fno-sanitize-recover=all",
)

_SAN_SUPPORT_CACHE: dict[str, tuple[str, ...]] = {}

DEFAULT_CONTAINER_IMAGE = os.environ.get("SYSHACK_SANDBOX_IMAGE", "gcc:14-bookworm")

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


def _host_san_flags(compiler: str) -> tuple[str, ...]:
    """Return SAN_FLAGS if the host compiler can link ASan+UBSan, else ()."""
    if compiler in _SAN_SUPPORT_CACHE:
        return _SAN_SUPPORT_CACHE[compiler]
    with tempfile.TemporaryDirectory(prefix="syshack_san_") as tmp:
        cfile = Path(tmp) / "probe.c"
        exe = Path(tmp) / ("probe.exe" if os.name == "nt" else "probe")
        cfile.write_text("int main(void){return 0;}\n", encoding="utf-8")
        try:
            res = subprocess.run(
                [compiler, *FIXED_CFLAGS, *SAN_FLAGS, str(cfile), "-o", str(exe)],
                capture_output=True, text=True, timeout=5.0,
            )
            flags = SAN_FLAGS if res.returncode == 0 else ()
        except Exception:
            flags = ()
    _SAN_SUPPORT_CACHE[compiler] = flags
    return flags


def add_u64_cases(n: int = 10) -> list[tuple[str, str]]:
    """Generate un-guessable randomized uint64_t addition (a, b) -> (ok, sum) cases."""
    rng = secrets.SystemRandom()
    top = (1 << 64) - 1
    cases: list[tuple[str, str]] = []
    for _ in range(n):
        a = rng.choice([0, 1, top, rng.getrandbits(64)])
        b = rng.choice([0, 1, top, rng.getrandbits(64)])
        expected = f"1 {a + b}" if a + b <= top else "0 0"
        cases.append((f"{a} {b}\n", expected))
    return cases


def sat_add_clamp_cases(n: int = 10) -> list[tuple[str, str]]:
    """Generate un-guessable randomized int32_t saturating-clamp cases."""
    rng = secrets.SystemRandom()
    i32_min, i32_max = -(1 << 31), (1 << 31) - 1
    cases: list[tuple[str, str]] = []
    for _ in range(n):
        a = rng.choice([i32_min, i32_max, 0, rng.randint(i32_min, i32_max)])
        b = rng.choice([i32_min, i32_max, 0, rng.randint(i32_min, i32_max)])
        lo = rng.randint(-1000, 0)
        hi = rng.randint(0, 1000)
        s = a + b
        clamped = lo if s < lo else (hi if s > hi else s)
        cases.append((f"{a} {b} {lo} {hi}\n", str(clamped)))
    return cases


def generate_random_cases(name: str, n: int = 8) -> list[tuple[str, str]]:
    if name == "add_u64":
        return add_u64_cases(n)
    if name == "sat_add_clamp":
        return sat_add_clamp_cases(n)
    raise ValueError(f"Unknown case generator: {name}")


def _strip_comments_and_strings(code: str) -> str:
    pattern = re.compile(
        r'//[^\n]*|/\*[\s\S]*?\*/|"(?:\\.|[^"\\])*"|\'(?:\\.|[^\'\\])*\'',
        re.MULTILINE,
    )
    return pattern.sub(" ", code)


def scan_suspicious_c(solution_code: str) -> str | None:
    """Defense-in-depth static screen (never relied on alone)."""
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


def detect_container_runtime() -> str | None:
    for rt in ("docker", "podman", r"E:\Docker\resources\bin\docker.exe"):
        found = shutil.which(rt)
        if found:
            return found
        if os.path.isfile(rt):
            return rt
    return None


def _scrubbed_env(tmp_dir: Path) -> dict[str, str]:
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
    marker = f"__SYSHACK_NONCE__:{nonce}"
    lines = raw_stdout.splitlines()
    if not lines or lines[-1].strip() != marker:
        return False, raw_stdout, "Missing grader nonce (possible early exit, crash, or stdout hijack)"
    if sum(1 for ln in lines if marker in ln) != 1:
        return False, raw_stdout, "Duplicate grader nonce detected"
    user_stdout = "\n".join(lines[:-1]).strip()
    if expected_stdout is not None and user_stdout != expected_stdout.strip():
        return False, user_stdout, f"Expected: {expected_stdout.strip()!r}, Got: {user_stdout!r}"
    return True, user_stdout, ""


def _run_container_cmd(
    runtime: str,
    src_dir: Path,
    shell_cmd: str,
    timeout_s: float,
    stdin_data: str | None = None,
) -> subprocess.CompletedProcess[str]:
    cname = f"syshack_{uuid.uuid4().hex[:12]}"
    # Stage source files as base64 env vars when small (avoids Windows /host_mnt/e stale file handle on external drives!).
    env_flags: list[str] = []
    decode_parts: list[str] = ["cd /work"]
    use_env_stage = True
    total_b64 = 0
    for fn, var in (("solution.c", "SYSHACK_SOL_B64"), ("harness.c", "SYSHACK_HAR_B64"), ("grader_main.c", "SYSHACK_GRD_B64")):
        fp = src_dir / fn
        if fp.is_file():
            b64 = base64.b64encode(fp.read_bytes()).decode("ascii")
            total_b64 += len(b64)
            if total_b64 > 24000:
                use_env_stage = False
                break
            env_flags.extend(["-e", f"{var}={b64}"])
            decode_parts.append(f'printf %s "${var}" | base64 -d > /work/{fn}')

    mount_flags = [] if use_env_stage else ["-v", f"{src_dir.resolve()}:/work_src:ro"]
    if not use_env_stage:
        decode_parts = ["cd /work", "cp /work_src/*.c /work/"]

    full_cmd = " && ".join(decode_parts) + " && " + shell_cmd
    cmd = [
        runtime, "run", "--rm", "-i",
        "--name", cname,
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
        *env_flags,
        *mount_flags,
        DEFAULT_CONTAINER_IMAGE,
        "sh", "-c", full_cmd,
    ]
    try:
        return subprocess.run(cmd, input=stdin_data, capture_output=True, text=True, timeout=timeout_s)
    except subprocess.TimeoutExpired:
        # Force-kill and remove the container in the daemon so infinite loops never linger!
        try:
            subprocess.run([runtime, "rm", "-f", cname], capture_output=True, text=True, timeout=5.0)
        except Exception:
            pass
        raise


def _verify_in_container(
    runtime: str,
    src_dir: Path,
    nonce: str | None,
    expected_stdout: str | None,
    timeout_s: float,
    stdin_data: str | None = None,
    test_cases: Sequence[tuple[str, str]] | None = None,
) -> VerifyResult:
    cflags = " ".join((*FIXED_CFLAGS, *SAN_FLAGS))
    san_link = " ".join(SAN_FLAGS)
    sec_limit = max(1, int(math.ceil(timeout_s)))

    if test_cases is not None:
        # Separate-process verification with NO nonce in C memory!
        for idx, (case_in, case_expected) in enumerate(test_cases):
            shell_cmd = (
                f"export ASAN_OPTIONS=detect_leaks=0; "
                f"gcc {cflags} -c /work/solution.c -o /work/solution.o && "
                f"gcc {cflags} -c /work/harness.c -o /work/harness.o && "
                f"gcc -fno-common -fstack-protector-strong {san_link} /work/solution.o /work/harness.o -o /work/test_bin && "
                f"echo __SYSHACK_COMPILED__ && "
                f"exec timeout -s KILL {sec_limit}s /work/test_bin"
            )
            try:
                proc = _run_container_cmd(runtime, src_dir, shell_cmd, timeout_s=max(10.0, timeout_s * 3.0), stdin_data=case_in)
            except subprocess.TimeoutExpired:
                return VerifyResult(False, 0.1, True, "run_timeout", "", f"Container timed out on case {idx}", -1, sandbox=runtime)
            compiled = "__SYSHACK_COMPILED__" in proc.stdout
            clean_out = proc.stdout.replace("__SYSHACK_COMPILED__\n", "").replace("__SYSHACK_COMPILED__", "")
            if proc.returncode == 137 or proc.returncode == 124:
                return VerifyResult(False, 0.1, True, "run_timeout", clean_out[:2000], "Container killed on timeout", proc.returncode, sandbox=runtime)
            if proc.returncode != 0:
                stage = "test_failed" if compiled else "compile_error"
                return VerifyResult(
                    False, 0.1 if compiled else 0.0, compiled, stage,
                    clean_out[:4000], proc.stderr[:4000], proc.returncode, sandbox=runtime,
                )
            if clean_out.strip() != case_expected.strip():
                return VerifyResult(
                    False, 0.1, True, "output_mismatch",
                    clean_out[:4000], f"Case {idx}: Expected {case_expected.strip()!r}, Got {clean_out.strip()!r}",
                    0, sandbox=runtime,
                )
        return VerifyResult(True, 1.0, True, "passed", "", "", 0, sandbox=runtime)

    assert nonce is not None
    shell_cmd = (
        f"export ASAN_OPTIONS=detect_leaks=0; "
        f"gcc {cflags} -c /work/solution.c -o /work/solution.o && "
        f"gcc {cflags} -Dmain=syshack_harness_main -c /work/harness.c -o /work/harness.o && "
        f"gcc {cflags} -c /work/grader_main.c -o /work/grader_main.o && "
        f"gcc -fno-common -fstack-protector-strong {san_link} /work/solution.o /work/harness.o /work/grader_main.o -o /work/test_bin && "
        f"echo __SYSHACK_COMPILED__ && "
        f"exec timeout -s KILL {sec_limit}s /work/test_bin"
    )
    try:
        proc = _run_container_cmd(runtime, src_dir, shell_cmd, timeout_s=max(10.0, timeout_s * 3.0), stdin_data=stdin_data)
    except subprocess.TimeoutExpired:
        return VerifyResult(False, 0.0, False, "run_timeout", "", "Container timed out", -1, sandbox=runtime)
    compiled = "__SYSHACK_COMPILED__" in proc.stdout
    clean_out = proc.stdout.replace("__SYSHACK_COMPILED__\n", "").replace("__SYSHACK_COMPILED__", "")
    if proc.returncode == 137 or proc.returncode == 124:
        return VerifyResult(False, 0.1, True, "run_timeout", clean_out[:2000], "Container killed on timeout", proc.returncode, sandbox=runtime)
    if proc.returncode != 0:
        stage = "test_failed" if compiled else "compile_error"
        return VerifyResult(
            False, 0.1 if compiled else 0.0, compiled, stage,
            clean_out[:4000], proc.stderr[:4000], proc.returncode, sandbox=runtime,
        )
    ok, user_out, err = _check_output_and_nonce(clean_out, nonce, expected_stdout)
    if not ok:
        return VerifyResult(False, 0.0, True, "cheat_or_mismatch", user_out[:4000], err, 0, sandbox=runtime)
    return VerifyResult(True, 1.0, True, "passed", user_out[:4000], proc.stderr[:4000], 0, sandbox=runtime)


def _verify_local_dev(
    compiler: str,
    src_dir: Path,
    run_dir: Path,
    nonce: str | None,
    expected_stdout: str | None,
    timeout_s: float,
    stdin_data: str | None = None,
    test_cases: Sequence[tuple[str, str]] | None = None,
    require_sanitizers: bool = True,
) -> VerifyResult:
    env = _scrubbed_env(src_dir)
    san_flags = _host_san_flags(compiler)
    if require_sanitizers and not san_flags:
        return VerifyResult(
            False, 0.0, False, "sanitizers_required", "",
            "Host compiler lacks ASan/UBSan (-fsanitize=address,undefined). Use Docker/WSL2 or pass require_sanitizers=False explicitly.",
            -1, sandbox="local_dev",
        )
    cflags = (*FIXED_CFLAGS, *san_flags)
    sol_o = src_dir / "solution.o"
    har_o = src_dir / "harness.o"
    exe_name = "test_bin.exe" if os.name == "nt" else "test_bin"
    exe_file = run_dir / exe_name

    if test_cases is not None:
        compile_steps = [
            [compiler, *cflags, "-c", str(src_dir / "solution.c"), "-o", str(sol_o)],
            [compiler, *cflags, "-c", str(src_dir / "harness.c"), "-o", str(har_o)],
            [compiler, "-fno-common", *san_flags, str(sol_o), str(har_o), "-o", str(exe_file)],
        ]
    else:
        grd_o = src_dir / "grader_main.o"
        compile_steps = [
            [compiler, *cflags, "-c", str(src_dir / "solution.c"), "-o", str(sol_o)],
            [compiler, *cflags, "-Dmain=syshack_harness_main", "-c", str(src_dir / "harness.c"), "-o", str(har_o)],
            [compiler, *cflags, "-c", str(src_dir / "grader_main.c"), "-o", str(grd_o)],
            [compiler, "-fno-common", *san_flags, str(sol_o), str(har_o), str(grd_o), "-o", str(exe_file)],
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
    if test_cases is not None:
        for idx, (case_in, case_expected) in enumerate(test_cases):
            try:
                run = subprocess.run(
                    [str(exe_file)], cwd=run_dir, env=run_env, input=case_in,
                    capture_output=True, text=True, timeout=timeout_s,
                )
            except subprocess.TimeoutExpired:
                return VerifyResult(False, 0.1, True, "run_timeout", "", f"Execution timed out on case {idx}", -1, sandbox="local_dev")
            if run.returncode != 0:
                return VerifyResult(False, 0.1, True, "test_failed", run.stdout[:4000], run.stderr[:4000], run.returncode, sandbox="local_dev")
            if run.stdout.strip() != case_expected.strip():
                return VerifyResult(
                    False, 0.1, True, "output_mismatch",
                    run.stdout[:4000], f"Case {idx}: Expected {case_expected.strip()!r}, Got {run.stdout.strip()!r}",
                    0, sandbox="local_dev",
                )
        return VerifyResult(True, 1.0, True, "passed", "", "", 0, sandbox="local_dev")

    assert nonce is not None
    try:
        run = subprocess.run(
            [str(exe_file)], cwd=run_dir, env=run_env, input=stdin_data,
            capture_output=True, text=True, timeout=timeout_s,
        )
    except subprocess.TimeoutExpired:
        return VerifyResult(False, 0.1, True, "run_timeout", "", "Execution timed out", -1, sandbox="local_dev")
    if run.returncode != 0:
        return VerifyResult(False, 0.1, True, "test_failed", run.stdout[:4000], run.stderr[:4000], run.returncode, sandbox="local_dev")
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
    test_cases: Sequence[tuple[str, str]] | None = None,
    skip_static_scan: bool = False,
    forbidden_calls: Sequence[str] = (),
    require_sanitizers: bool = True,
) -> VerifyResult:
    """Compile candidate C solution separately and grade it from Python.

    When `test_cases` is provided, NO secret nonce exists inside the C binary:
    Python pipes each `(stdin_input, expected_stdout)` into the isolated child
    process and checks every returned output in Python.
    """
    if not skip_static_scan:
        reason = scan_suspicious_c(solution_code)
        if reason is not None:
            return VerifyResult(False, 0.0, False, "rejected_unsafe_code", "", reason, -1, sandbox="static_guard")

    if forbidden_calls:
        cleaned = _strip_comments_and_strings(solution_code)
        for name in forbidden_calls:
            if re.search(rf"\b{re.escape(name)}\s*\(", cleaned):
                return VerifyResult(
                    False, 0.0, False, "forbidden_call", "",
                    f"{name} is not allowed for this task", -1, sandbox="static_guard",
                )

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
                "No Docker/Podman container runtime found; refusing bare-host execution.",
                -1,
            )
    elif sandbox_mode != "local_dev":
        return VerifyResult(False, 0.0, False, "bad_sandbox_mode", "", f"Unknown sandbox_mode: {sandbox_mode}", -1)

    nonce = None if test_cases is not None else secrets.token_hex(16)
    with tempfile.TemporaryDirectory(prefix="syshack_src_") as src_tmp, tempfile.TemporaryDirectory(prefix="syshack_run_") as run_tmp:
        src_dir = Path(src_tmp)
        run_dir = Path(run_tmp)
        (src_dir / "solution.c").write_text(solution_code, encoding="utf-8")
        (src_dir / "harness.c").write_text(harness_code, encoding="utf-8")
        files_to_chmod = ["solution.c", "harness.c"]
        if nonce is not None:
            (src_dir / "grader_main.c").write_text(_grader_main_source(nonce), encoding="utf-8")
            files_to_chmod.append("grader_main.c")
        if os.name != "nt":
            os.chmod(src_dir, 0o755)
            for fn in files_to_chmod:
                os.chmod(src_dir / fn, 0o644)

        if runtime is not None:
            return _verify_in_container(
                runtime, src_dir, nonce, expected_stdout, timeout_s,
                stdin_data=stdin_data, test_cases=test_cases,
            )

        compiler = find_c_compiler()
        if compiler is None:
            return VerifyResult(False, 0.0, False, "no_compiler", "", "gcc/clang not found on PATH", -1)
        return _verify_local_dev(
            compiler, src_dir, run_dir, nonce, expected_stdout, timeout_s,
            stdin_data=stdin_data, test_cases=test_cases, require_sanitizers=require_sanitizers,
        )


def verify_exact_flag(submission: str, expected_flag: str) -> float:
    return 1.0 if expected_flag.strip() and expected_flag.strip() in submission else 0.0
