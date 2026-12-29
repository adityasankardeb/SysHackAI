"""Deterministic, execution-based verifiable reward engine (RLVR).

Compiles candidate C code with strict warnings (-Wall -Wextra -Werror) inside an
isolated temporary directory and runs deterministic test harnesses with timeouts.
"""

from __future__ import annotations

import os
import shutil
import subprocess
import tempfile
from dataclasses import dataclass
from pathlib import Path


@dataclass
class VerifyResult:
    passed: bool
    reward: float
    compiled: bool
    stage: str
    stdout: str
    stderr: str
    exit_code: int


def find_c_compiler() -> str | None:
    for candidate in ("gcc", "clang", r"D:\mingw\ucrt64\bin\gcc.exe"):
        found = shutil.which(candidate)
        if found:
            return found
        if os.path.isfile(candidate):
            return candidate
    return None


def verify_c_solution(
    solution_code: str,
    harness_code: str,
    expected_stdout: str | None = None,
    extra_cflags: tuple[str, ...] = ("-std=c11", "-O2", "-Wall", "-Wextra", "-Werror"),
    timeout_s: float = 5.0,
) -> VerifyResult:
    """Compile candidate C solution against a test harness and compute verifiable reward.

    Reward shaping (sparse-dominant to prevent reward hacking):
      - Compile failure:       0.00
      - Compiles, test fails:  0.10
      - Compiles & passes all: 1.00
    """
    compiler = find_c_compiler()
    if compiler is None:
        return VerifyResult(False, 0.0, False, "no_compiler", "", "gcc/clang not found on PATH", -1)

    with tempfile.TemporaryDirectory(prefix="syshack_verify_") as tmp:
        tmp_path = Path(tmp)
        sol_file = tmp_path / "solution.c"
        harness_file = tmp_path / "harness.c"
        exe_name = "test_bin.exe" if os.name == "nt" else "test_bin"
        exe_file = tmp_path / exe_name

        sol_file.write_text(solution_code, encoding="utf-8")
        harness_file.write_text(harness_code, encoding="utf-8")

        compile_cmd = [compiler, *extra_cflags, str(sol_file), str(harness_file), "-o", str(exe_file)]
        try:
            comp = subprocess.run(
                compile_cmd,
                cwd=tmp_path,
                capture_output=True,
                text=True,
                timeout=timeout_s,
            )
        except subprocess.TimeoutExpired:
            return VerifyResult(False, 0.0, False, "compile_timeout", "", "Compilation timed out", -1)

        if comp.returncode != 0:
            return VerifyResult(
                False, 0.0, False, "compile_error", comp.stdout[:4000], comp.stderr[:4000], comp.returncode
            )

        try:
            run = subprocess.run(
                [str(exe_file)],
                cwd=tmp_path,
                capture_output=True,
                text=True,
                timeout=timeout_s,
            )
        except subprocess.TimeoutExpired:
            return VerifyResult(False, 0.1, True, "run_timeout", "", "Execution timed out", -1)

        if run.returncode != 0:
            return VerifyResult(
                False, 0.1, True, "test_failed", run.stdout[:4000], run.stderr[:4000], run.returncode
            )

        if expected_stdout is not None and run.stdout.strip() != expected_stdout.strip():
            return VerifyResult(
                False,
                0.1,
                True,
                "output_mismatch",
                run.stdout[:4000],
                f"Expected: {expected_stdout.strip()!r}, Got: {run.stdout.strip()!r}",
                run.returncode,
            )

        return VerifyResult(True, 1.0, True, "passed", run.stdout[:4000], run.stderr[:4000], 0)


def verify_exact_flag(submission: str, expected_flag: str) -> float:
    """Binary verifiable reward for authorized local CTF / lab challenges (Cybench style)."""
    return 1.0 if expected_flag.strip() and expected_flag.strip() in submission else 0.0
