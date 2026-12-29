# Tier 0 — Shell Pipelines, Build Automation, and Compiler Diagnostics

## 1. Composing Small Unix Tools with Standard Streams
Unix-style engineering favors focused command-line programs that read from standard input (`fd 0`), write structured results to standard output (`fd 1`), and emit human-readable errors to standard error (`fd 2`). Because streams are plain byte sequences, tools compose cleanly using pipes (`|`) without writing temporary files.

- Redirect `stdout` with `>` (overwrite) or `>>` (append), and `stderr` with `2>`.
- Use `grep -n` or `rg -n` to locate symbols with exact line numbers before editing.
- Inspect binary headers, ELF sections, and symbol tables with `nm`, `objdump`, or `readelf` when diagnosing linking errors.
- Always quote shell variables (`"$path"`) in POSIX scripts so filenames containing spaces or glob characters do not split into unintended arguments.

## 2. Reproducible C11 Builds with Make and Compiler Flags
Relying on ad-hoc manual compiler invocations invites stale object files and inconsistent flags across developer machines. A minimal `Makefile` tracks header dependencies and applies strict diagnostics uniformly:

```makefile
CC := gcc
CFLAGS := -std=c11 -O2 -Wall -Wextra -Werror -pedantic -fno-common -fstack-protector-strong

all: app

app: main.o parser.o
	$(CC) $(CFLAGS) $^ -o $@

%.o: %.c
	$(CC) $(CFLAGS) -c $< -o $@

clean:
	rm -f *.o app
```

Enabling `-Wall -Wextra -Werror` turns common pitfalls—uninitialized variables, signed/unsigned comparison mismatches, missing return statements, and implicit pointer conversions—into immediate build failures rather than silent runtime bugs. Adding `-fno-common` prevents accidental merging of tentative global definitions across separate `.c` translation units.

## 3. Dynamic Sanitizers During Local Verification
Static compiler warnings catch syntax and type mismatches, while dynamic sanitizers instrument generated machine code to trap subtle runtime bugs during unit testing:

```sh
gcc -std=c11 -O1 -g -fsanitize=address,undefined -fno-omit-frame-pointer tests.c -o tests_san
./tests_san
```

- **AddressSanitizer (`address`)** detects heap/stack buffer out-of-bounds reads and writes, use-after-free, double-free, and memory leaks.
- **UndefinedBehaviorSanitizer (`undefined`)** catches signed integer overflow, null pointer dereferences, misaligned loads, and invalid bit shifts at the exact source line where they trigger.

Keep sanitizer builds fast and deterministic so every bug fix is accompanied by a minimal regression test that fails before the patch and passes afterward.

## 4. Minimal Git Hygiene for Systems Projects
Version control protects experiments by keeping every change small, reviewable, and reversible:
1. Exclude build artifacts (`*.o`, `*.exe`), virtual environments (`.venv/`), and large transient caches (`.cache/`) via `.gitignore`.
2. Inspect `git status` and `git diff` before staging so temporary debug prints or credentials never enter history.
3. Write concise commit messages explaining **why** a constraint or invariant changed, not merely which lines moved.
