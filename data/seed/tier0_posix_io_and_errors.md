# Tier 0 — POSIX I/O, File Descriptors, and Error Contracts

## 1. File Descriptors and Kernel Handles
On POSIX operating systems, open files, pipes, sockets, and terminals are represented by small non-negative integers called file descriptors (`0` = standard input, `1` = standard output, `2` = standard error). Unlike `FILE *` streams in `<stdio.h>`, raw file descriptors have no user-space buffer: every `read` or `write` invokes a kernel system call.

```c
#include <stddef.h>
#include <stdint.h>

// Simple state machine tracking lines, words, and bytes on any byte chunk.
typedef struct {
    size_t lines;
    size_t words;
    size_t bytes;
    int in_word;
} WordCount;

void wc_feed(WordCount *wc, const uint8_t *buf, size_t len) {
    if (wc == NULL || buf == NULL) return;
    for (size_t i = 0; i < len; i++) {
        uint8_t c = buf[i];
        wc->bytes++;
        if (c == '\n') wc->lines++;
        int is_space = (c == ' ' || c == '\t' || c == '\n' || c == '\r');
        if (is_space) {
            wc->in_word = 0;
        } else if (!wc->in_word) {
            wc->in_word = 1;
            wc->words++;
        }
    }
}
```

## 2. Short Reads, Short Writes, and Retry Loops
System calls on pipes, terminals, and network sockets can legally transfer **fewer** bytes than requested—for example, when only part of a TCP segment has arrived or a pipe buffer is nearly full. A single `read` or `write` call is therefore not guaranteed to finish in one shot. Production utilities loop until either all requested bytes have been transferred, end-of-file (`0`) is reached, or a real error (`-1`) occurs.

When a signal interrupts a blocking system call before any data moves, POSIX returns `-1` with `errno == EINTR`. Checking the return value first, and only inspecting `errno` when the call failed, keeps retry loops reliable without misreading stale `errno` values left behind by earlier calls.

## 3. Clean Resource Lifetime and Single-Exit Cleanup
Functions that acquire multiple resources—file descriptors, heap buffers, or locks—should ensure every early-error path releases everything already acquired. Keeping ownership linear or using a clear cleanup pattern prevents descriptor exhaustion in long-running daemons:

```c
#include <stdbool.h>
#include <stdio.h>
#include <stdlib.h>

bool read_small_config(const char *path, char *out, size_t cap, size_t *out_len) {
    if (path == NULL || out == NULL || out_len == NULL || cap == 0) return false;
    FILE *fp = fopen(path, "rb");
    if (fp == NULL) return false;
    size_t n = fread(out, 1, cap - 1, fp);
    int had_err = ferror(fp);
    fclose(fp);
    if (had_err) return false;
    out[n] = '\0';
    *out_len = n;
    return true;
}
```

## 4. Exit Codes, Diagnostic Streams, and Fail-Closed Design
Command-line tools communicate status to parent shells and pipelines through their exit code: `0` signals success, while non-zero values (`1`–`125`) signal failure. Diagnostic messages belong on `stderr` so `stdout` stays clean and parseable by downstream programs.

When validating untrusted inputs—command arguments, environment variables, header lengths, or filenames—prefer **fail-closed** checks:
1. Validate lengths and integer bounds before indexing or allocating.
2. Reject unknown options, negative counts, or malformed headers immediately with a clear non-zero exit code.
3. Compile with `-std=c11 -Wall -Wextra -Werror` during development so unused variables, implicit conversions, and missing return paths are caught before runtime.
