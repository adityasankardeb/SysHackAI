# Tier 0 — Pointers, Arrays, Structs, and Safe String Handling

## 1. Arrays vs. Pointers and Ownership Contracts
An array `uint8_t buf[64]` reserves 64 contiguous bytes of storage, whereas a pointer `uint8_t *p` stores an address. When passed to a function, arrays decay to a pointer to their first element, losing their byte length. Every C function accepting a buffer should therefore accept an explicit `(ptr, capacity)` pair and check for `NULL` before dereferencing.

```c
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

// Compute a checksum over a bounded slice without assuming NUL termination.
uint32_t xor_fold32(const uint8_t *buf, size_t len) {
    if (buf == NULL || len == 0) return 0;
    uint32_t acc = 0;
    for (size_t i = 0; i < len; i++) {
        acc = (acc << 5) ^ (acc >> 27) ^ (uint32_t)buf[i];
    }
    return acc;
}
```

## 2. Const-Correctness and Pointer Arithmetic
Using `const` on read-only input pointers documents intent and lets the compiler catch accidental writes at compile time. Pointer arithmetic is only valid within the same allocated array (or one element past the end, without dereferencing one-past-the-end). Comparing pointers from two unrelated allocations is unspecified.

```c
#include <stddef.h>

const char *find_char(const char *s, size_t len, char target) {
    if (s == NULL) return NULL;
    for (size_t i = 0; i < len; i++) {
        if (s[i] == target) return s + i;
    }
    return NULL;
}
```

## 3. Bounded String Formatting and Copying
Unbounded string functions (`gets`, `strcpy`, `sprintf`, `strcat`) do not know how large the destination buffer is. Always prefer length-bounded routines and check their return value to detect truncation:

```c
#include <stdio.h>
#include <stddef.h>
#include <stdbool.h>

bool format_label(char *dst, size_t cap, const char *tag, unsigned id) {
    if (dst == NULL || tag == NULL || cap == 0) return false;
    int written = snprintf(dst, cap, "%s-%04u", tag, id);
    if (written < 0 || (size_t)written >= cap) {
        dst[0] = '\0';
        return false;
    }
    return true;
}
```

When `snprintf` returns a value greater than or equal to `cap`, the formatted string did not fit completely. Resetting or returning `false` prevents downstream code from processing a silently chopped identifier or path.

## 4. Copying Non-Overlapping vs. Overlapping Buffers
`memcpy(dst, src, n)` assumes `dst` and `src` do not overlap; if they share bytes, the behavior is undefined. Whenever source and destination may point inside the same array (such as shifting ring-buffer contents or deleting a prefix), use `memmove(dst, src, n)`:

```c
#include <stddef.h>
#include <string.h>

// Shift bytes left by `drop` positions safely inside the same buffer.
size_t pop_prefix(char *buf, size_t len, size_t drop) {
    if (buf == NULL || drop == 0) return len;
    if (drop >= len) return 0;
    memmove(buf, buf + drop, len - drop);
    return len - drop;
}
```

## 5. Heap Allocation Hygiene and Dynamic Resizing
Every `malloc` or `calloc` call can return `NULL` when memory is exhausted. When resizing an existing array with `realloc`, never overwrite the sole pointer directly before checking the return value; if `realloc` returns `NULL`, the original block remains allocated and would be leaked:

```c
#include <stdlib.h>
#include <stddef.h>
#include <stdint.h>

typedef struct {
    int32_t *items;
    size_t len;
    size_t cap;
} IntVec;

bool intvec_push(IntVec *v, int32_t value) {
    if (v == NULL) return false;
    if (v->len == v->cap) {
        size_t next_cap = v->cap == 0 ? 8 : v->cap * 2;
        if (next_cap < v->cap || next_cap > SIZE_MAX / sizeof(int32_t)) {
            return false;
        }
        int32_t *next = realloc(v->items, next_cap * sizeof(int32_t));
        if (next == NULL) return false;
        v->items = next;
        v->cap = next_cap;
    }
    v->items[v->len++] = value;
    return true;
}
```

After freeing a buffer with `free(ptr)`, setting `ptr = NULL` and resetting length/capacity fields to zero eliminates accidental dangling-pointer reuse.
