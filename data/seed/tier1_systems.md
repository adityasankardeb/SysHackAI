# Tier 1: Systems Programming — Allocators, Concurrency & Protocols

## Arena (Bump) Allocator with Power-of-Two Alignment
General-purpose `malloc` handles arbitrary lifetimes at the cost of metadata and fragmentation. An arena allocator serves temporary phase-scoped allocations in O(1) pointer bumps and frees everything at once.

Alignment rounding for a power-of-two `align`:
`aligned = (offset + (align - 1)) & ~(align - 1);`

Always check for overflow *both* during alignment rounding and when advancing `offset + size <= capacity`:

```c
#include <stddef.h>
#include <stdint.h>

typedef struct {
    uint8_t *base;
    size_t capacity;
    size_t offset;
} Arena;

void *arena_alloc(Arena *a, size_t size, size_t align) {
    if (align == 0 || (align & (align - 1)) != 0) return NULL;
    size_t mask = align - 1;
    if (a->offset > SIZE_MAX - mask) return NULL;
    size_t aligned = (a->offset + mask) & ~mask;
    if (aligned > a->capacity || size > a->capacity - aligned) return NULL;
    void *ptr = a->base + aligned;
    a->offset = aligned + size;
    return ptr;
}
```

## Ring Buffers (Circular Queues)
A fixed-capacity ring buffer avoids dynamic allocation in streaming I/O, audio pipelines, and kernel-to-user queues (e.g., `io_uring`). With power-of-two capacity `cap`, wrapping uses `idx & (cap - 1)` instead of expensive modulo division. Keeping a monotonic `head` and `tail` counter lets you distinguish full (`head - tail == cap`) from empty (`head == tail`) without wasting a slot.

## Strict Protocol Parsing (HTTP/1.1 Request Line)
Never trust input lengths or line endings. Reject missing CRLF, reject embedded NUL bytes, enforce maximum lengths for method, target, and version, and never let pointers step past `buf + len`.
