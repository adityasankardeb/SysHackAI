# Tier 0: C Foundations, Integer Semantics & Safe I/O

## Exact-Width Integers and Undefined Behavior
In systems programming, assuming `int` is 32 bits or `long` is 64 bits causes portability bugs and security flaws. Always prefer `<stdint.h>` (`uint8_t`, `uint32_t`, `uint64_t`, `int64_t`) and `size_t` for object sizes and array indices.

Signed integer overflow is **undefined behavior (UB)** in C: the compiler may optimize away overflow checks like `if (x + 1 < x)`. Unsigned integer arithmetic is defined modulo $2^N$, so overflow checks should test *before* the operation:

```c
#include <stddef.h>
#include <stdint.h>
#include <stdbool.h>

bool checked_mul_bytes(size_t count, size_t elem_size, size_t *out) {
    if (out == NULL) return false;
    if (elem_size != 0 && count > SIZE_MAX / elem_size) {
        return false; // would overflow
    }
    *out = count * elem_size;
    return true;
}
```

## Endianness and Wire Format Decoding
Network protocols use big-endian (network byte order), while x86-64 and ARM64 (default) use little-endian. Never cast a raw byte buffer directly to a multi-byte integer pointer — that risks unaligned access and strict-aliasing UB. Decode explicitly byte-by-byte:

```c
uint32_t read_be32(const uint8_t *buf) {
    return ((uint32_t)buf[0] << 24) |
           ((uint32_t)buf[1] << 16) |
           ((uint32_t)buf[2] << 8)  |
           ((uint32_t)buf[3]);
}
```

## Bounded String Copy (Avoiding `strcpy`/`sprintf`)
Always take the destination capacity explicitly, guarantee NUL termination, and report truncation cleanly so callers can fail closed rather than silently corrupting state.
