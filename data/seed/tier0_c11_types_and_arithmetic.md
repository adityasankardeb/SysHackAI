# Tier 0 — C11 Types, Bitwise Operations, and Arithmetic Discipline

## 1. Fixed-Width Integers and Representation
Modern systems code avoids guessing the width of `int` or `long` across platforms. Instead, `<stdint.h>` provides exact-width types such as `uint8_t`, `uint16_t`, `uint32_t`, `uint64_t`, `int32_t`, and `int64_t`, while `<stddef.h>` provides `size_t` for object sizes and array indices.

```c
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

// Extract a specific bit range [lo, lo + width) cleanly using unsigned shifts.
uint32_t extract_bits(uint32_t word, unsigned lo, unsigned width) {
    if (width == 0 || width >= 32 || lo >= 32) {
        return 0;
    }
    uint32_t mask = (1u << width) - 1u;
    return (word >> lo) & mask;
}
```

Always perform bit shifts, masks, and rotations on **unsigned** types. Shifting a 1 into the sign bit of a signed integer or shifting by a negative or over-wide count invokes undefined behavior in C11.

## 2. Two's Complement vs. Unsigned Wraparound
Unsigned arithmetic in C11 is defined modulo $2^W$, where $W$ is the width in bits. When an unsigned counter exceeds its maximum, it wraps cleanly to zero. By contrast, signed integer overflow has **no defined wraparound** in C11: compilers assume signed overflow never happens and may simplify algebraic comparisons away.

```c
#include <limits.h>
#include <stdbool.h>
#include <stdint.h>

// Safe unsigned addition guard before computing a + b.
bool checked_add_u32(uint32_t a, uint32_t b, uint32_t *out) {
    if (out == NULL) return false;
    if (a > UINT32_MAX - b) return false;
    *out = a + b;
    return true;
}

// Safe unsigned subtraction guard before computing a - b.
bool checked_sub_size(size_t a, size_t b, size_t *out) {
    if (out == NULL) return false;
    if (a < b) return false;
    *out = a - b;
    return true;
}
```

Notice the pattern: every precondition is tested **before** the arithmetic runs, using only subtraction or division that cannot overflow.

## 3. Alignment, Padding, and Network Byte Order
CPUs load multi-byte integers fastest when their address is a multiple of their size. Because structs may contain padding bytes between members, serializing a raw C struct directly onto a wire or disk file is non-portable. Instead, encode and decode wire formats byte by byte using explicit shifts:

```c
#include <stdint.h>

uint16_t decode_le16(const uint8_t *p) {
    return (uint16_t)((uint16_t)p[0] | ((uint16_t)p[1] << 8));
}

void encode_le16(uint8_t *p, uint16_t val) {
    p[0] = (uint8_t)(val & 0xFFu);
    p[1] = (uint8_t)((val >> 8) & 0xFFu);
}

uint64_t decode_be64(const uint8_t *p) {
    uint64_t acc = 0;
    for (int i = 0; i < 8; i++) {
        acc = (acc << 8) | (uint64_t)p[i];
    }
    return acc;
}
```

Byte-by-byte decoding avoids unaligned memory traps on strict architectures and respects C11 strict-aliasing rules because `uint8_t` is a character type allowed to inspect any object representation.

## 4. Bitmasks, Flags, and Power-of-Two Properties
Powers of two satisfy `(n != 0) && ((n & (n - 1)) == 0)`. Subtracting 1 clears the lowest set bit and sets all lower bits to 1, which also gives the classic Brian Kernighan popcount loop:

```c
unsigned popcount_u32(uint32_t x) {
    unsigned count = 0;
    while (x != 0u) {
        x &= (x - 1u);
        count++;
    }
    return count;
}
```

Because `x & (x - 1)` clears exactly one set bit per iteration, the loop runs in $O(k)$ steps where $k$ is the number of 1 bits rather than always scanning all 32 bits.

## 5. Saturating Clamps and Safe Conversions
When converting between widths—such as storing a `size_t` packet length into a 16-bit header field—verify the value fits in the target range before narrowing:

```c
#include <stdint.h>
#include <stddef.h>

bool narrow_size_to_u16(size_t val, uint16_t *out) {
    if (out == NULL || val > UINT16_MAX) return false;
    *out = (uint16_t)val;
    return true;
}

int32_t clamp_i32(int32_t val, int32_t lo, int32_t hi) {
    if (val < lo) return lo;
    if (val > hi) return hi;
    return val;
}
```

Explicit range checks keep narrow fields honest and prevent silent truncation from turning large inputs into tiny buffer sizes.
