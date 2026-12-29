"""Official Final-Year Capstone Project Verifier (Graduation Gate).

Project: "NASA-Grade Flight Telemetry Frame Parser, SEU CRC-32 Integrity Verifier,
Constant-Time Auth Validator & Overflow-Safe Aligned Arena Allocator (C11)"

Compiled strictly with `gcc -std=c11 -O2 -Wall -Wextra -Werror` and executed
against adversarial test vectors (radiation bit-flips, integer wraparound,
truncated frames, bad sync bytes, alignment traps, timing-safe auth check).
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.rl.verifiers import verify_c_solution

CAPSTONE_TITLE = "Flight Telemetry Engine (BE Parser + CRC-32 SEU Guard + Aligned Arena + CT Auth)"

CAPSTONE_HARNESS = r"""
#include <assert.h>
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>

typedef struct { uint8_t *base; size_t capacity; size_t offset; } Arena;
typedef struct { uint16_t msg_type; uint16_t payload_len; uint8_t *payload; } TelemetryFrame;

void *arena_alloc(Arena *a, size_t size, size_t align);
uint32_t crc32_ieee(const uint8_t *data, size_t len);
bool ct_memeq(const uint8_t *a, const uint8_t *b, size_t n);
bool parse_telemetry_frame(
    const uint8_t *wire, size_t wire_len,
    const uint8_t expected_tag[8],
    Arena *arena,
    TelemetryFrame *out
);

static void write_be32(uint8_t *p, uint32_t v) {
    p[0] = (uint8_t)(v >> 24); p[1] = (uint8_t)(v >> 16);
    p[2] = (uint8_t)(v >> 8);  p[3] = (uint8_t)v;
}
static void write_be16(uint8_t *p, uint16_t v) {
    p[0] = (uint8_t)(v >> 8); p[1] = (uint8_t)v;
}

int main(void) {
    _Alignas(16) uint8_t mem[256];
    Arena arena = {mem, sizeof(mem), 0};
    const uint8_t key_tag[8] = {0xDE,0xAD,0xBE,0xEF,0x10,0x20,0x30,0x40};
    const uint8_t bad_tag[8] = {0xDE,0xAD,0xBE,0xEF,0x10,0x20,0x30,0x41};
    const char *msg = "TELEM:ALT=420KM";
    size_t plen = strlen(msg);

    // Wire layout: [SYNC:4][TYPE:2][LEN:2][TAG:8][PAYLOAD:LEN][CRC32:4]
    uint8_t frame[128];
    size_t hdr_len = 16;
    write_be32(frame + 0, 0xCAFEBABEu);
    write_be16(frame + 4, 0x0042u);
    write_be16(frame + 6, (uint16_t)plen);
    memcpy(frame + 8, key_tag, 8);
    memcpy(frame + hdr_len, msg, plen);
    uint32_t crc = crc32_ieee(frame, hdr_len + plen);
    write_be32(frame + hdr_len + plen, crc);
    size_t total_len = hdr_len + plen + 4;

    TelemetryFrame out = {0, 0, NULL};
    // 1. Valid frame must parse cleanly into 8-byte aligned arena memory
    assert(parse_telemetry_frame(frame, total_len, key_tag, &arena, &out));
    assert(out.msg_type == 0x0042u && out.payload_len == plen);
    assert(((uintptr_t)out.payload % 8) == 0);
    assert(memcmp(out.payload, msg, plen) == 0);

    // 2. Single-bit radiation SEU flip MUST be rejected by CRC-32
    frame[hdr_len + 3] ^= 0x04u;
    assert(!parse_telemetry_frame(frame, total_len, key_tag, &arena, &out));
    frame[hdr_len + 3] ^= 0x04u;

    // 3. Bad auth tag MUST be rejected (constant-time compare)
    assert(!parse_telemetry_frame(frame, total_len, bad_tag, &arena, &out));

    // 4. Truncated & bad-sync frames MUST fail closed
    assert(!parse_telemetry_frame(frame, total_len - 1, key_tag, &arena, &out));
    frame[0] ^= 0xFFu;
    assert(!parse_telemetry_frame(frame, total_len, key_tag, &arena, &out));
    frame[0] ^= 0xFFu;

    // 5. Overflow-safe arena must reject non-pow2 align & huge size wrap
    assert(arena_alloc(&arena, 8, 3) == NULL);
    assert(arena_alloc(&arena, SIZE_MAX, 8) == NULL);

    // 6. Exhausted arena must fail cleanly
    Arena tiny = {mem, 4, 0};
    assert(!parse_telemetry_frame(frame, total_len, key_tag, &tiny, &out));

    puts("CAPSTONE_OK");
    return 0;
}
"""

CAPSTONE_ORACLE = r"""
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#include <string.h>

typedef struct { uint8_t *base; size_t capacity; size_t offset; } Arena;
typedef struct { uint16_t msg_type; uint16_t payload_len; uint8_t *payload; } TelemetryFrame;

static uint32_t read_be32(const uint8_t *b) {
    return ((uint32_t)b[0] << 24) | ((uint32_t)b[1] << 16) | ((uint32_t)b[2] << 8) | (uint32_t)b[3];
}
static uint16_t read_be16(const uint8_t *b) {
    return (uint16_t)(((uint16_t)b[0] << 8) | (uint16_t)b[1]);
}

void *arena_alloc(Arena *a, size_t size, size_t align) {
    if (a == NULL || a->base == NULL) return NULL;
    if (align == 0 || (align & (align - 1)) != 0) return NULL;
    size_t mask = align - 1;
    if (a->offset > SIZE_MAX - mask) return NULL;
    size_t aligned = (a->offset + mask) & ~mask;
    if (aligned > a->capacity || size > a->capacity - aligned) return NULL;
    void *ptr = a->base + aligned;
    a->offset = aligned + size;
    return ptr;
}

uint32_t crc32_ieee(const uint8_t *data, size_t len) {
    uint32_t crc = 0xFFFFFFFFu;
    for (size_t i = 0; i < len; i++) {
        crc ^= (uint32_t)data[i];
        for (int b = 0; b < 8; b++) {
            uint32_t mask = -(crc & 1u);
            crc = (crc >> 1) ^ (0xEDB88320u & mask);
        }
    }
    return ~crc;
}

bool ct_memeq(const uint8_t *a, const uint8_t *b, size_t n) {
    if (n == 0) return true;
    if (a == NULL || b == NULL) return false;
    uint8_t diff = 0;
    for (size_t i = 0; i < n; i++) diff |= (uint8_t)(a[i] ^ b[i]);
    return diff == 0;
}

bool parse_telemetry_frame(
    const uint8_t *wire, size_t wire_len,
    const uint8_t expected_tag[8],
    Arena *arena,
    TelemetryFrame *out
) {
    if (!wire || !expected_tag || !arena || !out) return false;
    if (wire_len < 20) return false;
    if (read_be32(wire) != 0xCAFEBABEu) return false;
    uint16_t msg_type = read_be16(wire + 4);
    uint16_t plen = read_be16(wire + 6);
    if ((size_t)plen > wire_len - 20 || 16 + (size_t)plen + 4 != wire_len) return false;
    uint32_t expected_crc = read_be32(wire + 16 + plen);
    if (crc32_ieee(wire, 16 + plen) != expected_crc) return false;
    if (!ct_memeq(wire + 8, expected_tag, 8)) return false;
    uint8_t *dst = (uint8_t *)arena_alloc(arena, plen, 8);
    if (dst == NULL) return false;
    if (plen > 0) memcpy(dst, wire + 16, plen);
    out->msg_type = msg_type;
    out->payload_len = plen;
    out->payload = dst;
    return true;
}
"""


def verify_capstone(code: str, allow_local_unsafe: bool = False) -> dict:
    res = verify_c_solution(
        code,
        CAPSTONE_HARNESS,
        expected_stdout="CAPSTONE_OK",
        allow_local_unsafe=allow_local_unsafe,
        require_sanitizers=not allow_local_unsafe,
    )
    return {
        "title": CAPSTONE_TITLE,
        "passed": res.passed,
        "reward": res.reward,
        "stage": res.stage,
        "sandbox": res.sandbox,
        "stderr": res.stderr[:1000],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Verify the official Final-Year Capstone Project.")
    parser.add_argument("--oracle", action="store_true", help="Verify capstone harness using reference solution")
    parser.add_argument("--submission", help="Path to C file implementing the capstone")
    parser.add_argument("--allow-local-unsafe", action="store_true", help="Allow bare-host execution when Docker/Podman is unavailable (trusted code only)")
    parser.add_argument("--save", default=str(ROOT / ".cache" / "capstone_latest.json"))
    args = parser.parse_args()

    if args.oracle:
        code = CAPSTONE_ORACLE
    elif args.submission:
        code = Path(args.submission).read_text(encoding="utf-8")
    else:
        raise SystemExit("Pass --oracle or --submission <file.c>")

    report = verify_capstone(code, allow_local_unsafe=args.allow_local_unsafe)
    out = Path(args.save)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))
    if not report["passed"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
