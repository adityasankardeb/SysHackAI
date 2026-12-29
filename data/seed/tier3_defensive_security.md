# Tier 3: Defensive Security, Memory Safety & Vulnerability Remediation

> Scope: Defensive systems engineering, root-cause auditing, patching, and authorized local lab analysis only.

## Classic Memory-Safety Root Causes
1. **Stack/Heap Buffer Overflow:** Writing beyond allocated bounds (e.g., `memcpy(dst, src, untrusted_len)` without checking `untrusted_len <= dst_cap`). Overwrites adjacent objects, heap metadata, or saved return addresses.
2. **Integer Wraparound in Allocation:** `calloc`/`malloc(count * sizeof(T))` can wrap on 32-bit or huge 64-bit counts, allocating a tiny buffer followed by a huge copy. Always use `calloc` or overflow-checked multiplication.
3. **Use-After-Free (UAF) & Double Free:** Retaining a dangling pointer after `free()` lets later allocations reuse that slot with attacker-controlled types/data. Null pointers immediately after freeing inside owned structs and enforce single ownership.
4. **Command / Path Injection:** Never pass untrusted strings to `system()` or concatenate unvalidated paths (`../` traversal). Use `execve` with explicit argv arrays and canonicalize paths against an allowed root directory.

## Modern Exploit Mitigations (Defense in Depth)
- **Stack Canaries (`-fstack-protector-strong`):** Detects linear stack overwrites before function return.
- **NX / DEP:** Marks heap and stack non-executable (W^X).
- **PIE + ASLR:** Randomizes base addresses of binary, shared libs, heap, and stack each execution.
- **RELRO (`-Wl,-z,relro,-z,now`):** Marks GOT read-only after dynamic linking.
- **Kernel:** KASLR, SMEP (block executing user pages in ring 0), SMAP (block reading/writing user pages directly), KPTI.

## Patch Verification Discipline
A security fix is complete only when:
1. A regression test reproduces the bug **before** the patch (e.g., rejected safely instead of overflowing/crashing).
2. The patch eliminates the root cause (not just one symptom) without violating API contracts.
3. All existing functional tests pass under strict flags (`-Wall -Wextra -Werror`) and sanitizers.
