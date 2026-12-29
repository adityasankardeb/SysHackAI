# Tier 2: OS Internals, Virtual Memory & Performance Engineering

## Virtual Memory, Paging & Copy-on-Write (MIT 6.1810 / xv6)
Every process executes in its own virtual address space translated by hardware page tables (e.g., 4-level paging on x86-64 or Sv39 on RISC-V). Each Page Table Entry (PTE) encodes physical page number (PPN) plus permission flags (`Valid`, `Read`, `Write`, `Execute`, `User`).

In **Copy-on-Write (CoW) `fork()`**, parent and child initially share read-only physical frames tagged with a software `COW` bit. On the first write, the CPU raises a page fault trap; the kernel verifies the `COW` bit, allocates a fresh physical frame, copies the 4 KiB page, decrements the old frame's refcount, updates the faulting PTE to writable, and resumes the instruction seamlessly.

## CPU Cache Hierarchy & False Sharing
Modern CPUs fetch memory in 64-byte cache lines. Two independent threads writing to adjacent fields that land on the *same* 64-byte cache line force coherence traffic (MESI invalidations), slashing throughput by 5–20x. Align hot per-thread or producer/consumer indices to cache-line boundaries (`_Alignas(64)`).

## Systematic Debugging Workflow
1. **Reproduce deterministically** with minimal input and exact compiler flags.
2. **Compile with warnings & sanitizers**: `-Wall -Wextra -Werror -g -fsanitize=address,undefined`.
3. **Inspect ground truth** instead of guessing: `gdb` (`bt`, `info registers`, `x/16gx $rsp`), `strace` for syscall failures, `readelf -l/-s` and `objdump -d` for binary layout, `perf record/report` for hotspots.
4. **Form one falsifiable hypothesis** before changing code, then verify with a regression test.
