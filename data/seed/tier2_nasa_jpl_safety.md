# Tier 2 / Aerospace Systems Engineering: NASA SE Principles & JPL Power of Ten

> Curated original study summary referencing public-domain U.S. government engineering literature:
> - **NASA Systems Engineering Handbook** (`NASA/SP-2016-6105 Rev2`)
> - **NASA JPL "The Power of Ten — Rules for Developing Safety-Critical Code"** (Gerard J. Holzmann)

## NASA Systems Engineering Core Lifecycle
High-reliability systems (spacecraft, kernels, safety-critical infrastructure) follow disciplined engineering processes rather than ad-hoc patching:
1. **Requirements Traceability:** Every behavior has an unambiguous, testable requirement (`shall` statements) mapped to a concrete verification test before code is written.
2. **Decomposition & Interfaces:** Break complex systems into isolated subsystems with strict Interface Control Documents (ICDs) — explicit byte layouts, error codes, timeouts, and ownership rules.
3. **Verification vs. Validation (V-Model):**
   - *Verification* ("Did we build the system right?") — unit tests, static analysis, fuzzing, formal bounds checks.
   - *Validation* ("Did we build the right system?") — end-to-end mission/benchmark tests under realistic stress.
4. **Failure Modes & Effects Analysis (FMEA):** Enumerate how each component can fail (timeout, OOM, integer wrap, bit flip, malformed frame), score severity/likelihood, and design **fail-safe / fail-closed** defaults.
5. **Configuration Management & Regression Testing:** Version every parameter, dataset hash, and test harness; never ship a change without running the baseline regression suite.

## JPL "Power of Ten" Rules for Safety-Critical C Code
1. **Simple Control Flow:** Avoid `goto`, `setjmp`/`longjmp`, and direct or indirect recursion — makes stack depth and execution paths statically analyzable.
2. **Fixed Loop Bounds:** Every loop must have a statically verifiable upper bound so runaway loops cannot hang flight software or servers.
3. **No Dynamic Memory After Initialization:** Avoid post-init `malloc`/`free` (use static buffers or pre-sized arenas) to eliminate fragmentation, leaks, and UAF bugs.
4. **Short Functions:** Keep functions small (~one printed page / ~60 lines) so each function can be understood, audited, and proven in one pass.
5. **High Assertion Density:** Assert preconditions, postconditions, and invariants (minimum ~2 assertions per function) so anomalies fail loudly and immediately.
6. **Minimal Variable Scope:** Declare data at the smallest possible scope to prevent accidental aliasing and state corruption.
7. **Check All Return Values & Parameters:** Never ignore return codes (or explicitly cast `(void)` when intentionally discarding) and validate every non-trivial pointer/length parameter.
8. **Restricted Preprocessor Use:** Limit macros to header includes and simple constants; avoid token-pasting and clever macro control flow that obscure static analyzers.
9. **Limited Pointer Indirection:** Restrict to at most one level of dereference in routine code and avoid function pointers where static dispatch suffices.
10. **Zero Warnings, Static Analysis From Day 1:** Compile with the strictest warnings (`-Wall -Wextra -Werror`) and run static analyzers/sanitizers cleanly on every build.
