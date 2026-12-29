"""Heuristic educational & systems-code quality filter.

Inspired by Gunasekar et al., "Textbooks Are All You Need" (arXiv:2306.11644)
and SmolLM / FineWeb-Edu filtering: rewards structured technical prose, code
blocks, explanations, and clean symbol density while rejecting boilerplate/spam.
"""

from __future__ import annotations

import re

_SYSTEMS_KEYWORDS = (
    "memory", "pointer", "stack", "heap", "syscall", "kernel", "page", "virtual",
    "cache", "thread", "mutex", "atomic", "lock", "allocator", "malloc", "free",
    "overflow", "bounds", "alignment", "endian", "register", "assembly", "elf",
    "compiler", "linker", "sanitizer", "fuzz", "patch", "socket", "buffer",
    "int", "uint", "size_t", "struct", "typedef", "return", "include", "errno",
)

_SPAM_PATTERNS = re.compile(
    r"(lorem ipsum|subscribe now|buy now|click here|cookie policy|terms of service)",
    re.IGNORECASE,
)


def quality_score(text: str) -> float:
    """Return a quality score in [0.0, 1.0] for systems-engineering educational value."""
    stripped = text.strip()
    if len(stripped) < 40:
        return 0.0
    if _SPAM_PATTERNS.search(stripped):
        return 0.05

    lines = [ln for ln in stripped.splitlines() if ln.strip()]
    avg_line = len(stripped) / max(1, len(lines))
    # Penalize giant minified lines / walls of raw hex
    if avg_line > 400:
        return 0.1

    lower = stripped.lower()
    words = re.findall(r"[a-z0-9_]+", lower)
    if len(words) < 10:
        return 0.1

    unique_ratio = len(set(words)) / len(words)
    word_set = set(words)
    keyword_hits = sum(1 for kw in _SYSTEMS_KEYWORDS if kw in word_set)
    if keyword_hits < 2:
        return 0.1
    keyword_score = min(1.0, keyword_hits / 6.0)
    structure_score = 0.0
    if "```" in stripped or "{" in stripped and ";" in stripped:
        structure_score += 0.5
    if "#" in stripped or "##" in stripped or "\n\n" in stripped:
        structure_score += 0.5

    # Weighted blend
    score = 0.35 * keyword_score + 0.30 * min(1.0, unique_ratio / 0.6) + 0.25 * structure_score + 0.10
    return max(0.0, min(1.0, round(score, 4)))


def filter_documents(docs: list[str], min_score: float = 0.35) -> list[str]:
    return [d for d in docs if quality_score(d) >= min_score]
