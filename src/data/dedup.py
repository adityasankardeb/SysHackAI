"""Exact + MinHash LSH fuzzy deduplication.

Grounded in Lee et al., "Deduplicating Training Data Makes Language Models Better"
(arXiv:2107.06499). Uses pure Python + deterministic SHA-1/blake2b hashing so it
runs identically on Windows and Linux without native C extensions.
"""

from __future__ import annotations

import hashlib
import re
from collections import defaultdict
from dataclasses import dataclass

_TOKEN_RE = re.compile(r"[A-Za-z0-9_]+")
_MERSENNE_PRIME = (1 << 61) - 1


def normalize_text(text: str) -> str:
    return " ".join(text.lower().split())


def exact_hash(text: str) -> str:
    return hashlib.sha256(normalize_text(text).encode("utf-8")).hexdigest()


def word_shingles(text: str, n: int = 5) -> set[str]:
    tokens = _TOKEN_RE.findall(text.lower())
    if len(tokens) < n:
        return {" ".join(tokens)} if tokens else set()
    return {" ".join(tokens[i : i + n]) for i in range(len(tokens) - n + 1)}


def _hash_shingle(shingle: str) -> int:
    digest = hashlib.blake2b(shingle.encode("utf-8"), digest_size=8).digest()
    return int.from_bytes(digest, "little") & ((1 << 61) - 1)


def _make_permutations(num_perm: int, seed: int = 42) -> list[tuple[int, int]]:
    perms: list[tuple[int, int]] = []
    for i in range(num_perm):
        h = hashlib.sha256(f"{seed}:{i}".encode("utf-8")).digest()
        a = (int.from_bytes(h[:8], "little") % (_MERSENNE_PRIME - 1)) + 1
        b = int.from_bytes(h[8:16], "little") % _MERSENNE_PRIME
        perms.append((a, b))
    return perms


@dataclass
class DedupStats:
    total: int
    kept: int
    exact_removed: int
    fuzzy_removed: int


class MinHashDeduplicator:
    """Two-stage exact SHA-256 + MinHash LSH near-duplicate filter."""

    def __init__(
        self,
        num_perm: int = 64,
        bands: int = 16,
        shingle_size: int = 5,
        jaccard_threshold: float = 0.8,
        seed: int = 42,
    ) -> None:
        if num_perm % bands != 0:
            raise ValueError("num_perm must be evenly divisible by bands")
        self.num_perm = num_perm
        self.bands = bands
        self.rows = num_perm // bands
        self.shingle_size = shingle_size
        self.jaccard_threshold = jaccard_threshold
        self._perms = _make_permutations(num_perm, seed=seed)

    def signature(self, shingles: set[str]) -> tuple[int, ...]:
        if not shingles:
            return tuple(0 for _ in range(self.num_perm))
        vals = [_hash_shingle(s) for s in shingles]
        sig: list[int] = []
        for a, b in self._perms:
            m = min((a * v + b) % _MERSENNE_PRIME for v in vals)
            sig.append(m)
        return tuple(sig)

    @staticmethod
    def jaccard(a: set[str], b: set[str]) -> float:
        if not a and not b:
            return 1.0
        if not a or not b:
            return 0.0
        return len(a & b) / len(a | b)

    def deduplicate(self, docs: list[str]) -> tuple[list[str], DedupStats]:
        seen_exact: set[str] = set()
        buckets: dict[tuple[int, tuple[int, ...]], list[int]] = defaultdict(list)
        kept_docs: list[str] = []
        kept_shingles: list[set[str]] = []
        exact_removed = 0
        fuzzy_removed = 0

        for doc in docs:
            eh = exact_hash(doc)
            if eh in seen_exact:
                exact_removed += 1
                continue

            shingles = word_shingles(doc, n=self.shingle_size)
            sig = self.signature(shingles)

            # Gather LSH candidate indices
            candidates: set[int] = set()
            for band_idx in range(self.bands):
                start = band_idx * self.rows
                band_key = (band_idx, sig[start : start + self.rows])
                candidates.update(buckets.get(band_key, ()))

            is_dup = False
            for cand_idx in candidates:
                if self.jaccard(shingles, kept_shingles[cand_idx]) >= self.jaccard_threshold:
                    is_dup = True
                    break

            if is_dup:
                fuzzy_removed += 1
                continue

            doc_idx = len(kept_docs)
            seen_exact.add(eh)
            kept_docs.append(doc)
            kept_shingles.append(shingles)
            for band_idx in range(self.bands):
                start = band_idx * self.rows
                buckets[(band_idx, sig[start : start + self.rows])].append(doc_idx)

        return kept_docs, DedupStats(
            total=len(docs),
            kept=len(kept_docs),
            exact_removed=exact_removed,
            fuzzy_removed=fuzzy_removed,
        )
