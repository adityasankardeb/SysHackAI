"""Lightweight pure-Python BM25 retriever over local systems docs & curriculum."""

from __future__ import annotations

import math
import re
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

_WORD_RE = re.compile(r"[a-z0-9_]+")


def _tokenize(text: str) -> list[str]:
    return _WORD_RE.findall(text.lower())


@dataclass
class DocChunk:
    doc_id: str
    source: str
    text: str
    tokens: list[str]


class BM25Index:
    """Okapi BM25 retriever (zero external dependencies)."""

    def __init__(self, k1: float = 1.5, b: float = 0.75) -> None:
        self.k1 = k1
        self.b = b
        self.chunks: list[DocChunk] = []
        self._doc_freqs: Counter[str] = Counter()
        self._avg_len: float = 0.0

    def add_document(self, source: str, text: str, max_chars: int = 1200) -> None:
        paragraphs = [p.strip() for p in re.split(r"\n\s*\n", text) if p.strip()]
        buf = ""
        idx = 0
        for p in paragraphs:
            if len(buf) + len(p) + 2 > max_chars and buf:
                self._add_chunk(f"{source}#{idx}", source, buf)
                idx += 1
                buf = p
            else:
                buf = f"{buf}\n\n{p}".strip() if buf else p
        if buf:
            self._add_chunk(f"{source}#{idx}", source, buf)

    def _add_chunk(self, doc_id: str, source: str, text: str) -> None:
        toks = _tokenize(text)
        if not toks:
            return
        self.chunks.append(DocChunk(doc_id=doc_id, source=source, text=text, tokens=toks))
        for term in set(toks):
            self._doc_freqs[term] += 1
        self._avg_len = sum(len(c.tokens) for c in self.chunks) / len(self.chunks)

    @classmethod
    def from_directory(cls, directory: str | Path) -> "BM25Index":
        index = cls()
        root = Path(directory)
        for ext in ("*.md", "*.txt", "*.c", "*.h", "*.py"):
            for fp in sorted(root.rglob(ext)):
                index.add_document(str(fp.relative_to(root)), fp.read_text(encoding="utf-8", errors="ignore"))
        return index

    def search(self, query: str, top_k: int = 3) -> list[tuple[float, DocChunk]]:
        q_terms = _tokenize(query)
        if not q_terms or not self.chunks:
            return []
        n = len(self.chunks)
        scored: list[tuple[float, DocChunk]] = []
        for chunk in self.chunks:
            tf = Counter(chunk.tokens)
            dl = len(chunk.tokens)
            score = 0.0
            for t in q_terms:
                df = self._doc_freqs.get(t, 0)
                if df == 0:
                    continue
                idf = math.log(1.0 + (n - df + 0.5) / (df + 0.5))
                freq = tf.get(t, 0)
                denom = freq + self.k1 * (1.0 - self.b + self.b * dl / max(1e-9, self._avg_len))
                score += idf * (freq * (self.k1 + 1.0)) / max(1e-9, denom)
            if score > 0:
                scored.append((score, chunk))
        scored.sort(key=lambda pair: pair[0], reverse=True)
        return scored[:top_k]
