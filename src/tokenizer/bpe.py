"""Byte-level Byte Pair Encoding (BPE) tokenizer implemented from scratch.

Follows Sennrich et al. (arXiv:1508.07909) with GPT-2 style byte-level base
vocabulary (256 raw bytes -> zero <unk> tokens on arbitrary C/assembly/UTF-8),
plus explicit special tokens for chat/reasoning/tool trajectories.
"""

from __future__ import annotations

import argparse
import json
import re
from collections import Counter
from pathlib import Path
from typing import Iterable

# Pre-tokenize into short whitespace-preserving pieces so BPE train & encode
# can memoize repeated words/symbols (100x faster on multi-MB textbook corpora!).
_CHUNK_RE = re.compile(r"\s+|\w+|[^\s\w]+")

DEFAULT_SPECIAL_TOKENS: tuple[str, ...] = (
    "<|pad|>",
    "<|bos|>",
    "<|eos|>",
    "<|im_start|>",
    "<|im_end|>",
    "<think>",
    "</think>",
    "<tool_call>",
    "</tool_call>",
    "<tool_result>",
    "</tool_result>",
)


def _get_pair_counts(token_seqs: list[list[int]]) -> Counter[tuple[int, int]]:
    counts: Counter[tuple[int, int]] = Counter()
    for seq in token_seqs:
        for i in range(len(seq) - 1):
            counts[(seq[i], seq[i + 1])] += 1
    return counts


def _merge_seq(seq: list[int], pair: tuple[int, int], new_id: int) -> list[int]:
    a, b = pair
    out: list[int] = []
    i = 0
    n = len(seq)
    while i < n:
        if i + 1 < n and seq[i] == a and seq[i + 1] == b:
            out.append(new_id)
            i += 2
        else:
            out.append(seq[i])
            i += 1
    return out


class ByteBPETokenizer:
    """Lossless byte-level BPE tokenizer with special token support."""

    def __init__(
        self,
        merges: dict[tuple[int, int], int] | None = None,
        special_tokens: Iterable[str] = DEFAULT_SPECIAL_TOKENS,
    ) -> None:
        self.merges: dict[tuple[int, int], int] = dict(merges) if merges else {}
        self.special_tokens: list[str] = list(special_tokens)
        self._base_vocab: dict[int, bytes] = {i: bytes([i]) for i in range(256)}
        self._rebuild_tables()

    def _rebuild_tables(self) -> None:
        self.vocab: dict[int, bytes] = dict(self._base_vocab)
        for (a, b), new_id in sorted(self.merges.items(), key=lambda kv: kv[1]):
            self.vocab[new_id] = self.vocab[a] + self.vocab[b]
        self.special_to_id: dict[str, int] = {}
        self.id_to_special: dict[int, str] = {}
        next_id = 256 + len(self.merges)
        for tok in self.special_tokens:
            self.special_to_id[tok] = next_id
            self.id_to_special[next_id] = tok
            next_id += 1
        self._encode_cache: dict[bytes, list[int]] = {}

    @property
    def vocab_size(self) -> int:
        return 256 + len(self.merges) + len(self.special_tokens)

    @property
    def bos_id(self) -> int:
        return self.special_to_id["<|bos|>"]

    @property
    def eos_id(self) -> int:
        return self.special_to_id["<|eos|>"]

    @property
    def pad_id(self) -> int:
        return self.special_to_id["<|pad|>"]

    def train(
        self,
        texts: Iterable[str],
        vocab_size: int = 1024,
        min_freq: int = 2,
        max_train_bytes: int = 250_000,
    ) -> None:
        """Train BPE merge rules fast using chunk-frequency weighting + sampling."""
        min_required = 256 + len(self.special_tokens)
        if vocab_size < min_required:
            raise ValueError(f"vocab_size must be >= {min_required} (256 bytes + {len(self.special_tokens)} special tokens)")

        num_merges = vocab_size - min_required
        doc_list = [t for t in texts if t]
        # Stratified sample across docs if corpus exceeds max_train_bytes
        total_len = sum(len(t) for t in doc_list)
        per_doc_cap = max(2048, max_train_bytes // max(1, len(doc_list))) if total_len > max_train_bytes else None

        word_counts: Counter[bytes] = Counter()
        for text in doc_list:
            sample = text[:per_doc_cap] if (per_doc_cap is not None and len(text) > per_doc_cap) else text
            for piece in _CHUNK_RE.findall(sample):
                raw = piece.encode("utf-8")
                if raw:
                    word_counts[raw] += 1

        # Work on unique chunks weighted by frequency -> dramatically fewer iterations!
        vocab_seqs: list[tuple[list[int], int]] = [(list(raw), freq) for raw, freq in word_counts.items()]
        self.merges = {}

        for step in range(num_merges):
            counts: Counter[tuple[int, int]] = Counter()
            for seq, freq in vocab_seqs:
                n = len(seq)
                if n < 2:
                    continue
                for i in range(n - 1):
                    counts[(seq[i], seq[i + 1])] += freq
            if not counts:
                break
            best_pair, best_freq = counts.most_common(1)[0]
            if best_freq < min_freq:
                break
            new_id = 256 + step
            self.merges[best_pair] = new_id
            a, b = best_pair
            updated: list[tuple[list[int], int]] = []
            for seq, freq in vocab_seqs:
                if len(seq) >= 2 and a in seq:
                    updated.append((_merge_seq(seq, best_pair, new_id), freq))
                else:
                    updated.append((seq, freq))
            vocab_seqs = updated

        self._rebuild_tables()

    def _encode_chunk(self, raw: bytes) -> list[int]:
        cached = self._encode_cache.get(raw)
        if cached is not None:
            return cached
        ids = list(raw)
        if len(ids) >= 2 and self.merges:
            while len(ids) >= 2:
                best_pair = None
                best_rank = float("inf")
                for i in range(len(ids) - 1):
                    pair = (ids[i], ids[i + 1])
                    rank = self.merges.get(pair)
                    if rank is not None and rank < best_rank:
                        best_rank = rank
                        best_pair = pair
                if best_pair is None:
                    break
                ids = _merge_seq(ids, best_pair, self.merges[best_pair])
        if len(self._encode_cache) < 200_000:
            self._encode_cache[raw] = ids
        return ids

    def _encode_bytes(self, raw: bytes) -> list[int]:
        if not raw or not self.merges:
            return list(raw)
        text = raw.decode("utf-8", errors="surrogateescape")
        out: list[int] = []
        for piece in _CHUNK_RE.findall(text):
            out.extend(self._encode_chunk(piece.encode("utf-8", errors="surrogateescape")))
        return out

    def encode(self, text: str, add_bos: bool = False, add_eos: bool = False) -> list[int]:
        """Encode text into token IDs, honoring special tokens verbatim."""
        ids: list[int] = [self.bos_id] if add_bos else []
        if not self.special_tokens:
            ids.extend(self._encode_bytes(text.encode("utf-8")))
        else:
            # Greedy longest-match scan for special tokens
            ordered = sorted(self.special_tokens, key=len, reverse=True)
            pos = 0
            buf_start = 0
            n = len(text)
            while pos < n:
                matched = None
                for tok in ordered:
                    if text.startswith(tok, pos):
                        matched = tok
                        break
                if matched is not None:
                    if pos > buf_start:
                        ids.extend(self._encode_bytes(text[buf_start:pos].encode("utf-8")))
                    ids.append(self.special_to_id[matched])
                    pos += len(matched)
                    buf_start = pos
                else:
                    pos += 1
            if buf_start < n:
                ids.extend(self._encode_bytes(text[buf_start:].encode("utf-8")))
        if add_eos:
            ids.append(self.eos_id)
        return ids

    def decode(self, ids: Iterable[int], skip_special: bool = False) -> str:
        """Decode token IDs back to exact UTF-8 text (lossless round-trip)."""
        chunks: list[bytes] = []
        for tid in ids:
            if tid in self.id_to_special:
                if not skip_special:
                    chunks.append(self.id_to_special[tid].encode("utf-8"))
            elif tid in self.vocab:
                chunks.append(self.vocab[tid])
            else:
                raise KeyError(f"Unknown token id: {tid}")
        return b"".join(chunks).decode("utf-8", errors="replace")

    def save(self, out_dir: str | Path) -> None:
        out = Path(out_dir)
        out.mkdir(parents=True, exist_ok=True)
        payload = {
            "type": "byte_bpe",
            "special_tokens": self.special_tokens,
            "merges": [[a, b, new_id] for (a, b), new_id in sorted(self.merges.items(), key=lambda kv: kv[1])],
        }
        (out / "tokenizer.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")

    @classmethod
    def load(cls, path: str | Path) -> "ByteBPETokenizer":
        p = Path(path)
        if p.is_dir():
            p = p / "tokenizer.json"
        data = json.loads(p.read_text(encoding="utf-8"))
        merges = {(int(a), int(b)): int(nid) for a, b, nid in data["merges"]}
        return cls(merges=merges, special_tokens=data["special_tokens"])


def _load_texts(input_dir: Path) -> list[str]:
    texts: list[str] = []
    for ext in ("*.md", "*.txt", "*.c", "*.h", "*.py", "*.rs", "*.S", "*.asm"):
        for fp in sorted(input_dir.rglob(ext)):
            texts.append(fp.read_text(encoding="utf-8", errors="ignore"))
    return texts


def main() -> None:
    parser = argparse.ArgumentParser(description="Train a byte-level BPE tokenizer from scratch.")
    parser.add_argument("--input", required=True, help="Directory with training text/code files")
    parser.add_argument("--output", required=True, help="Output directory for tokenizer.json")
    parser.add_argument("--vocab-size", type=int, default=1024, help="Target total vocabulary size")
    parser.add_argument("--min-freq", type=int, default=2, help="Minimum pair frequency for merge")
    args = parser.parse_args()

    texts = _load_texts(Path(args.input))
    if not texts:
        raise SystemExit(f"No readable corpus files found under {args.input}")
    tok = ByteBPETokenizer()
    tok.train(texts, vocab_size=args.vocab_size, min_freq=args.min_freq)
    tok.save(args.output)

    sample = "\n\n".join(texts)
    encoded = tok.encode(sample)
    raw_bytes = len(sample.encode("utf-8"))
    print(f"Saved tokenizer to {args.output}/tokenizer.json")
    print(f"  docs={len(texts)} | vocab_size={tok.vocab_size} | merges={len(tok.merges)}")
    print(f"  bytes={raw_bytes} | tokens={len(encoded)} | bytes/token={raw_bytes / max(1, len(encoded)):.2f}")


if __name__ == "__main__":
    main()
