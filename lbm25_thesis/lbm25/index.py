"""In-memory inverted index for sparse retrieval (BM25, BM25L, BM25+, RM3, LBM25).

Supports:
- Building from an in-memory corpus dict (SciFact, TREC-COVID)
- Streaming build directly from corpus.jsonl (memory-efficient for MS MARCO)
- Disk save/load caching so multi-method evaluations build the index once
"""

from __future__ import annotations

import json
import pickle
from collections import Counter, defaultdict
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np

from lbm25.preprocessing import SparsePreprocessor


class InvertedIndex:
    """Compact NumPy-backed inverted index with unstemmed vocabulary.

    Postings for each term are stored as a pair of contiguous int32 arrays:
        (doc_indices, term_frequencies)
    """

    def __init__(
        self,
        doc_ids: List[str],
        doc_lengths: np.ndarray,
        postings: Dict[str, Tuple[np.ndarray, np.ndarray]],
    ) -> None:
        self.doc_ids: List[str] = doc_ids
        self.doc_id_to_idx: Dict[str, int] = {
            doc_id: idx for idx, doc_id in enumerate(doc_ids)
        }
        self.doc_lengths: np.ndarray = doc_lengths.astype(np.int32, copy=False)
        self.postings: Dict[str, Tuple[np.ndarray, np.ndarray]] = postings

        self.N: int = len(doc_ids)
        self.avgdl: float = float(np.mean(self.doc_lengths)) if self.N > 0 else 0.0
        self.vocab: List[str] = sorted(postings.keys())
        self.df: Dict[str, int] = {
            term: int(len(doc_idxs)) for term, (doc_idxs, _) in postings.items()
        }

    @classmethod
    def build(
        cls,
        corpus: Dict[str, Dict[str, str]],
        preprocessor: SparsePreprocessor,
    ) -> "InvertedIndex":
        """Build an inverted index from an in-memory BEIR corpus dictionary."""
        doc_ids = list(corpus.keys())
        num_docs = len(doc_ids)
        doc_lengths = np.zeros(num_docs, dtype=np.int32)

        raw_doc_idxs: Dict[str, List[int]] = defaultdict(list)
        raw_tfs: Dict[str, List[int]] = defaultdict(list)

        for idx, doc_id in enumerate(doc_ids):
            doc = corpus[doc_id]
            title = doc.get("title", "") or ""
            text = doc.get("text", "") or ""
            combined = f"{title} {text}".strip() if title else text
            tokens = preprocessor.tokenize(combined)
            doc_lengths[idx] = len(tokens)
            if not tokens:
                continue
            tf_counts = Counter(tokens)
            for term, tf in tf_counts.items():
                raw_doc_idxs[term].append(idx)
                raw_tfs[term].append(tf)

        postings: Dict[str, Tuple[np.ndarray, np.ndarray]] = {
            term: (
                np.asarray(raw_doc_idxs[term], dtype=np.int32),
                np.asarray(raw_tfs[term], dtype=np.int32),
            )
            for term in raw_doc_idxs
        }
        return cls(doc_ids=doc_ids, doc_lengths=doc_lengths, postings=postings)

    @classmethod
    def build_from_jsonl(
        cls,
        corpus_jsonl: str | Path,
        preprocessor: SparsePreprocessor,
    ) -> "InvertedIndex":
        """Stream corpus.jsonl line by line to build the index with lower peak RAM."""
        doc_ids: List[str] = []
        doc_lengths_list: List[int] = []
        raw_doc_idxs: Dict[str, List[int]] = defaultdict(list)
        raw_tfs: Dict[str, List[int]] = defaultdict(list)

        with Path(corpus_jsonl).open("r", encoding="utf-8") as f:
            for idx, line in enumerate(f):
                row = json.loads(line)
                doc_ids.append(str(row["_id"]))
                title = row.get("title", "") or ""
                text = row.get("text", "") or ""
                combined = f"{title} {text}".strip() if title else text
                tokens = preprocessor.tokenize(combined)
                doc_lengths_list.append(len(tokens))
                if not tokens:
                    continue
                for term, tf in Counter(tokens).items():
                    raw_doc_idxs[term].append(idx)
                    raw_tfs[term].append(tf)

        postings: Dict[str, Tuple[np.ndarray, np.ndarray]] = {
            term: (
                np.asarray(raw_doc_idxs[term], dtype=np.int32),
                np.asarray(raw_tfs[term], dtype=np.int32),
            )
            for term in raw_doc_idxs
        }
        return cls(
            doc_ids=doc_ids,
            doc_lengths=np.asarray(doc_lengths_list, dtype=np.int32),
            postings=postings,
        )

    def save(self, path: str | Path) -> None:
        """Persist index to disk cache."""
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "doc_ids": self.doc_ids,
            "doc_lengths": self.doc_lengths,
            "postings": self.postings,
        }
        with target.open("wb") as f:
            pickle.dump(payload, f, protocol=pickle.HIGHEST_PROTOCOL)

    @classmethod
    def load(cls, path: str | Path) -> "InvertedIndex":
        """Load cached index from disk."""
        with Path(path).open("rb") as f:
            payload = pickle.load(f)
        return cls(
            doc_ids=payload["doc_ids"],
            doc_lengths=payload["doc_lengths"],
            postings=payload["postings"],
        )

    def get_postings(self, term: str) -> Tuple[np.ndarray, np.ndarray] | None:
        """Return (doc_indices, tfs) arrays for a term, or None if OOV."""
        return self.postings.get(term)

    def vocab_with_min_df(self, min_df: int = 1) -> List[str]:
        """Return sorted vocabulary terms with document frequency >= min_df."""
        if min_df <= 1:
            return list(self.vocab)
        return [term for term in self.vocab if self.df[term] >= min_df]
