"""Okapi BM25 retriever using the exact thesis specification.

Spec:
- IDF(t) = ln((N - n + 0.5) / (n + 0.5) + 1)
- Defaults: k1 = 1.2, b = 0.75 (configurable)
- Single-pass scoring over the inverted index
"""

from __future__ import annotations

import math
from collections import Counter
from typing import Dict, List, Tuple

import numpy as np

from lbm25.index import InvertedIndex
from lbm25.preprocessing import SparsePreprocessor


def compute_bm25_idf(N: int, df: int) -> float:
    """Compute BM25 IDF = ln((N - n + 0.5) / (n + 0.5) + 1)."""
    return math.log((N - df + 0.5) / (df + 0.5) + 1.0)


class BM25Retriever:
    """BM25 retriever supporting single-pass weighted-term scoring."""

    def __init__(
        self,
        index: InvertedIndex,
        preprocessor: SparsePreprocessor,
        k1: float = 1.2,
        b: float = 0.75,
    ) -> None:
        self.index = index
        self.preprocessor = preprocessor
        self.k1 = float(k1)
        self.b = float(b)

        # Precompute IDF per vocabulary term
        self.idf: Dict[str, float] = {
            term: compute_bm25_idf(index.N, df) for term, df in index.df.items()
        }

        # Precompute per-document length normalization factor: k1 * (1 - b + b * dl / avgdl)
        if index.N > 0 and index.avgdl > 0.0:
            self.doc_norm: np.ndarray = self.k1 * (
                1.0 - self.b + self.b * (index.doc_lengths.astype(np.float64) / index.avgdl)
            )
        else:
            self.doc_norm = np.zeros(index.N, dtype=np.float64)

    def score_weighted_terms(
        self,
        term_weights: Dict[str, float],
        top_k: int = 1000,
    ) -> List[Tuple[str, float]]:
        """Score documents in a single pass over the inverted index.

        For each term `t` with weight `w != 0` present in the index:
            score[D] += w * BM25(D, t)
        where BM25(D, t) = IDF(t) * (tf * (k1 + 1)) / (tf + doc_norm[D]).

        Returns up to `top_k` (doc_id, score) pairs with score > 0, sorted by
        (-score, doc_id) for deterministic tie-breaking.
        """
        if self.index.N == 0 or not term_weights:
            return []

        scores = np.zeros(self.index.N, dtype=np.float64)
        k1_plus_1 = self.k1 + 1.0
        any_matched = False

        for term, weight in term_weights.items():
            if weight == 0.0:
                continue
            postings = self.index.get_postings(term)
            if postings is None:
                continue
            doc_idxs, tfs = postings
            idf_val = self.idf[term]
            tf_f = tfs.astype(np.float64)
            term_scores = (weight * idf_val) * (
                (tf_f * k1_plus_1) / (tf_f + self.doc_norm[doc_idxs])
            )
            scores[doc_idxs] += term_scores
            any_matched = True

        if not any_matched:
            return []

        nonzero_idxs = np.flatnonzero(scores > 0.0)
        if len(nonzero_idxs) == 0:
            return []

        k = min(top_k, len(nonzero_idxs))
        nz_scores = scores[nonzero_idxs]

        # Efficient top-k selection when many documents match
        if k < len(nonzero_idxs):
            part_pos = np.argpartition(nz_scores, -k)[-k:]
            cand_idxs = nonzero_idxs[part_pos]
            cand_scores = nz_scores[part_pos]
        else:
            cand_idxs = nonzero_idxs
            cand_scores = nz_scores

        doc_ids = self.index.doc_ids
        results = [
            (doc_ids[int(idx)], float(sc))
            for idx, sc in zip(cand_idxs, cand_scores)
        ]
        results.sort(key=lambda pair: (-pair[1], pair[0]))
        return results[:top_k]

    def search(self, query_text: str, top_k: int = 1000) -> List[Tuple[str, float]]:
        """Retrieve top-k documents for a raw query string using BM25."""
        tokens = self.preprocessor.tokenize(query_text)
        if not tokens:
            return []
        tf_q = Counter(tokens)
        term_weights = {term: float(qf) for term, qf in tf_q.items()}
        return self.score_weighted_terms(term_weights, top_k=top_k)

    def search_batch(
        self,
        queries: Dict[str, str],
        top_k: int = 1000,
    ) -> Dict[str, List[Tuple[str, float]]]:
        """Retrieve top-k documents for a mapping of {query_id: query_text}."""
        return {
            qid: self.search(qtext, top_k=top_k) for qid, qtext in queries.items()
        }
