"""Sparse baseline retrievers: BM25L, BM25+, BM25F, and BM25+RM3.

All baselines share:
- SparsePreprocessor (lowercase, whitespace/punct tokenization, stopword removal,
  alphanumeric filtering, no stemming)
- Spec IDF: ln((N - n + 0.5) / (n + 0.5) + 1)
"""

from __future__ import annotations

from collections import Counter, defaultdict
from typing import Dict, List, Tuple

import numpy as np

from lbm25.bm25 import BM25Retriever, compute_bm25_idf
from lbm25.index import InvertedIndex
from lbm25.preprocessing import SparsePreprocessor


def _select_top_k(
    scores: np.ndarray,
    doc_ids: List[str],
    top_k: int,
) -> List[Tuple[str, float]]:
    """Return top-k (doc_id, score) pairs with score > 0, sorted by (-score, doc_id)."""
    nonzero_idxs = np.flatnonzero(scores > 0.0)
    if len(nonzero_idxs) == 0:
        return []
    k = min(top_k, len(nonzero_idxs))
    nz_scores = scores[nonzero_idxs]
    if k < len(nonzero_idxs):
        part_pos = np.argpartition(nz_scores, -k)[-k:]
        cand_idxs = nonzero_idxs[part_pos]
        cand_scores = nz_scores[part_pos]
    else:
        cand_idxs = nonzero_idxs
        cand_scores = nz_scores

    results = [
        (doc_ids[int(idx)], float(sc)) for idx, sc in zip(cand_idxs, cand_scores)
    ]
    results.sort(key=lambda pair: (-pair[1], pair[0]))
    return results[:top_k]


class BM25LRetriever:
    """BM25L (Lv & Zhai, 2011) with default delta = 0.5, k1 = 1.2, b = 0.75."""

    def __init__(
        self,
        index: InvertedIndex,
        preprocessor: SparsePreprocessor,
        k1: float = 1.2,
        b: float = 0.75,
        delta: float = 0.5,
    ) -> None:
        self.index = index
        self.preprocessor = preprocessor
        self.k1 = float(k1)
        self.b = float(b)
        self.delta = float(delta)

        self.idf: Dict[str, float] = {
            term: compute_bm25_idf(index.N, df) for term, df in index.df.items()
        }
        if index.N > 0 and index.avgdl > 0.0:
            self.length_norm: np.ndarray = (
                1.0 - self.b + self.b * (index.doc_lengths.astype(np.float64) / index.avgdl)
            )
        else:
            self.length_norm = np.ones(index.N, dtype=np.float64)

    def search(self, query_text: str, top_k: int = 1000) -> List[Tuple[str, float]]:
        tokens = self.preprocessor.tokenize(query_text)
        if not tokens or self.index.N == 0:
            return []

        scores = np.zeros(self.index.N, dtype=np.float64)
        k1_plus_1 = self.k1 + 1.0
        any_matched = False

        for term, qf in Counter(tokens).items():
            postings = self.index.get_postings(term)
            if postings is None:
                continue
            doc_idxs, tfs = postings
            c_td = tfs.astype(np.float64) / self.length_norm[doc_idxs]
            c_shifted = c_td + self.delta
            term_scores = (float(qf) * self.idf[term]) * (
                (k1_plus_1 * c_shifted) / (self.k1 + c_shifted)
            )
            scores[doc_idxs] += term_scores
            any_matched = True

        if not any_matched:
            return []
        return _select_top_k(scores, self.index.doc_ids, top_k)


class BM25PlusRetriever:
    """BM25+ (Lv & Zhai, 2011) with default delta = 1.0, k1 = 1.2, b = 0.75."""

    def __init__(
        self,
        index: InvertedIndex,
        preprocessor: SparsePreprocessor,
        k1: float = 1.2,
        b: float = 0.75,
        delta: float = 1.0,
    ) -> None:
        self.index = index
        self.preprocessor = preprocessor
        self.k1 = float(k1)
        self.b = float(b)
        self.delta = float(delta)

        self.idf: Dict[str, float] = {
            term: compute_bm25_idf(index.N, df) for term, df in index.df.items()
        }
        if index.N > 0 and index.avgdl > 0.0:
            self.doc_norm: np.ndarray = self.k1 * (
                1.0 - self.b + self.b * (index.doc_lengths.astype(np.float64) / index.avgdl)
            )
        else:
            self.doc_norm = np.zeros(index.N, dtype=np.float64)

    def search(self, query_text: str, top_k: int = 1000) -> List[Tuple[str, float]]:
        tokens = self.preprocessor.tokenize(query_text)
        if not tokens or self.index.N == 0:
            return []

        scores = np.zeros(self.index.N, dtype=np.float64)
        k1_plus_1 = self.k1 + 1.0
        any_matched = False

        for term, qf in Counter(tokens).items():
            postings = self.index.get_postings(term)
            if postings is None:
                continue
            doc_idxs, tfs = postings
            tf_f = tfs.astype(np.float64)
            term_scores = (float(qf) * self.idf[term]) * (
                (tf_f * k1_plus_1) / (tf_f + self.doc_norm[doc_idxs]) + self.delta
            )
            scores[doc_idxs] += term_scores
            any_matched = True

        if not any_matched:
            return []
        return _select_top_k(scores, self.index.doc_ids, top_k)


class BM25FRetriever:
    """Fielded BM25F (Robertson et al., 2004) over `title` and `text` fields."""

    def __init__(
        self,
        corpus: Dict[str, Dict[str, str]],
        preprocessor: SparsePreprocessor,
        k1: float = 1.2,
        field_weights: Dict[str, float] | None = None,
        field_b: Dict[str, float] | None = None,
    ) -> None:
        self.preprocessor = preprocessor
        self.k1 = float(k1)
        self.field_weights = (
            {"title": 2.0, "text": 1.0} if field_weights is None else dict(field_weights)
        )
        self.field_b = (
            {"title": 0.75, "text": 0.75} if field_b is None else dict(field_b)
        )

        self.doc_ids: List[str] = list(corpus.keys())
        self.N: int = len(self.doc_ids)

        fields = ("title", "text")
        field_lengths: Dict[str, np.ndarray] = {
            f: np.zeros(self.N, dtype=np.int32) for f in fields
        }
        raw_postings: Dict[str, Dict[str, Tuple[List[int], List[int]]]] = {
            f: defaultdict(lambda: ([], [])) for f in fields
        }
        doc_freq_union: Dict[str, int] = defaultdict(int)

        for idx, doc_id in enumerate(self.doc_ids):
            doc = corpus[doc_id]
            seen_terms: set[str] = set()
            for f in fields:
                toks = preprocessor.tokenize(doc.get(f, "") or "")
                field_lengths[f][idx] = len(toks)
                if not toks:
                    continue
                for term, tf in Counter(toks).items():
                    d_list, tf_list = raw_postings[f][term]
                    d_list.append(idx)
                    tf_list.append(tf)
                    seen_terms.add(term)
            for term in seen_terms:
                doc_freq_union[term] += 1

        self.idf: Dict[str, float] = {
            term: compute_bm25_idf(self.N, df) for term, df in doc_freq_union.items()
        }

        self.field_postings: Dict[str, Dict[str, Tuple[np.ndarray, np.ndarray]]] = {}
        self.field_norm: Dict[str, np.ndarray] = {}
        self.active_fields: List[str] = []

        for f in fields:
            avgdl_f = float(np.mean(field_lengths[f])) if self.N > 0 else 0.0
            if avgdl_f <= 0.0:
                continue
            self.active_fields.append(f)
            b_f = float(self.field_b.get(f, 0.75))
            self.field_norm[f] = (
                1.0 - b_f + b_f * (field_lengths[f].astype(np.float64) / avgdl_f)
            )
            self.field_postings[f] = {
                term: (
                    np.asarray(d_list, dtype=np.int32),
                    np.asarray(tf_list, dtype=np.int32),
                )
                for term, (d_list, tf_list) in raw_postings[f].items()
            }

    def search(self, query_text: str, top_k: int = 1000) -> List[Tuple[str, float]]:
        tokens = self.preprocessor.tokenize(query_text)
        if not tokens or self.N == 0:
            return []

        scores = np.zeros(self.N, dtype=np.float64)
        k1_plus_1 = self.k1 + 1.0
        any_matched = False

        for term, qf in Counter(tokens).items():
            idf_val = self.idf.get(term)
            if idf_val is None:
                continue

            # Combine normalized field term frequencies into pseudo-tf for matching docs
            pseudo_tf: Dict[int, float] = defaultdict(float)
            for f in self.active_fields:
                postings = self.field_postings[f].get(term)
                if postings is None:
                    continue
                doc_idxs, tfs = postings
                w_f = float(self.field_weights.get(f, 1.0))
                norm_tfs = w_f * (tfs.astype(np.float64) / self.field_norm[f][doc_idxs])
                for d_idx, val in zip(doc_idxs.tolist(), norm_tfs.tolist()):
                    pseudo_tf[d_idx] += val

            if not pseudo_tf:
                continue

            d_arr = np.fromiter(pseudo_tf.keys(), dtype=np.int32, count=len(pseudo_tf))
            tf_arr = np.fromiter(pseudo_tf.values(), dtype=np.float64, count=len(pseudo_tf))
            scores[d_arr] += (float(qf) * idf_val) * (
                (tf_arr * k1_plus_1) / (self.k1 + tf_arr)
            )
            any_matched = True

        if not any_matched:
            return []
        return _select_top_k(scores, self.doc_ids, top_k)


class BM25RM3Retriever:
    """BM25 + RM3 pseudo-relevance feedback baseline.

    Spec:
    - 10 feedback docs
    - 10 expansion terms
    - original-query weight 0.5
    """

    def __init__(
        self,
        bm25: BM25Retriever,
        corpus: Dict[str, Dict[str, str]],
        preprocessor: SparsePreprocessor,
        fb_docs: int = 10,
        fb_terms: int = 10,
        orig_weight: float = 0.5,
    ) -> None:
        self.bm25 = bm25
        self.corpus = corpus
        self.preprocessor = preprocessor
        self.fb_docs = int(fb_docs)
        self.fb_terms = int(fb_terms)
        self.orig_weight = float(orig_weight)

    def _doc_tokens(self, doc_id: str) -> List[str]:
        doc = self.corpus[doc_id]
        title = doc.get("title", "") or ""
        text = doc.get("text", "") or ""
        combined = f"{title} {text}".strip() if title else text
        return self.preprocessor.tokenize(combined)

    def search(self, query_text: str, top_k: int = 1000) -> List[Tuple[str, float]]:
        q_tokens = self.preprocessor.tokenize(query_text)
        if not q_tokens:
            return []

        # Pass 1: BM25 to get top fb_docs feedback documents
        first_pass = self.bm25.search(query_text, top_k=self.fb_docs)
        if not first_pass:
            return []

        score_sum = sum(sc for _, sc in first_pass)
        if score_sum <= 0.0:
            return self.bm25.search(query_text, top_k=top_k)

        # Estimate RM1 distribution P(w | R) = sum_{d in fb} P(d|Q) * tf(w, d) / |d|
        rm1_weights: Dict[str, float] = defaultdict(float)
        for doc_id, doc_score in first_pass:
            p_d = doc_score / score_sum
            toks = self._doc_tokens(doc_id)
            dl = len(toks)
            if dl == 0:
                continue
            for term, tf in Counter(toks).items():
                rm1_weights[term] += p_d * (tf / dl)

        if not rm1_weights:
            return self.bm25.search(query_text, top_k=top_k)

        # Keep top fb_terms by RM1 weight and renormalize
        top_fb = sorted(rm1_weights.items(), key=lambda pair: (-pair[1], pair[0]))[
            : self.fb_terms
        ]
        fb_total = sum(w for _, w in top_fb)
        if fb_total <= 0.0:
            return self.bm25.search(query_text, top_k=top_k)

        # Original query MLE distribution P(w | Q)
        q_len = float(len(q_tokens))
        combined_weights: Dict[str, float] = {}
        for term, qf in Counter(q_tokens).items():
            combined_weights[term] = self.orig_weight * (qf / q_len)

        # Interpolate with RM1 expansion terms
        fb_scale = 1.0 - self.orig_weight
        for term, w in top_fb:
            combined_weights[term] = combined_weights.get(term, 0.0) + fb_scale * (
                w / fb_total
            )

        # Pass 2: score over inverted index
        return self.bm25.score_weighted_terms(combined_weights, top_k=top_k)
