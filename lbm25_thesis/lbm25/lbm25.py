"""LBM25: Lightweight Semantic Query Expansion for BM25 Retrieval.

Spec:
- Runtime: encode raw query text once to get L2-normalized vQ.
- Exclude terms matching a query token's surface form or stem.
- sim = V @ vQ. Keep at most top k terms with sim >= tau (set E).
- Score(D) = (1 - L) * BM25(D, Q) + L * (1 / |E|) * sum_{e in E} cos(vQ, v_e) * BM25(D, e)
- Default L = 0.3. If E is empty, L = 0, so the result equals plain BM25.
- Score in a single pass over the inverted index.
"""

from __future__ import annotations

from collections import Counter
from typing import Dict, List, Sequence, Tuple

import numpy as np

from lbm25.bm25 import BM25Retriever
from lbm25.vocab_embeddings import TextEncoder, VocabularyMatrix, l2_normalize_rows


class LBM25Retriever:
    """LBM25 semantic query expansion retriever built on top of BM25Retriever."""

    def __init__(
        self,
        bm25: BM25Retriever,
        vocab_matrix: VocabularyMatrix,
        encoder: TextEncoder,
        tau: float = 0.4,
        k: int = 5,
        lambda_weight: float = 0.3,
    ) -> None:
        self.bm25 = bm25
        self.vocab_matrix = vocab_matrix
        self.encoder = encoder
        self.tau = float(tau)
        self.k = int(k)
        self.lambda_weight = float(lambda_weight)

    def encode_query(self, raw_query: str) -> np.ndarray:
        """Encode a single raw query string once into an L2-normalized vector vQ."""
        v_q = self.encoder.encode([raw_query], batch_size=1, show_progress_bar=False)
        return l2_normalize_rows(v_q)[0]

    def select_expansion_terms_from_sims(
        self,
        sims: np.ndarray,
        tau: float | None = None,
        k: int | None = None,
    ) -> List[Tuple[str, float]]:
        """Select up to top-k expansion terms with sim >= tau from masked similarities."""
        eff_tau = self.tau if tau is None else float(tau)
        eff_k = self.k if k is None else int(k)
        if eff_k <= 0 or sims.size == 0:
            return []

        valid_idxs = np.flatnonzero(sims >= eff_tau)
        if valid_idxs.size == 0:
            return []

        valid_sims = sims[valid_idxs]
        if eff_k < valid_idxs.size:
            part_pos = np.argpartition(valid_sims, -eff_k)[-eff_k:]
            cand_idxs = valid_idxs[part_pos]
            cand_sims = valid_sims[part_pos]
        else:
            cand_idxs = valid_idxs
            cand_sims = valid_sims

        terms = self.vocab_matrix.terms
        candidates = [
            (terms[int(idx)], float(sc)) for idx, sc in zip(cand_idxs, cand_sims)
        ]
        candidates.sort(key=lambda pair: (-pair[1], pair[0]))
        return candidates[:eff_k]

    def compute_masked_similarities(
        self,
        v_q: np.ndarray,
        query_tokens: Sequence[str],
    ) -> np.ndarray:
        """Compute sim = V @ vQ and mask out query surface forms and stems."""
        sims = self.vocab_matrix.cosine_similarities(v_q).copy()
        excl_idxs = self.vocab_matrix.excluded_indices(query_tokens)
        if excl_idxs:
            sims[excl_idxs] = -np.inf
        return sims

    def expand_query(
        self,
        raw_query: str,
        tau: float | None = None,
        k: int | None = None,
    ) -> Tuple[List[str], List[Tuple[str, float]]]:
        """Tokenize query, encode raw query once, and return (query_tokens, E)."""
        query_tokens = self.bm25.preprocessor.tokenize(raw_query)
        if not raw_query.strip():
            return query_tokens, []
        v_q = self.encode_query(raw_query)
        sims = self.compute_masked_similarities(v_q, query_tokens)
        expansions = self.select_expansion_terms_from_sims(sims, tau=tau, k=k)
        return query_tokens, expansions

    def score_from_terms(
        self,
        query_tokens: Sequence[str],
        expansions: Sequence[Tuple[str, float]],
        top_k: int = 1000,
        lambda_weight: float | None = None,
    ) -> List[Tuple[str, float]]:
        """Single-pass inverted-index scoring combining Q and E.

        Score(D) = (1 - L) * BM25(D, Q) + L * (1 / |E|) * sum_{e in E} cos(vQ, ve) * BM25(D, e)
        If E is empty, L = 0 so the result equals plain BM25.
        """
        eff_lambda = self.lambda_weight if lambda_weight is None else float(lambda_weight)
        if not expansions or eff_lambda == 0.0:
            eff_lambda = 0.0

        q_tf = Counter(query_tokens)
        if eff_lambda == 0.0:
            weights: Dict[str, float] = {
                term: float(qf) for term, qf in q_tf.items()
            }
        else:
            q_scale = 1.0 - eff_lambda
            e_scale = eff_lambda / float(len(expansions))
            weights = {term: q_scale * float(qf) for term, qf in q_tf.items()}
            for e_term, sim_val in expansions:
                # e_term is guaranteed disjoint from q_tf due to surface/stem exclusion
                weights[e_term] = weights.get(e_term, 0.0) + e_scale * float(sim_val)

        return self.bm25.score_weighted_terms(weights, top_k=top_k)

    def search_with_expansions(
        self,
        raw_query: str,
        top_k: int = 1000,
        tau: float | None = None,
        k: int | None = None,
        lambda_weight: float | None = None,
    ) -> Tuple[List[Tuple[str, float]], List[Tuple[str, float]]]:
        """Run full LBM25 retrieval and return (results, expansion_terms)."""
        if not raw_query.strip():
            return [], []
        query_tokens, expansions = self.expand_query(raw_query, tau=tau, k=k)
        results = self.score_from_terms(
            query_tokens=query_tokens,
            expansions=expansions,
            top_k=top_k,
            lambda_weight=lambda_weight,
        )
        return results, expansions

    def search(
        self,
        raw_query: str,
        top_k: int = 1000,
        tau: float | None = None,
        k: int | None = None,
        lambda_weight: float | None = None,
    ) -> List[Tuple[str, float]]:
        """Run full LBM25 retrieval and return top-k (doc_id, score) pairs."""
        results, _ = self.search_with_expansions(
            raw_query=raw_query,
            top_k=top_k,
            tau=tau,
            k=k,
            lambda_weight=lambda_weight,
        )
        return results
