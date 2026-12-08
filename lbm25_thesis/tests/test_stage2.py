"""Unit tests for Stage 2 (LBM25).

Covers all required specification tests:
1. Empty E equals BM25 (exact scores and ranking).
2. L = 0 equals BM25 ranking (and exact scores).
3. Query stems (and surface forms) never appear in E.
Plus exact formula verification for non-empty E.
"""

from __future__ import annotations

from typing import Dict, Sequence

import numpy as np
import pytest

from lbm25.bm25 import BM25Retriever
from lbm25.index import InvertedIndex
from lbm25.lbm25 import LBM25Retriever
from lbm25.preprocessing import SparsePreprocessor, stem_token
from lbm25.vocab_embeddings import VocabularyMatrix, l2_normalize_rows


class MockEncoder:
    """Deterministic unit-vector encoder for fast, offline unit tests."""

    def __init__(self, vectors: Dict[str, Sequence[float]], dim: int = 4) -> None:
        self.vectors = {
            k: np.asarray(v, dtype=np.float32) for k, v in vectors.items()
        }
        self.dim = dim

    def encode(
        self,
        texts: Sequence[str],
        batch_size: int = 256,
        show_progress_bar: bool = False,
    ) -> np.ndarray:
        rows = []
        for t in texts:
            vec = self.vectors.get(t, np.zeros(self.dim, dtype=np.float32))
            rows.append(vec)
        return l2_normalize_rows(np.vstack(rows))


def _build_fixture():
    corpus = {
        "d1": {"title": "Diabetes", "text": "insulin resistance diabetes glucose"},
        "d2": {"title": "Metabolism", "text": "glucose hyperglycemia pancreas"},
        "d3": {"title": "Vaccines", "text": "vaccine vaccines vaccinated immunization"},
        "d4": {"title": "Oncology", "text": "cancer tumor chemotherapy"},
    }
    prep = SparsePreprocessor()
    index = InvertedIndex.build(corpus, prep)
    bm25 = BM25Retriever(index, prep, k1=1.2, b=0.75)

    # Construct orthogonal/controlled 4D embeddings
    vec_map = {
        "insulin": [1.0, 0.0, 0.0, 0.0],
        "diabetes": [0.9, 0.4, 0.0, 0.0],
        "resistance": [0.2, 0.1, 0.9, 0.0],
        "glucose": [0.85, 0.5, 0.0, 0.0],
        "hyperglycemia": [0.8, 0.6, 0.0, 0.0],
        "pancreas": [0.7, 0.7, 0.0, 0.0],
        "metabolism": [0.5, 0.5, 0.0, 0.0],
        "vaccine": [0.0, 0.0, 1.0, 0.0],
        "vaccines": [0.0, 0.0, 1.0, 0.0],
        "vaccinated": [0.0, 0.0, 1.0, 0.0],
        "immunization": [0.0, 0.0, 0.95, 0.3],
        "cancer": [0.0, 0.0, 0.0, 1.0],
        "tumor": [0.0, 0.0, 0.0, 0.9],
        "chemotherapy": [0.0, 0.0, 0.0, 0.8],
        "oncology": [0.0, 0.0, 0.0, 0.7],
        # Raw queries
        "insulin diabetes": [1.0, 0.0, 0.0, 0.0],
        "vaccine efficacy": [0.0, 0.0, 1.0, 0.0],
    }
    encoder = MockEncoder(vec_map, dim=4)
    embs = encoder.encode(index.vocab)
    vocab_matrix = VocabularyMatrix(terms=index.vocab, embeddings=embs, model_name="mock")
    return bm25, vocab_matrix, encoder


def test_empty_E_equals_bm25() -> None:
    """When tau is high enough that E is empty, LBM25 must equal plain BM25."""
    bm25, vocab_matrix, encoder = _build_fixture()
    lbm25 = LBM25Retriever(
        bm25=bm25,
        vocab_matrix=vocab_matrix,
        encoder=encoder,
        tau=0.9999,  # No non-query term reaches 0.9999
        k=5,
        lambda_weight=0.3,
    )

    query = "insulin diabetes"
    bm25_res = bm25.search(query, top_k=10)
    lbm25_res, expansions = lbm25.search_with_expansions(query, top_k=10)

    assert expansions == []
    assert [d for d, _ in lbm25_res] == [d for d, _ in bm25_res]
    for (_, s_lbm), (_, s_bm) in zip(lbm25_res, bm25_res):
        assert s_lbm == pytest.approx(s_bm, rel=1e-12)


def test_lambda_zero_equals_bm25_ranking() -> None:
    """When L = 0, LBM25 must produce the exact same ranking and scores as BM25."""
    bm25, vocab_matrix, encoder = _build_fixture()
    lbm25 = LBM25Retriever(
        bm25=bm25,
        vocab_matrix=vocab_matrix,
        encoder=encoder,
        tau=0.2,
        k=5,
        lambda_weight=0.0,
    )

    query = "insulin diabetes"
    bm25_res = bm25.search(query, top_k=10)
    lbm25_res, expansions = lbm25.search_with_expansions(query, top_k=10)

    # Expansions were found, yet L=0 must yield exact BM25 ranking & scores
    assert len(expansions) > 0
    assert [d for d, _ in lbm25_res] == [d for d, _ in bm25_res]
    for (_, s_lbm), (_, s_bm) in zip(lbm25_res, bm25_res):
        assert s_lbm == pytest.approx(s_bm, rel=1e-12)


def test_query_stems_never_appear_in_E() -> None:
    """Neither query surface forms nor any terms sharing a query stem may appear in E."""
    bm25, vocab_matrix, encoder = _build_fixture()
    lbm25 = LBM25Retriever(
        bm25=bm25,
        vocab_matrix=vocab_matrix,
        encoder=encoder,
        tau=0.1,
        k=10,
        lambda_weight=0.3,
    )

    query = "vaccine efficacy"
    q_tokens, expansions = lbm25.expand_query(query)
    q_surface = set(q_tokens)
    q_stems = {stem_token(t) for t in q_tokens}

    exp_terms = [term for term, _ in expansions]
    # 'vaccines' and 'vaccinated' both have cosine similarity 1.0 with the query
    # and share Porter stem 'vaccin' with 'vaccine', so all must be excluded.
    assert "vaccine" not in exp_terms
    assert "vaccines" not in exp_terms
    assert "vaccinated" not in exp_terms
    # 'immunization' has cosine similarity ~0.95 and a different stem, so it should be kept.
    assert "immunization" in exp_terms

    for term in exp_terms:
        assert term not in q_surface
        assert stem_token(term) not in q_stems


def test_lbm25_exact_score_formula() -> None:
    """Verify single-pass LBM25 matches the explicit spec formula term by term."""
    bm25, vocab_matrix, encoder = _build_fixture()
    L = 0.3
    lbm25 = LBM25Retriever(
        bm25=bm25,
        vocab_matrix=vocab_matrix,
        encoder=encoder,
        tau=0.5,
        k=2,
        lambda_weight=L,
    )

    query = "insulin diabetes"
    lbm25_res, expansions = lbm25.search_with_expansions(query, top_k=10)
    assert len(expansions) == 2

    # Compute explicit reference: (1-L)*BM25(D,Q) + L*(1/|E|)*sum_{e in E} sim*BM25(D,e)
    bm25_q = dict(bm25.search(query, top_k=10))
    bm25_e_maps = {e: dict(bm25.score_weighted_terms({e: 1.0}, top_k=10)) for e, _ in expansions}

    lbm25_map = dict(lbm25_res)
    for doc_id, score in lbm25_map.items():
        expected = (1.0 - L) * bm25_q.get(doc_id, 0.0)
        exp_sum = sum(
            sim * bm25_e_maps[e].get(doc_id, 0.0) for e, sim in expansions
        )
        expected += L * (exp_sum / len(expansions))
        assert score == pytest.approx(expected, rel=1e-10)
