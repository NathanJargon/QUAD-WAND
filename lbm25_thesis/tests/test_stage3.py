"""Unit tests for Stage 3: BM25L, BM25+, BM25F, BM25+RM3, Dense HNSW, and statistics."""

from __future__ import annotations

import math

import numpy as np
import pytest

from lbm25.baselines import (
    BM25FRetriever,
    BM25LRetriever,
    BM25PlusRetriever,
    BM25RM3Retriever,
)
from lbm25.bm25 import BM25Retriever, compute_bm25_idf
from lbm25.dense import DenseHNSWRetriever
from lbm25.index import InvertedIndex
from lbm25.preprocessing import SparsePreprocessor
from lbm25.stats import paired_significance
from lbm25.vocab_embeddings import l2_normalize_rows


def _sample_corpus():
    return {
        "d1": {"title": "Insulin resistance", "text": "diabetes glucose insulin therapy"},
        "d2": {"title": "Oncology review", "text": "cancer tumor chemotherapy"},
        "d3": {"title": "Glucose metabolism", "text": "diabetes insulin hyperglycemia"},
    }


def test_bm25l_and_bm25_plus_formulas() -> None:
    corpus = _sample_corpus()
    prep = SparsePreprocessor()
    index = InvertedIndex.build(corpus, prep)

    bm25l = BM25LRetriever(index, prep, k1=1.2, b=0.75, delta=0.5)
    bm25p = BM25PlusRetriever(index, prep, k1=1.2, b=0.75, delta=1.0)

    res_l = dict(bm25l.search("insulin", top_k=10))
    res_p = dict(bm25p.search("insulin", top_k=10))

    # d1 has insulin tf=2, dl=6; d2 has dl=5; d3 has insulin tf=1, dl=5; avgdl = 16/3
    idf = compute_bm25_idf(3, 2)
    avgdl = (6.0 + 5.0 + 5.0) / 3.0
    norm_d1 = 1.0 - 0.75 + 0.75 * (6.0 / avgdl)
    c_d1 = 2.0 / norm_d1
    expected_l_d1 = idf * ((2.2 * (c_d1 + 0.5)) / (1.2 + c_d1 + 0.5))
    expected_p_d1 = idf * ((2.0 * 2.2) / (2.0 + 1.2 * norm_d1) + 1.0)

    assert res_l["d1"] == pytest.approx(expected_l_d1, rel=1e-10)
    assert res_p["d1"] == pytest.approx(expected_p_d1, rel=1e-10)
    assert "d2" not in res_l
    assert "d2" not in res_p


def test_bm25f_title_boost() -> None:
    corpus = {
        "d_title": {"title": "insulin", "text": "general clinical study report"},
        "d_body": {"title": "general clinical", "text": "insulin study report"},
    }
    prep = SparsePreprocessor()
    bm25f = BM25FRetriever(
        corpus, prep, k1=1.2, field_weights={"title": 2.0, "text": 1.0}
    )
    res = bm25f.search("insulin", top_k=5)
    assert res[0][0] == "d_title"
    assert res[0][1] > res[1][1]


def test_bm25_rm3_expands_from_feedback_docs() -> None:
    corpus = _sample_corpus()
    prep = SparsePreprocessor()
    index = InvertedIndex.build(corpus, prep)
    bm25 = BM25Retriever(index, prep)
    rm3 = BM25RM3Retriever(bm25, corpus, prep, fb_docs=2, fb_terms=5, orig_weight=0.5)

    res = rm3.search("insulin", top_k=10)
    doc_ids = [d for d, _ in res]
    assert "d1" in doc_ids
    assert "d3" in doc_ids


def test_dense_hnsw_retrieves_nearest(tmp_path) -> None:
    class _ToyEncoder:
        def encode(self, texts, batch_size=64, show_progress_bar=False):
            vecs = []
            for t in texts:
                if "insulin" in t.lower():
                    vecs.append([1.0, 0.0, 0.0, 0.0])
                elif "cancer" in t.lower():
                    vecs.append([0.0, 1.0, 0.0, 0.0])
                else:
                    vecs.append([0.7, 0.7, 0.0, 0.0])
            return l2_normalize_rows(np.asarray(vecs, dtype=np.float32))

    corpus = _sample_corpus()
    retriever = DenseHNSWRetriever.build_or_load(
        corpus=corpus,
        encoder=_ToyEncoder(),
        cache_dir=tmp_path,
        dataset_name="toy",
        model_name="toy",
        show_progress_bar=False,
    )
    res = retriever.search("insulin therapy", top_k=3)
    assert res[0][0] in ("d1", "d3")
    assert res[-1][0] == "d2"


def test_paired_significance_and_effect_sizes() -> None:
    a = [0.8, 0.7, 0.9, 0.6, 0.85, 0.75, 0.95, 0.65]
    b = [0.6, 0.6, 0.7, 0.5, 0.70, 0.60, 0.80, 0.55]
    res = paired_significance(a, b, alpha=0.05)

    assert res["wins"] == 8
    assert res["losses"] == 0
    assert res["ties"] == 0
    assert res["t_significant"] is True
    assert res["wilcoxon_significant"] is True
    assert res["cohens_dz"] > 0.0
    assert res["rank_biserial_r"] == pytest.approx(1.0)
