"""Unit tests for Stage 1: preprocessing, inverted index, BM25, and metrics."""

from __future__ import annotations

import math

import pytest

from lbm25.bm25 import BM25Retriever, compute_bm25_idf
from lbm25.index import InvertedIndex
from lbm25.metrics import evaluate_run, ndcg_at_k, recall_at_k, reciprocal_rank
from lbm25.preprocessing import SparsePreprocessor, stem_token


def test_preprocessor_spec() -> None:
    prep = SparsePreprocessor()
    text = "The COVID-19 vaccine's efficacy (95%) was running & tested in 2021!"
    tokens = prep.tokenize(text)
    # Lowercased, punctuation split, stopwords removed ('the', 'was', 'in'),
    # alphanumeric only, NO stemming ('running' stays 'running', 'tested' stays 'tested')
    assert "the" not in tokens
    assert "was" not in tokens
    assert "in" not in tokens
    assert "covid" in tokens
    assert "19" in tokens
    assert "vaccine" in tokens
    assert "efficacy" in tokens
    assert "95" in tokens
    assert "running" in tokens
    assert "tested" in tokens
    assert "2021" in tokens
    assert all(tok.isalnum() and tok == tok.lower() for tok in tokens)


def test_stem_helper_is_distinct_from_index() -> None:
    assert stem_token("running") == "run"
    assert stem_token("vaccines") == "vaccin"


def test_bm25_idf_exact_formula() -> None:
    N = 100
    df = 10
    expected = math.log((100 - 10 + 0.5) / (10 + 0.5) + 1.0)
    assert compute_bm25_idf(N, df) == pytest.approx(expected, rel=1e-12)


def test_bm25_exact_hand_calculation() -> None:
    corpus = {
        "d1": {"title": "Insulin", "text": "insulin resistance diabetes"},
        "d2": {"title": "", "text": "cancer cell mutation"},
        "d3": {"title": "", "text": "diabetes treatment"},
    }
    prep = SparsePreprocessor()
    index = InvertedIndex.build(corpus, prep)
    bm25 = BM25Retriever(index, prep, k1=1.2, b=0.75)

    assert index.N == 3
    # d1: [insulin, insulin, resistance, diabetes] -> len 4
    # d2: [cancer, cell, mutation] -> len 3
    # d3: [diabetes, treatment] -> len 2
    assert index.avgdl == pytest.approx(3.0)

    results = bm25.search("insulin diabetes", top_k=10)
    result_dict = dict(results)

    # Hand-compute exact BM25 score for d1:
    # insulin: df=1, tf=2; diabetes: df=2, tf=1; dl=4, avgdl=3
    idf_ins = math.log((3 - 1 + 0.5) / (1 + 0.5) + 1.0)
    idf_dia = math.log((3 - 2 + 0.5) / (2 + 0.5) + 1.0)
    norm_d1 = 1.2 * (1.0 - 0.75 + 0.75 * (4.0 / 3.0))
    expected_d1 = (
        idf_ins * (2.0 * 2.2) / (2.0 + norm_d1)
        + idf_dia * (1.0 * 2.2) / (1.0 + norm_d1)
    )
    assert result_dict["d1"] == pytest.approx(expected_d1, rel=1e-10)
    assert results[0][0] == "d1"
    assert results[1][0] == "d3"
    assert "d2" not in result_dict


def test_bm25_empty_or_oov_query() -> None:
    corpus = {"d1": {"title": "", "text": "hello world"}}
    prep = SparsePreprocessor()
    index = InvertedIndex.build(corpus, prep)
    bm25 = BM25Retriever(index, prep)

    assert bm25.search("") == []
    assert bm25.search("the and of") == []
    assert bm25.search("nonexistentterm") == []


def test_metrics_known_values() -> None:
    qrel = {"d1": 1, "d3": 1}
    ranked = ["d2", "d1", "d4", "d3"]

    # First relevant at rank 2 -> RR = 0.5
    assert reciprocal_rank(ranked, qrel) == pytest.approx(0.5)
    # Recall@2 = 1/2, Recall@4 = 2/2
    assert recall_at_k(ranked, qrel, k=2) == pytest.approx(0.5)
    assert recall_at_k(ranked, qrel, k=4) == pytest.approx(1.0)
    # DCG@10 = 1/log2(3) + 1/log2(5); IDCG@10 = 1/log2(2) + 1/log2(3)
    dcg = 1.0 / math.log2(3) + 1.0 / math.log2(5)
    idcg = 1.0 / math.log2(2) + 1.0 / math.log2(3)
    assert ndcg_at_k(ranked, qrel, k=10) == pytest.approx(dcg / idcg)

    summary, per_q = evaluate_run({"q1": [(d, 1.0) for d in ranked]}, {"q1": qrel})
    assert summary["mrr"] == pytest.approx(0.5)
    assert per_q["q1"]["recall@10"] == pytest.approx(1.0)
