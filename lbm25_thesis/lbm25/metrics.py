"""Information Retrieval evaluation metrics: NDCG@10, Recall@10, Recall@100, MRR.

Uses standard TREC / pytrec_eval definitions:
- NDCG@k: DCG@k = sum_{i=1..k} rel_i / log2(i + 1), normalized by IDCG@k.
  (For binary relevance in {0, 1}, linear gain rel_i equals 2^rel_i - 1.)
- Recall@k: (# relevant docs with rel > 0 in top k) / (total # relevant docs).
- MRR: 1 / rank_of_first_relevant_doc (0 if none retrieved).
"""

from __future__ import annotations

import math
from typing import Dict, List, Sequence, Tuple

import numpy as np


def dcg_at_k(relevances: Sequence[float], k: int) -> float:
    """Compute Discounted Cumulative Gain at cutoff k (linear gain, TREC standard)."""
    dcg = 0.0
    for rank_idx, rel in enumerate(relevances[:k], start=1):
        if rel > 0:
            dcg += float(rel) / math.log2(rank_idx + 1.0)
    return dcg


def ndcg_at_k(
    ranked_doc_ids: Sequence[str],
    qrel: Dict[str, int],
    k: int = 10,
) -> float:
    """Compute NDCG@k for a single query."""
    ideal_rels = sorted((rel for rel in qrel.values() if rel > 0), reverse=True)
    idcg = dcg_at_k(ideal_rels, k)
    if idcg == 0.0:
        return 0.0
    actual_rels = [max(0, qrel.get(doc_id, 0)) for doc_id in ranked_doc_ids[:k]]
    return dcg_at_k(actual_rels, k) / idcg


def recall_at_k(
    ranked_doc_ids: Sequence[str],
    qrel: Dict[str, int],
    k: int,
) -> float:
    """Compute Recall@k for a single query (relevant iff rel > 0)."""
    relevant_docs = {doc_id for doc_id, rel in qrel.items() if rel > 0}
    if not relevant_docs:
        return 0.0
    retrieved_rel = sum(1 for doc_id in ranked_doc_ids[:k] if doc_id in relevant_docs)
    return retrieved_rel / len(relevant_docs)


def reciprocal_rank(
    ranked_doc_ids: Sequence[str],
    qrel: Dict[str, int],
) -> float:
    """Compute Reciprocal Rank (RR) for a single query."""
    relevant_docs = {doc_id for doc_id, rel in qrel.items() if rel > 0}
    if not relevant_docs:
        return 0.0
    for rank, doc_id in enumerate(ranked_doc_ids, start=1):
        if doc_id in relevant_docs:
            return 1.0 / rank
    return 0.0


def evaluate_run(
    run: Dict[str, List[Tuple[str, float]]],
    qrels: Dict[str, Dict[str, int]],
) -> Tuple[Dict[str, float], Dict[str, Dict[str, float]]]:
    """Evaluate a retrieval run against qrels.

    Returns:
        summary: mean metric values across all queries with >= 1 relevant doc
        per_query: {query_id: {"ndcg@10": ..., "recall@10": ..., "recall@100": ..., "mrr": ...}}
    """
    per_query: Dict[str, Dict[str, float]] = {}

    for qid, qrel in qrels.items():
        # Skip queries without any positive relevance judgments (standard TREC behavior)
        if not any(rel > 0 for rel in qrel.values()):
            continue
        ranked = [doc_id for doc_id, _ in run.get(qid, [])]
        per_query[qid] = {
            "ndcg@10": ndcg_at_k(ranked, qrel, k=10),
            "recall@10": recall_at_k(ranked, qrel, k=10),
            "recall@100": recall_at_k(ranked, qrel, k=100),
            "mrr": reciprocal_rank(ranked, qrel),
        }

    metric_names = ("ndcg@10", "recall@10", "recall@100", "mrr")
    if not per_query:
        summary = {m: 0.0 for m in metric_names}
    else:
        summary = {
            m: float(np.mean([scores[m] for scores in per_query.values()]))
            for m in metric_names
        }
    return summary, per_query
