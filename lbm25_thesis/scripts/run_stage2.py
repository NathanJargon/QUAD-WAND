"""Stage 2: LBM25 vocabulary encoding, SciFact train grid search, test eval, and L sensitivity."""

from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
import psutil

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from lbm25.bm25 import BM25Retriever
from lbm25.config import load_config, set_seed
from lbm25.data import load_beir_splits
from lbm25.index import InvertedIndex
from lbm25.lbm25 import LBM25Retriever
from lbm25.metrics import evaluate_run
from lbm25.preprocessing import SparsePreprocessor
from lbm25.vocab_embeddings import SentenceTransformerEncoder, VocabularyMatrix


def get_rss_mb() -> float:
    process = psutil.Process(os.getpid())
    return process.memory_info().rss / (1024.0 * 1024.0)


def main() -> None:
    cfg = load_config(PROJECT_ROOT / "config.yaml")
    set_seed(cfg["seed"])

    data_dir = PROJECT_ROOT / cfg["paths"]["data_dir"]
    cache_dir = PROJECT_ROOT / cfg["paths"]["cache_dir"]
    results_dir = PROJECT_ROOT / cfg["paths"]["results_dir"]
    results_dir.mkdir(parents=True, exist_ok=True)

    print("=== Stage 2: LBM25 on BEIR SciFact ===")
    splits = load_beir_splits("scifact", splits=("train", "test"), data_dir=data_dir)
    train_ds = splits["train"]
    test_ds = splits["test"]

    preprocessor = SparsePreprocessor()
    index = InvertedIndex.build(train_ds.corpus, preprocessor)
    bm25 = BM25Retriever(
        index=index,
        preprocessor=preprocessor,
        k1=cfg["bm25"]["k1"],
        b=cfg["bm25"]["b"],
    )

    model_name = cfg["lbm25"]["model_name"]
    print(f"Loading encoder on CPU: {model_name} ...")
    encoder = SentenceTransformerEncoder(model_name=model_name, device="cpu")

    t0 = time.perf_counter()
    vocab_matrix = VocabularyMatrix.build_or_load(
        terms=index.vocab,
        encoder=encoder,
        cache_dir=cache_dir,
        dataset_name="scifact",
        model_name=model_name,
        min_df=1,
        use_fp16=False,
        batch_size=256,
        show_progress_bar=True,
    )
    print(
        f"Vocabulary matrix V ready in {time.perf_counter() - t0:.2f}s | "
        f"shape={vocab_matrix.shape} | dtype={vocab_matrix.dtype} | "
        f"RSS={get_rss_mb():.1f} MB"
    )

    top_k = cfg["evaluation"]["top_k_retrieve"]
    default_L = float(cfg["lbm25"]["lambda_weight"])
    tau_grid = [float(x) for x in cfg["lbm25"]["tau_grid"]]
    k_grid = [int(x) for x in cfg["lbm25"]["k_grid"]]
    lambda_grid = [float(x) for x in cfg["lbm25"]["lambda_sensitivity"]]

    # ------------------------------------------------------------------
    # 1. Grid Search on SciFact TRAIN split (never tune on test!)
    # ------------------------------------------------------------------
    print("\n--- Grid Search on SciFact TRAIN split (metric: mean NDCG@10) ---")
    lbm25_base = LBM25Retriever(
        bm25=bm25,
        vocab_matrix=vocab_matrix,
        encoder=encoder,
        tau=tau_grid[0],
        k=k_grid[0],
        lambda_weight=default_L,
    )

    # Pre-encode train queries once and pre-extract top max(k) candidates >= min(tau)
    # so all 15 (tau, k) grid points are mathematically identical to full search but fast.
    train_qids = list(train_ds.queries.keys())
    train_texts = [train_ds.queries[qid] for qid in train_qids]
    train_q_embs = encoder.encode(train_texts, batch_size=64, show_progress_bar=False)
    min_tau = min(tau_grid)
    max_k = max(k_grid)

    train_tokens_map: Dict[str, List[str]] = {}
    train_candidates_map: Dict[str, List[Tuple[str, float]]] = {}
    for qid, qtext, v_q in zip(train_qids, train_texts, train_q_embs):
        q_tokens = preprocessor.tokenize(qtext)
        train_tokens_map[qid] = q_tokens
        sims = lbm25_base.compute_masked_similarities(v_q, q_tokens)
        train_candidates_map[qid] = lbm25_base.select_expansion_terms_from_sims(
            sims, tau=min_tau, k=max_k
        )

    grid_rows = []
    best_ndcg = -1.0
    best_tau = tau_grid[0]
    best_k = k_grid[0]

    for tau in tau_grid:
        for k in k_grid:
            run = {}
            exp_counts = []
            for qid in train_qids:
                exps = [
                    (term, sim)
                    for term, sim in train_candidates_map[qid]
                    if sim >= tau
                ][:k]
                exp_counts.append(len(exps))
                run[qid] = lbm25_base.score_from_terms(
                    query_tokens=train_tokens_map[qid],
                    expansions=exps,
                    top_k=top_k,
                    lambda_weight=default_L,
                )
            metrics, _ = evaluate_run(run, train_ds.qrels)
            avg_e = float(np.mean(exp_counts))
            nonempty_rate = float(np.mean([1.0 if c > 0 else 0.0 for c in exp_counts]))
            print(
                f"tau={tau:.1f}, k={k:2d} | "
                f"NDCG@10={metrics['ndcg@10']:.4f} | "
                f"Recall@10={metrics['recall@10']:.4f} | "
                f"Recall@100={metrics['recall@100']:.4f} | "
                f"MRR={metrics['mrr']:.4f} | "
                f"avg|E|={avg_e:.2f} (non-empty={nonempty_rate*100:.1f}%)"
            )
            grid_rows.append(
                {
                    "dataset": "scifact",
                    "split": "train",
                    "tau": tau,
                    "k": k,
                    "lambda": default_L,
                    "ndcg@10": metrics["ndcg@10"],
                    "recall@10": metrics["recall@10"],
                    "recall@100": metrics["recall@100"],
                    "mrr": metrics["mrr"],
                    "avg_expansion_terms": avg_e,
                    "nonempty_expansion_rate": nonempty_rate,
                }
            )
            if metrics["ndcg@10"] > best_ndcg:
                best_ndcg = metrics["ndcg@10"]
                best_tau = tau
                best_k = k

    grid_df = pd.DataFrame(grid_rows).sort_values(
        by=["ndcg@10", "tau", "k"], ascending=[False, True, True]
    )
    grid_path = results_dir / "stage2_scifact_train_grid_search.csv"
    grid_df.to_csv(grid_path, index=False)

    frozen_params = {
        "tau": best_tau,
        "k": best_k,
        "lambda": default_L,
        "tuned_on": "scifact_train",
        "train_ndcg@10": best_ndcg,
    }
    frozen_path = results_dir / "frozen_lbm25_params.json"
    frozen_path.write_text(json.dumps(frozen_params, indent=2), encoding="utf-8")
    print(
        f"\nFrozen hyperparameters from SciFact TRAIN: "
        f"tau={best_tau}, k={best_k}, L={default_L} (Train NDCG@10={best_ndcg:.4f})"
    )

    # ------------------------------------------------------------------
    # 2. Evaluate BM25 vs Frozen LBM25 on SciFact TEST (end-to-end latency)
    # ------------------------------------------------------------------
    print("\n--- Evaluating BM25 vs Frozen LBM25 on SciFact TEST ---")
    bm25_run = {}
    bm25_lat_ms = []
    for qid, qtext in test_ds.queries.items():
        qt0 = time.perf_counter()
        bm25_run[qid] = bm25.search(qtext, top_k=top_k)
        bm25_lat_ms.append((time.perf_counter() - qt0) * 1000.0)
    bm25_metrics, bm25_per_q = evaluate_run(bm25_run, test_ds.qrels)

    lbm25_frozen = LBM25Retriever(
        bm25=bm25,
        vocab_matrix=vocab_matrix,
        encoder=encoder,
        tau=best_tau,
        k=best_k,
        lambda_weight=default_L,
    )
    lbm25_run = {}
    lbm25_lat_ms = []
    test_exp_counts = []
    for qid, qtext in test_ds.queries.items():
        qt0 = time.perf_counter()
        res, exps = lbm25_frozen.search_with_expansions(qtext, top_k=top_k)
        lbm25_lat_ms.append((time.perf_counter() - qt0) * 1000.0)
        lbm25_run[qid] = res
        test_exp_counts.append(len(exps))
    lbm25_metrics, lbm25_per_q = evaluate_run(lbm25_run, test_ds.qrels)
    mem_mb = get_rss_mb()

    print(
        f"[BM25  TEST] NDCG@10={bm25_metrics['ndcg@10']:.4f} | "
        f"Recall@10={bm25_metrics['recall@10']:.4f} | "
        f"Recall@100={bm25_metrics['recall@100']:.4f} | "
        f"MRR={bm25_metrics['mrr']:.4f} | "
        f"Latency={np.mean(bm25_lat_ms):.2f} ms/q"
    )
    print(
        f"[LBM25 TEST] NDCG@10={lbm25_metrics['ndcg@10']:.4f} | "
        f"Recall@10={lbm25_metrics['recall@10']:.4f} | "
        f"Recall@100={lbm25_metrics['recall@100']:.4f} | "
        f"MRR={lbm25_metrics['mrr']:.4f} | "
        f"Latency={np.mean(lbm25_lat_ms):.2f} ms/q | "
        f"Memory={mem_mb:.1f} MB | "
        f"avg|E|={np.mean(test_exp_counts):.2f}"
    )

    # Per-query wins/losses/ties on NDCG@10 against BM25
    per_q_rows = []
    wins = losses = ties = 0
    for qid in bm25_per_q:
        b_ndcg = bm25_per_q[qid]["ndcg@10"]
        l_ndcg = lbm25_per_q[qid]["ndcg@10"]
        diff = l_ndcg - b_ndcg
        if diff > 1e-12:
            outcome = "win"
            wins += 1
        elif diff < -1e-12:
            outcome = "loss"
            losses += 1
        else:
            outcome = "tie"
            ties += 1
        per_q_rows.append(
            {
                "query_id": qid,
                "bm25_ndcg@10": b_ndcg,
                "lbm25_ndcg@10": l_ndcg,
                "diff_ndcg@10": diff,
                "outcome": outcome,
                "bm25_recall@10": bm25_per_q[qid]["recall@10"],
                "lbm25_recall@10": lbm25_per_q[qid]["recall@10"],
                "bm25_recall@100": bm25_per_q[qid]["recall@100"],
                "lbm25_recall@100": lbm25_per_q[qid]["recall@100"],
                "bm25_mrr": bm25_per_q[qid]["mrr"],
                "lbm25_mrr": lbm25_per_q[qid]["mrr"],
            }
        )
    print(f"Per-query NDCG@10 vs BM25: wins={wins}, losses={losses}, ties={ties}")

    pd.DataFrame(per_q_rows).to_csv(
        results_dir / "stage2_scifact_test_per_query.csv", index=False
    )

    test_summary_df = pd.DataFrame(
        [
            {
                "dataset": "scifact",
                "split": "test",
                "method": "BM25",
                "tau": None,
                "k": None,
                "lambda": None,
                "ndcg@10": bm25_metrics["ndcg@10"],
                "recall@10": bm25_metrics["recall@10"],
                "recall@100": bm25_metrics["recall@100"],
                "mrr": bm25_metrics["mrr"],
                "mean_latency_ms": float(np.mean(bm25_lat_ms)),
                "memory_mb": mem_mb,
                "avg_expansion_terms": 0.0,
            },
            {
                "dataset": "scifact",
                "split": "test",
                "method": "LBM25",
                "tau": best_tau,
                "k": best_k,
                "lambda": default_L,
                "ndcg@10": lbm25_metrics["ndcg@10"],
                "recall@10": lbm25_metrics["recall@10"],
                "recall@100": lbm25_metrics["recall@100"],
                "mrr": lbm25_metrics["mrr"],
                "mean_latency_ms": float(np.mean(lbm25_lat_ms)),
                "memory_mb": mem_mb,
                "avg_expansion_terms": float(np.mean(test_exp_counts)),
            },
        ]
    )
    test_summary_df.to_csv(
        results_dir / "stage2_scifact_test_summary.csv", index=False
    )

    # ------------------------------------------------------------------
    # 3. Sensitivity analysis for L in {0.1, 0.2, 0.3, 0.4} at frozen (tau*, k*)
    # ------------------------------------------------------------------
    print(f"\n--- Lambda Sensitivity Analysis on SciFact TEST (tau={best_tau}, k={best_k}) ---")
    sens_rows = []
    # Pre-extract frozen expansions on test queries for clean sensitivity sweep
    test_q_tokens = {}
    test_q_exps = {}
    for qid, qtext in test_ds.queries.items():
        q_tokens, exps = lbm25_frozen.expand_query(qtext)
        test_q_tokens[qid] = q_tokens
        test_q_exps[qid] = exps

    for lam in lambda_grid:
        run = {
            qid: lbm25_frozen.score_from_terms(
                query_tokens=test_q_tokens[qid],
                expansions=test_q_exps[qid],
                top_k=top_k,
                lambda_weight=lam,
            )
            for qid in test_ds.queries
        }
        m, _ = evaluate_run(run, test_ds.qrels)
        print(
            f"L={lam:.1f} | NDCG@10={m['ndcg@10']:.4f} | "
            f"Recall@10={m['recall@10']:.4f} | "
            f"Recall@100={m['recall@100']:.4f} | MRR={m['mrr']:.4f}"
        )
        sens_rows.append(
            {
                "dataset": "scifact",
                "split": "test",
                "tau": best_tau,
                "k": best_k,
                "lambda": lam,
                "ndcg@10": m["ndcg@10"],
                "recall@10": m["recall@10"],
                "recall@100": m["recall@100"],
                "mrr": m["mrr"],
            }
        )

    sens_path = results_dir / "stage2_scifact_lambda_sensitivity.csv"
    pd.DataFrame(sens_rows).to_csv(sens_path, index=False)
    print(f"\nSaved Stage 2 CSVs to: {results_dir}")


if __name__ == "__main__":
    main()
