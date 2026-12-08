"""Stage 1 verification script: BEIR SciFact data pipeline and BM25 baseline."""

from __future__ import annotations

import os
import sys
import time
from pathlib import Path

import pandas as pd
import psutil

# Ensure package root is on sys.path when invoked as `python scripts/run_stage1.py`
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from lbm25.bm25 import BM25Retriever
from lbm25.config import load_config, set_seed
from lbm25.data import load_beir_splits
from lbm25.index import InvertedIndex
from lbm25.metrics import evaluate_run
from lbm25.preprocessing import SparsePreprocessor


def get_rss_mb() -> float:
    """Return current process resident set size (RSS) in MB."""
    process = psutil.Process(os.getpid())
    return process.memory_info().rss / (1024.0 * 1024.0)


def main() -> None:
    cfg = load_config(PROJECT_ROOT / "config.yaml")
    set_seed(cfg["seed"])

    data_dir = PROJECT_ROOT / cfg["paths"]["data_dir"]
    results_dir = PROJECT_ROOT / cfg["paths"]["results_dir"]
    results_dir.mkdir(parents=True, exist_ok=True)

    print("=== Stage 1: BEIR SciFact Data & BM25 Verification ===")
    splits = load_beir_splits("scifact", splits=("train", "test"), data_dir=data_dir)
    train_ds = splits["train"]
    test_ds = splits["test"]

    print(f"Corpus documents : {len(train_ds.corpus)}")
    print(f"Train queries    : {len(train_ds.queries)}")
    print(f"Test queries     : {len(test_ds.queries)}")

    preprocessor = SparsePreprocessor()
    t0 = time.perf_counter()
    index = InvertedIndex.build(train_ds.corpus, preprocessor)
    build_s = time.perf_counter() - t0
    print(
        f"Index built in {build_s:.2f}s | vocab={len(index.vocab)} | "
        f"avgdl={index.avgdl:.2f} | RSS={get_rss_mb():.1f} MB"
    )

    k1 = cfg["bm25"]["k1"]
    b = cfg["bm25"]["b"]
    top_k = cfg["evaluation"]["top_k_retrieve"]
    bm25 = BM25Retriever(index, preprocessor, k1=k1, b=b)

    summary_rows = []
    for split_name, ds in (("train", train_ds), ("test", test_ds)):
        latencies_ms = []
        run = {}
        for qid, qtext in ds.queries.items():
            qt0 = time.perf_counter()
            run[qid] = bm25.search(qtext, top_k=top_k)
            latencies_ms.append((time.perf_counter() - qt0) * 1000.0)

        metrics, per_query = evaluate_run(run, ds.qrels)
        mean_lat_ms = sum(latencies_ms) / len(latencies_ms)
        mem_mb = get_rss_mb()

        print(
            f"\n[SciFact {split_name.upper()}] "
            f"NDCG@10={metrics['ndcg@10']:.4f} | "
            f"Recall@10={metrics['recall@10']:.4f} | "
            f"Recall@100={metrics['recall@100']:.4f} | "
            f"MRR={metrics['mrr']:.4f} | "
            f"Latency={mean_lat_ms:.2f} ms/query | "
            f"Memory={mem_mb:.1f} MB"
        )

        summary_rows.append(
            {
                "dataset": "scifact",
                "split": split_name,
                "method": "BM25",
                "k1": k1,
                "b": b,
                "num_queries": len(per_query),
                "ndcg@10": metrics["ndcg@10"],
                "recall@10": metrics["recall@10"],
                "recall@100": metrics["recall@100"],
                "mrr": metrics["mrr"],
                "mean_latency_ms": mean_lat_ms,
                "memory_mb": mem_mb,
            }
        )

        per_q_df = pd.DataFrame.from_dict(per_query, orient="index")
        per_q_df.index.name = "query_id"
        per_q_path = results_dir / f"stage1_bm25_scifact_{split_name}_per_query.csv"
        per_q_df.to_csv(per_q_path)

    summary_df = pd.DataFrame(summary_rows)
    summary_path = results_dir / "stage1_bm25_scifact_summary.csv"
    summary_df.to_csv(summary_path, index=False)
    print(f"\nSaved summary CSV to: {summary_path}")


if __name__ == "__main__":
    main()
