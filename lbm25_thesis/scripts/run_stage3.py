"""Stage 3: Full baseline comparison & statistical evaluation on a BEIR dataset.

Runs each method in an isolated subprocess so reported Memory (MB) reflects
each method's true RSS (model + index + matrices) without cross-method leakage.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import pandas as pd
import psutil

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from lbm25.baselines import (
    BM25FRetriever,
    BM25LRetriever,
    BM25PlusRetriever,
    BM25RM3Retriever,
)
from lbm25.bm25 import BM25Retriever
from lbm25.config import load_config, set_seed
from lbm25.data import (
    download_beir_dataset,
    load_beir_split,
    load_corpus,
    load_qrels,
    load_queries,
)
from lbm25.index import InvertedIndex
from lbm25.lbm25 import LBM25Retriever
from lbm25.metrics import evaluate_run
from lbm25.preprocessing import SparsePreprocessor
from lbm25.stats import paired_significance

ALL_METHODS = [
    "BM25",
    "BM25L",
    "BM25+",
    "BM25F",
    "BM25+RM3",
    "Dense-HNSW",
    "LBM25",
]


def get_rss_mb() -> float:
    process = psutil.Process(os.getpid())
    return process.memory_info().rss / (1024.0 * 1024.0)


def _method_slug(name: str) -> str:
    return name.lower().replace("+", "plus").replace("-", "_")


def _load_frozen_lbm25_params(results_dir: Path, cfg: Dict[str, Any]) -> Tuple[float, int, float]:
    frozen_path = results_dir / "frozen_lbm25_params.json"
    if not frozen_path.exists():
        raise FileNotFoundError(
            f"Frozen LBM25 parameters not found at {frozen_path}. Run Stage 2 first."
        )
    frozen = json.loads(frozen_path.read_text(encoding="utf-8"))
    return (
        float(frozen["tau"]),
        int(frozen["k"]),
        float(frozen.get("lambda", cfg["lbm25"]["lambda_weight"])),
    )


def _load_or_build_index(
    dataset: str,
    dataset_dir: Path,
    cache_dir: Path,
    preprocessor: SparsePreprocessor,
) -> InvertedIndex:
    idx_path = cache_dir / f"{dataset}_inverted_index.pkl"
    if idx_path.exists():
        return InvertedIndex.load(idx_path)
    index = InvertedIndex.build_from_jsonl(dataset_dir / "corpus.jsonl", preprocessor)
    index.save(idx_path)
    return index


def run_worker(dataset: str, split: str, method: str, out_dir: Path) -> None:
    """Execute a single retrieval method in an isolated process and save outputs."""
    cfg = load_config(PROJECT_ROOT / "config.yaml")
    set_seed(cfg["seed"])

    data_dir = PROJECT_ROOT / cfg["paths"]["data_dir"]
    cache_dir = PROJECT_ROOT / cfg["paths"]["cache_dir"]
    results_dir = PROJECT_ROOT / cfg["paths"]["results_dir"]
    out_dir.mkdir(parents=True, exist_ok=True)

    dataset_dir = download_beir_dataset(dataset, data_dir=data_dir)
    all_queries = load_queries(dataset_dir)
    qrels = load_qrels(dataset_dir, split=split)
    split_queries = {qid: all_queries[qid] for qid in qrels.keys() if qid in all_queries}
    split_qrels = {qid: qrels[qid] for qid in split_queries.keys()}

    preprocessor = SparsePreprocessor()
    top_k = int(cfg["evaluation"]["top_k_retrieve"])
    k1 = float(cfg["bm25"]["k1"])
    b = float(cfg["bm25"]["b"])

    t_setup = time.perf_counter()
    if method == "BM25":
        index = _load_or_build_index(dataset, dataset_dir, cache_dir, preprocessor)
        retriever = BM25Retriever(index, preprocessor, k1=k1, b=b)
    elif method == "BM25L":
        index = _load_or_build_index(dataset, dataset_dir, cache_dir, preprocessor)
        retriever = BM25LRetriever(
            index,
            preprocessor,
            k1=cfg["bm25l"]["k1"],
            b=cfg["bm25l"]["b"],
            delta=cfg["bm25l"]["delta"],
        )
    elif method == "BM25+":
        index = _load_or_build_index(dataset, dataset_dir, cache_dir, preprocessor)
        retriever = BM25PlusRetriever(
            index,
            preprocessor,
            k1=cfg["bm25_plus"]["k1"],
            b=cfg["bm25_plus"]["b"],
            delta=cfg["bm25_plus"]["delta"],
        )
    elif method == "BM25F":
        corpus = load_corpus(dataset_dir)
        retriever = BM25FRetriever(
            corpus,
            preprocessor,
            k1=cfg["bm25f"]["k1"],
            field_weights=cfg["bm25f"]["field_weights"],
            field_b=cfg["bm25f"]["field_b"],
        )
    elif method == "BM25+RM3":
        corpus = load_corpus(dataset_dir)
        index = _load_or_build_index(dataset, dataset_dir, cache_dir, preprocessor)
        bm25 = BM25Retriever(index, preprocessor, k1=k1, b=b)
        retriever = BM25RM3Retriever(
            bm25=bm25,
            corpus=corpus,
            preprocessor=preprocessor,
            fb_docs=cfg["rm3"]["fb_docs"],
            fb_terms=cfg["rm3"]["fb_terms"],
            orig_weight=cfg["rm3"]["orig_weight"],
        )
    elif method == "Dense-HNSW":
        from lbm25.dense import DenseHNSWRetriever
        from lbm25.vocab_embeddings import SentenceTransformerEncoder

        corpus = load_corpus(dataset_dir)
        model_name = cfg["dense"]["model_name"]
        encoder = SentenceTransformerEncoder(model_name=model_name, device="cpu")
        retriever = DenseHNSWRetriever.build_or_load(
            corpus=corpus,
            encoder=encoder,
            cache_dir=cache_dir,
            dataset_name=dataset,
            model_name=model_name,
            batch_size=int(cfg["dense"]["batch_size"]),
            m=int(cfg["dense"]["hnsw_m"]),
            ef_construction=int(cfg["dense"]["hnsw_ef_construction"]),
            ef_search=int(cfg["dense"]["hnsw_ef_search"]),
            show_progress_bar=True,
        )
    elif method == "LBM25":
        from lbm25.vocab_embeddings import SentenceTransformerEncoder, VocabularyMatrix

        tau, k, lam = _load_frozen_lbm25_params(results_dir, cfg)
        index = _load_or_build_index(dataset, dataset_dir, cache_dir, preprocessor)
        bm25 = BM25Retriever(index, preprocessor, k1=k1, b=b)
        model_name = cfg["lbm25"]["model_name"]
        encoder = SentenceTransformerEncoder(model_name=model_name, device="cpu")

        min_df = int(cfg["lbm25"]["msmarco_min_df"]) if dataset == "msmarco" else 1
        use_fp16 = bool(cfg["lbm25"]["msmarco_fp16"]) if dataset == "msmarco" else False
        vocab_terms = index.vocab_with_min_df(min_df)
        vocab_matrix = VocabularyMatrix.build_or_load(
            terms=vocab_terms,
            encoder=encoder,
            cache_dir=cache_dir,
            dataset_name=dataset,
            model_name=model_name,
            min_df=min_df,
            use_fp16=use_fp16,
            batch_size=256,
            show_progress_bar=True,
        )
        retriever = LBM25Retriever(
            bm25=bm25,
            vocab_matrix=vocab_matrix,
            encoder=encoder,
            tau=tau,
            k=k,
            lambda_weight=lam,
        )
    else:
        raise ValueError(f"Unknown method: {method}")

    setup_s = time.perf_counter() - t_setup

    run: Dict[str, List[Tuple[str, float]]] = {}
    latencies_ms: List[float] = []
    for qid, qtext in split_queries.items():
        qt0 = time.perf_counter()
        run[qid] = retriever.search(qtext, top_k=top_k)
        latencies_ms.append((time.perf_counter() - qt0) * 1000.0)

    mem_mb = get_rss_mb()
    summary, per_query = evaluate_run(run, split_qrels)
    mean_lat = float(np.mean(latencies_ms)) if latencies_ms else 0.0

    slug = _method_slug(method)
    meta = {
        "dataset": dataset,
        "split": split,
        "method": method,
        "num_queries": len(per_query),
        "ndcg@10": summary["ndcg@10"],
        "recall@10": summary["recall@10"],
        "recall@100": summary["recall@100"],
        "mrr": summary["mrr"],
        "mean_latency_ms": mean_lat,
        "memory_mb": mem_mb,
        "setup_time_s": setup_s,
    }
    (out_dir / f"{slug}_summary.json").write_text(
        json.dumps(meta, indent=2), encoding="utf-8"
    )
    per_q_df = pd.DataFrame.from_dict(per_query, orient="index")
    per_q_df.index.name = "query_id"
    per_q_df.to_csv(out_dir / f"{slug}_per_query.csv")

    print(
        f"[{method:<10}] NDCG@10={summary['ndcg@10']:.4f} | "
        f"Recall@10={summary['recall@10']:.4f} | "
        f"Recall@100={summary['recall@100']:.4f} | "
        f"MRR={summary['mrr']:.4f} | "
        f"Latency={mean_lat:.2f} ms/q | "
        f"Memory={mem_mb:.1f} MB (setup {setup_s:.1f}s)"
    )


def run_orchestrator(dataset: str, split: str, methods: List[str], prefix: str) -> None:
    cfg = load_config(PROJECT_ROOT / "config.yaml")
    data_dir = PROJECT_ROOT / cfg["paths"]["data_dir"]
    results_dir = PROJECT_ROOT / cfg["paths"]["results_dir"]
    results_dir.mkdir(parents=True, exist_ok=True)
    worker_dir = results_dir / f"{prefix}_{dataset}_{split}_runs"
    worker_dir.mkdir(parents=True, exist_ok=True)

    print(f"=== {prefix.upper()}: Evaluating {len(methods)} methods on {dataset} ({split}) ===")

    # Run each method in a clean subprocess for isolated RSS measurement
    for method in methods:
        cmd = [
            sys.executable,
            str(Path(__file__).resolve()),
            "--dataset",
            dataset,
            "--split",
            split,
            "--method",
            method,
            "--worker",
            "--worker_dir",
            str(worker_dir),
        ]
        subprocess.run(cmd, check=True)

    # Aggregate summaries and per-query DataFrames
    summary_rows = []
    per_query_dfs: Dict[str, pd.DataFrame] = {}
    for method in methods:
        slug = _method_slug(method)
        meta = json.loads((worker_dir / f"{slug}_summary.json").read_text(encoding="utf-8"))
        summary_rows.append(meta)
        per_query_dfs[method] = pd.read_csv(
            worker_dir / f"{slug}_per_query.csv", dtype={"query_id": str}
        ).set_index("query_id")

    summary_df = pd.DataFrame(summary_rows)
    summary_path = results_dir / f"{prefix}_{dataset}_summary.csv"
    summary_df.to_csv(summary_path, index=False)

    # Statistical significance & query drift
    alpha = float(cfg["evaluation"]["alpha"])
    metrics = ("ndcg@10", "recall@10", "recall@100", "mrr")

    if "BM25" in per_query_dfs:
        bm25_df = per_query_dfs["BM25"]
        qids = list(bm25_df.index)

        sig_vs_bm25_rows = []
        for method in methods:
            if method == "BM25":
                continue
            m_df = per_query_dfs[method].loc[qids]
            for metric in metrics:
                sig = paired_significance(
                    m_df[metric].to_numpy(),
                    bm25_df[metric].to_numpy(),
                    alpha=alpha,
                )
                sig_vs_bm25_rows.append(
                    {
                        "dataset": dataset,
                        "split": split,
                        "method_a": method,
                        "method_b": "BM25",
                        "metric": metric,
                        **sig,
                    }
                )
        sig_bm25_path = results_dir / f"{prefix}_{dataset}_significance_vs_bm25.csv"
        pd.DataFrame(sig_vs_bm25_rows).to_csv(sig_bm25_path, index=False)

    if "LBM25" in per_query_dfs:
        lbm25_df = per_query_dfs["LBM25"]
        qids = list(lbm25_df.index)

        sig_lbm25_rows = []
        for method in methods:
            if method == "LBM25":
                continue
            b_df = per_query_dfs[method].loc[qids]
            for metric in metrics:
                sig = paired_significance(
                    lbm25_df[metric].to_numpy(),
                    b_df[metric].to_numpy(),
                    alpha=alpha,
                )
                sig_lbm25_rows.append(
                    {
                        "dataset": dataset,
                        "split": split,
                        "method_a": "LBM25",
                        "method_b": method,
                        "metric": metric,
                        **sig,
                    }
                )
        sig_lbm25_path = results_dir / f"{prefix}_{dataset}_lbm25_vs_all_significance.csv"
        pd.DataFrame(sig_lbm25_rows).to_csv(sig_lbm25_path, index=False)

        # Detailed per-query drift table (LBM25 vs BM25) with raw query text
        if "BM25" in per_query_dfs:
            dataset_dir = download_beir_dataset(dataset, data_dir=data_dir)
            all_queries = load_queries(dataset_dir)
            bm25_df = per_query_dfs["BM25"].loc[qids]
            drift_rows = []
            for qid in qids:
                b_val = float(bm25_df.loc[qid, "ndcg@10"])
                l_val = float(lbm25_df.loc[qid, "ndcg@10"])
                diff = l_val - b_val
                if diff > 1e-12:
                    outcome = "win"
                elif diff < -1e-12:
                    outcome = "loss"
                else:
                    outcome = "tie"
                drift_rows.append(
                    {
                        "query_id": qid,
                        "query_text": all_queries.get(qid, ""),
                        "bm25_ndcg@10": b_val,
                        "lbm25_ndcg@10": l_val,
                        "diff_ndcg@10": diff,
                        "outcome": outcome,
                        "bm25_recall@10": float(bm25_df.loc[qid, "recall@10"]),
                        "lbm25_recall@10": float(lbm25_df.loc[qid, "recall@10"]),
                        "bm25_mrr": float(bm25_df.loc[qid, "mrr"]),
                        "lbm25_mrr": float(lbm25_df.loc[qid, "mrr"]),
                    }
                )
            drift_df = pd.DataFrame(drift_rows).sort_values(
                by="diff_ndcg@10", ascending=False
            )
            drift_path = results_dir / f"{prefix}_{dataset}_lbm25_query_drift.csv"
            drift_df.to_csv(drift_path, index=False)

            print("\n--- LBM25 vs BM25 Statistical Summary (NDCG@10) ---")
            lbm_vs_bm = paired_significance(
                lbm25_df["ndcg@10"].to_numpy(),
                bm25_df["ndcg@10"].to_numpy(),
                alpha=alpha,
            )
            print(
                f"mean_diff={lbm_vs_bm['mean_diff']:+.4f} | "
                f"t={lbm_vs_bm['t_stat']:.3f} (p={lbm_vs_bm['t_pvalue']:.4f}, d_z={lbm_vs_bm['cohens_dz']:.3f}) | "
                f"Wilcoxon W={lbm_vs_bm['wilcoxon_stat']:.1f} (p={lbm_vs_bm['wilcoxon_pvalue']:.4f}, r={lbm_vs_bm['rank_biserial_r']:.3f}) | "
                f"wins={lbm_vs_bm['wins']}, losses={lbm_vs_bm['losses']}, ties={lbm_vs_bm['ties']}"
            )

    print(f"\nSaved aggregated CSVs to: {results_dir}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Stage 3 baseline & statistical evaluation.")
    parser.add_argument("--dataset", type=str, default="scifact")
    parser.add_argument("--split", type=str, default="test")
    parser.add_argument("--prefix", type=str, default="stage3")
    parser.add_argument("--methods", nargs="+", default=ALL_METHODS)
    parser.add_argument("--worker", action="store_true")
    parser.add_argument("--method", type=str, default=None)
    parser.add_argument("--worker_dir", type=str, default=None)
    args = parser.parse_args()

    if args.worker:
        if not args.method or not args.worker_dir:
            raise ValueError("--worker requires --method and --worker_dir")
        run_worker(args.dataset, args.split, args.method, Path(args.worker_dir))
    else:
        run_orchestrator(args.dataset, args.split, args.methods, args.prefix)


if __name__ == "__main__":
    main()
