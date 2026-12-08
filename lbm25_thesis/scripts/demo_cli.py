"""Interactive / CLI demo showing query, LBM25 expansion terms, and BM25 vs LBM25 top-10."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from lbm25.bm25 import BM25Retriever
from lbm25.config import load_config, set_seed
from lbm25.data import load_beir_split
from lbm25.index import InvertedIndex
from lbm25.lbm25 import LBM25Retriever
from lbm25.preprocessing import SparsePreprocessor
from lbm25.vocab_embeddings import SentenceTransformerEncoder, VocabularyMatrix


def _snippet(corpus: dict, doc_id: str, width: int = 38) -> str:
    doc = corpus.get(doc_id, {})
    title = (doc.get("title") or "").strip()
    text = (doc.get("text") or "").strip()
    label = title if title else text
    label = " ".join(label.split())
    if len(label) > width:
        return label[: width - 3] + "..."
    return label


def main() -> None:
    parser = argparse.ArgumentParser(
        description="LBM25 vs BM25 side-by-side command-line demo on BEIR SciFact."
    )
    parser.add_argument(
        "--query",
        type=str,
        default=None,
        help="Raw query string. If omitted, uses a sample SciFact test query.",
    )
    parser.add_argument("--tau", type=float, default=None, help="Override tau threshold.")
    parser.add_argument("--k", type=int, default=None, help="Override max expansion terms k.")
    parser.add_argument("--lambda_weight", type=float, default=None, help="Override L weight.")
    parser.add_argument("--dataset", type=str, default="scifact", help="BEIR dataset name.")
    args = parser.parse_args()

    cfg = load_config(PROJECT_ROOT / "config.yaml")
    set_seed(cfg["seed"])

    data_dir = PROJECT_ROOT / cfg["paths"]["data_dir"]
    cache_dir = PROJECT_ROOT / cfg["paths"]["cache_dir"]
    results_dir = PROJECT_ROOT / cfg["paths"]["results_dir"]

    # Load frozen hyperparameters if available
    frozen_path = results_dir / "frozen_lbm25_params.json"
    tau = 0.4
    k = 5
    lam = float(cfg["lbm25"]["lambda_weight"])
    if frozen_path.exists():
        frozen = json.loads(frozen_path.read_text(encoding="utf-8"))
        tau = float(frozen["tau"])
        k = int(frozen["k"])
        lam = float(frozen.get("lambda", lam))
    if args.tau is not None:
        tau = args.tau
    if args.k is not None:
        k = args.k
    if args.lambda_weight is not None:
        lam = args.lambda_weight

    ds = load_beir_split(args.dataset, split="test", data_dir=data_dir)
    preprocessor = SparsePreprocessor()
    index = InvertedIndex.build(ds.corpus, preprocessor)
    bm25 = BM25Retriever(
        index=index,
        preprocessor=preprocessor,
        k1=cfg["bm25"]["k1"],
        b=cfg["bm25"]["b"],
    )
    model_name = cfg["lbm25"]["model_name"]
    encoder = SentenceTransformerEncoder(model_name=model_name, device="cpu")

    min_df = cfg["lbm25"]["msmarco_min_df"] if args.dataset == "msmarco" else 1
    use_fp16 = bool(cfg["lbm25"]["msmarco_fp16"]) if args.dataset == "msmarco" else False
    vocab_terms = index.vocab_with_min_df(min_df)
    vocab_matrix = VocabularyMatrix.build_or_load(
        terms=vocab_terms,
        encoder=encoder,
        cache_dir=cache_dir,
        dataset_name=args.dataset,
        model_name=model_name,
        min_df=min_df,
        use_fp16=use_fp16,
        show_progress_bar=False,
    )
    lbm25 = LBM25Retriever(
        bm25=bm25,
        vocab_matrix=vocab_matrix,
        encoder=encoder,
        tau=tau,
        k=k,
        lambda_weight=lam,
    )

    query = args.query
    if query is None:
        # Use first test query as default demonstration
        first_qid = next(iter(ds.queries))
        query = ds.queries[first_qid]

    q_tokens = preprocessor.tokenize(query)
    bm25_top10 = bm25.search(query, top_k=10)
    lbm25_top10, expansions = lbm25.search_with_expansions(query, top_k=10)

    print("=" * 116)
    print(f"QUERY     : {query}")
    print(f"TOKENS    : {q_tokens}")
    print(f"PARAMS    : tau={tau}, k={k}, L={lam} (effective L={0.0 if not expansions else lam})")
    if expansions:
        exp_str = ", ".join(f"{term} ({sim:.4f})" for term, sim in expansions)
    else:
        exp_str = "(none — fell back to plain BM25)"
    print(f"EXPANSION : {exp_str}")
    print("=" * 116)
    print(
        f"{'Rank':<5} | {'BM25 DocID':<12} {'Score':>7} {'Title/Snippet':<38} | "
        f"{'LBM25 DocID':<12} {'Score':>7} {'Title/Snippet':<38}"
    )
    print("-" * 116)
    for rank in range(1, 11):
        b_item = bm25_top10[rank - 1] if rank <= len(bm25_top10) else ("-", 0.0)
        l_item = lbm25_top10[rank - 1] if rank <= len(lbm25_top10) else ("-", 0.0)
        b_snip = _snippet(ds.corpus, b_item[0]) if b_item[0] != "-" else ""
        l_snip = _snippet(ds.corpus, l_item[0]) if l_item[0] != "-" else ""
        print(
            f"{rank:<5} | {b_item[0]:<12} {b_item[1]:>7.3f} {b_snip:<38} | "
            f"{l_item[0]:<12} {l_item[1]:>7.3f} {l_snip:<38}"
        )
    print("=" * 116)


if __name__ == "__main__":
    main()
