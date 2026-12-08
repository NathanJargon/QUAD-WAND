"""Stage 4: Evaluate frozen LBM25 and baselines on TREC-COVID and MS MARCO.

Uses the hyperparameters (tau*, k*) frozen on SciFact TRAIN (never retuned on test).
For MS MARCO, automatically applies min_df >= 5 and float16 for matrix V per spec.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.run_stage3 import ALL_METHODS, run_orchestrator

DEFAULT_SPLITS = {
    "trec-covid": "test",
    "msmarco": "dev",  # BEIR standard evaluation split for MS MARCO (6,980 queries)
}

SPARSE_AND_LBM25_METHODS = [
    "BM25",
    "BM25L",
    "BM25+",
    "BM25F",
    "BM25+RM3",
    "LBM25",
]


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Stage 4 evaluation on larger BEIR datasets (TREC-COVID, MS MARCO)."
    )
    parser.add_argument(
        "--dataset",
        type=str,
        required=True,
        choices=("trec-covid", "msmarco"),
        help="Target BEIR dataset.",
    )
    parser.add_argument(
        "--split",
        type=str,
        default=None,
        help="Qrels split (defaults to 'test' for trec-covid, 'dev' for msmarco).",
    )
    parser.add_argument(
        "--methods",
        nargs="+",
        default=None,
        help="Methods to run. Defaults to all 7 methods when --include-dense is set, else sparse + LBM25.",
    )
    parser.add_argument(
        "--include-dense",
        action="store_true",
        help="Include Dense-HNSW (warning: encoding 171k TREC-COVID or 8.8M MS MARCO docs on CPU is slow).",
    )
    args = parser.parse_args()

    split = args.split or DEFAULT_SPLITS[args.dataset]
    if args.methods is not None:
        methods = args.methods
    elif args.include_dense:
        methods = list(ALL_METHODS)
    else:
        methods = list(SPARSE_AND_LBM25_METHODS)

    run_orchestrator(
        dataset=args.dataset,
        split=split,
        methods=methods,
        prefix="stage4",
    )


if __name__ == "__main__":
    main()
