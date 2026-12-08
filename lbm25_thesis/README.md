# LBM25: A Lightweight Semantic Query Expansion Approach for Enhancing BM25 Retrieval Accuracy

CPU-only Python research prototype for the thesis **LBM25**, evaluated on BEIR **SciFact**, **TREC-COVID**, and **MS MARCO**.

## Architecture

- `config.yaml` — Central configuration (fixed seed, BM25/BM25L/BM25+/BM25F/RM3/Dense/LBM25 hyperparameters, tuning grids, paths).
- `requirements.txt` — Python dependencies (CPU-only PyTorch, `sentence-transformers`, `faiss-cpu`, `numpy`, `scipy`, `pandas`, `nltk`, `psutil`, `pytest`).
- `lbm25/` — Core library:
  - `config.py` — YAML config loader and deterministic seed setup.
  - `preprocessing.py` — Shared sparse preprocessor (lowercase, whitespace/punctuation tokenization, English stopword removal, alphanumeric filtering, no stemming in index) + Porter stemmer helper for LBM25 query-stem exclusion.
  - `data.py` — BEIR dataset downloader and loader (`scifact`, `trec-covid`, `msmarco`).
  - `index.py` — Compact NumPy-backed inverted index with streaming JSONL build and disk caching.
  - `bm25.py` — Okapi BM25 (`IDF = ln((N - n + 0.5)/(n + 0.5) + 1)`, `k1=1.2`, `b=0.75`, single-pass scoring).
  - `vocab_embeddings.py` — Offline `all-MiniLM-L6-v2` vocabulary matrix `V` (L2-normalized, cached, supports `min_df >= 5` and `float16` for MS MARCO).
  - `lbm25.py` — LBM25 single-pass semantic query expansion retriever with query surface/stem exclusion and empty-$E$ fallback to plain BM25.
  - `baselines.py` — `BM25L` ($\delta=0.5$), `BM25+` ($\delta=1.0$), `BM25F` (`title` + `text`), `BM25+RM3` (`10` feedback docs, `10` terms, `0.5` original weight).
  - `dense.py` — `all-MiniLM-L6-v2` document embeddings + FAISS HNSW index.
  - `metrics.py` — `NDCG@10`, `Recall@10`, `Recall@100`, `MRR`.
  - `stats.py` — Paired t-test (Cohen's $d_z$), Wilcoxon signed-rank test (rank-biserial $r$), and per-query drift (wins/losses/ties vs BM25).
- `scripts/`:
  - `run_stage1.py` — Stage 1: BEIR SciFact data & BM25 verification.
  - `run_stage2.py` — Stage 2: LBM25 vocabulary encoding, SciFact train grid search, frozen test eval, and $\lambda$ sensitivity analysis.
  - `run_stage3.py` — Stage 3: Full 7-method SciFact comparison in isolated processes + significance & drift CSVs.
  - `run_stage4.py` — Stage 4: Frozen LBM25 and baselines on TREC-COVID and MS MARCO.
  - `demo_cli.py` — Side-by-side CLI demo showing query, expansion terms with cosine similarities, and BM25 vs LBM25 top-10.
- `tests/` — Unit tests (`test_stage1.py`, `test_stage2.py`, `test_stage3.py`, `test_stage4.py`).
- `results/` — Generated CSV outputs (never hardcoded).

## Commands

```powershell
cd c:\Nash\Projects\BM26\lbm25_thesis

# Run all unit tests
.venv\Scripts\pytest -v

# Stage 1: SciFact data + BM25
.venv\Scripts\python scripts\run_stage1.py

# Stage 2: LBM25 train grid search + frozen test eval + lambda sensitivity
.venv\Scripts\python scripts\run_stage2.py

# CLI Demo (BM25 vs LBM25 top-10 side-by-side)
.venv\Scripts\python scripts\demo_cli.py --query "0-dimensional biomaterials show inductive properties."

# Stage 3: All 7 methods + significance tests + query drift on SciFact
.venv\Scripts\python scripts\run_stage3.py --dataset scifact --split test

# Stage 4: TREC-COVID (add --include-dense to also run Dense-HNSW on CPU)
.venv\Scripts\python scripts\run_stage4.py --dataset trec-covid

# Stage 4: MS MARCO (uses min_df >= 5 and float16 for V; add --include-dense if running Dense-HNSW)
.venv\Scripts\python scripts\run_stage4.py --dataset msmarco --split dev
```
