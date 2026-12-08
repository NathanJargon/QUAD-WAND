"""BEIR dataset downloading and loading utilities (SciFact, TREC-COVID, MS MARCO)."""

from __future__ import annotations

import csv
import json
import zipfile
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Tuple

import requests
from tqdm import tqdm

BEIR_BASE_URL = (
    "https://public.ukp.informatik.tu-darmstadt.de/thakur/BEIR/datasets/{dataset}.zip"
)

SUPPORTED_DATASETS = ("scifact", "trec-covid", "msmarco")


@dataclass
class BEIRDataset:
    """Container for a BEIR dataset split."""

    name: str
    split: str
    corpus: Dict[str, Dict[str, str]]  # doc_id -> {"title": str, "text": str}
    queries: Dict[str, str]            # query_id -> query_text (filtered to split qrels)
    qrels: Dict[str, Dict[str, int]]   # query_id -> {doc_id: relevance_score}


def download_beir_dataset(dataset: str, data_dir: str | Path = "data") -> Path:
    """Download and extract a BEIR dataset if not already present."""
    if dataset not in SUPPORTED_DATASETS:
        raise ValueError(
            f"Unsupported dataset '{dataset}'. Supported: {SUPPORTED_DATASETS}"
        )

    data_root = Path(data_dir)
    data_root.mkdir(parents=True, exist_ok=True)
    dataset_dir = data_root / dataset

    corpus_file = dataset_dir / "corpus.jsonl"
    queries_file = dataset_dir / "queries.jsonl"
    qrels_dir = dataset_dir / "qrels"
    if corpus_file.exists() and queries_file.exists() and qrels_dir.exists():
        return dataset_dir

    url = BEIR_BASE_URL.format(dataset=dataset)
    zip_path = data_root / f"{dataset}.zip"
    part_path = data_root / f"{dataset}.zip.part"

    if not zip_path.exists():
        print(f"Downloading BEIR '{dataset}' from {url} ...")
        max_attempts = 8
        for attempt in range(1, max_attempts + 1):
            downloaded = part_path.stat().st_size if part_path.exists() else 0
            headers = {"Range": f"bytes={downloaded}-"} if downloaded > 0 else {}
            try:
                response = requests.get(
                    url, headers=headers, stream=True, timeout=(30, 180)
                )
                if downloaded > 0 and response.status_code == 200:
                    # Server ignored Range header; restart from 0
                    downloaded = 0
                elif response.status_code == 416:
                    # Already fully downloaded
                    break
                response.raise_for_status()
                remaining = int(response.headers.get("content-length", 0))
                total_size = downloaded + remaining if remaining > 0 else 0
                mode = "ab" if downloaded > 0 else "wb"
                with part_path.open(mode) as f, tqdm(
                    total=total_size,
                    initial=downloaded,
                    unit="B",
                    unit_scale=True,
                    desc=f"{dataset}.zip",
                ) as pbar:
                    for chunk in response.iter_content(chunk_size=256 * 1024):
                        if chunk:
                            f.write(chunk)
                            pbar.update(len(chunk))
                break
            except (requests.exceptions.RequestException, TimeoutError) as exc:
                if attempt == max_attempts:
                    raise
                print(
                    f"Download interrupted (attempt {attempt}/{max_attempts}): {exc}. Resuming..."
                )
        part_path.replace(zip_path)

    print(f"Extracting {zip_path} to {data_root} ...")
    with zipfile.ZipFile(zip_path, "r") as zf:
        zf.extractall(data_root)

    return dataset_dir


def load_corpus(dataset_dir: Path) -> Dict[str, Dict[str, str]]:
    """Load corpus.jsonl into {doc_id: {'title': ..., 'text': ...}}."""
    corpus: Dict[str, Dict[str, str]] = {}
    corpus_path = dataset_dir / "corpus.jsonl"
    with corpus_path.open("r", encoding="utf-8") as f:
        for line in f:
            row = json.loads(line)
            doc_id = str(row["_id"])
            corpus[doc_id] = {
                "title": row.get("title", "") or "",
                "text": row.get("text", "") or "",
            }
    return corpus


def load_queries(dataset_dir: Path) -> Dict[str, str]:
    """Load queries.jsonl into {query_id: query_text}."""
    queries: Dict[str, str] = {}
    queries_path = dataset_dir / "queries.jsonl"
    with queries_path.open("r", encoding="utf-8") as f:
        for line in f:
            row = json.loads(line)
            queries[str(row["_id"])] = row.get("text", "") or ""
    return queries


def load_qrels(dataset_dir: Path, split: str) -> Dict[str, Dict[str, int]]:
    """Load qrels/{split}.tsv into {query_id: {doc_id: score}}."""
    qrels_path = dataset_dir / "qrels" / f"{split}.tsv"
    if not qrels_path.exists():
        available = [p.stem for p in (dataset_dir / "qrels").glob("*.tsv")]
        raise FileNotFoundError(
            f"Split '{split}' not found at {qrels_path}. Available splits: {available}"
        )

    qrels: Dict[str, Dict[str, int]] = {}
    with qrels_path.open("r", encoding="utf-8") as f:
        reader = csv.reader(f, delimiter="\t")
        header = next(reader, None)
        # Skip header if present (BEIR qrels have header: query-id, corpus-id, score)
        if header and header[0].lower() not in ("query-id", "query_id", "qid"):
            qid, doc_id, score = str(header[0]), str(header[1]), int(header[2])
            qrels.setdefault(qid, {})[doc_id] = score
        for row in reader:
            if len(row) < 3:
                continue
            qid, doc_id, score = str(row[0]), str(row[1]), int(row[2])
            qrels.setdefault(qid, {})[doc_id] = score
    return qrels


def load_beir_split(
    dataset: str,
    split: str = "test",
    data_dir: str | Path = "data",
    corpus: Dict[str, Dict[str, str]] | None = None,
) -> BEIRDataset:
    """Download (if needed) and load a BEIR dataset split.

    Optionally accepts an already-loaded `corpus` to avoid reloading corpus.jsonl
    when loading both train and test splits of the same dataset.
    """
    dataset_dir = download_beir_dataset(dataset, data_dir=data_dir)
    if corpus is None:
        corpus = load_corpus(dataset_dir)
    all_queries = load_queries(dataset_dir)
    qrels = load_qrels(dataset_dir, split=split)

    # Keep only queries present in this split's qrels (with deterministic order)
    split_queries = {
        qid: all_queries[qid] for qid in qrels.keys() if qid in all_queries
    }
    split_qrels = {qid: qrels[qid] for qid in split_queries.keys()}

    return BEIRDataset(
        name=dataset,
        split=split,
        corpus=corpus,
        queries=split_queries,
        qrels=split_qrels,
    )


def load_beir_splits(
    dataset: str,
    splits: Tuple[str, ...] = ("train", "test"),
    data_dir: str | Path = "data",
) -> Dict[str, BEIRDataset]:
    """Load multiple splits of a BEIR dataset sharing one corpus in memory."""
    dataset_dir = download_beir_dataset(dataset, data_dir=data_dir)
    corpus = load_corpus(dataset_dir)
    return {
        sp: load_beir_split(dataset, split=sp, data_dir=data_dir, corpus=corpus)
        for sp in splits
    }
