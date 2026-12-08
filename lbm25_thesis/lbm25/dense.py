"""Dense retrieval baseline: all-MiniLM-L6-v2 document embeddings + FAISS HNSW index."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List, Tuple

import faiss
import numpy as np

from lbm25.vocab_embeddings import TextEncoder, l2_normalize_rows


class DenseHNSWRetriever:
    """Dense retriever using L2-normalized document embeddings and FAISS HNSW."""

    def __init__(
        self,
        doc_ids: List[str],
        hnsw_index: faiss.IndexHNSWFlat,
        encoder: TextEncoder,
        ef_search: int = 100,
    ) -> None:
        self.doc_ids = doc_ids
        self.hnsw_index = hnsw_index
        self.encoder = encoder
        self.ef_search = int(ef_search)
        self.N = len(doc_ids)

    @classmethod
    def build_or_load(
        cls,
        corpus: Dict[str, Dict[str, str]],
        encoder: TextEncoder,
        cache_dir: str | Path,
        dataset_name: str,
        model_name: str = "sentence-transformers/all-MiniLM-L6-v2",
        batch_size: int = 64,
        m: int = 16,
        ef_construction: int = 200,
        ef_search: int = 100,
        show_progress_bar: bool = True,
    ) -> "DenseHNSWRetriever":
        """Build or load cached document embeddings and FAISS HNSW index."""
        cache_root = Path(cache_dir)
        cache_root.mkdir(parents=True, exist_ok=True)
        model_slug = model_name.replace("/", "_")
        emb_path = cache_root / f"{dataset_name}_doc_embs_{model_slug}.npy"
        ids_path = cache_root / f"{dataset_name}_doc_ids_{model_slug}.json"
        hnsw_path = (
            cache_root / f"{dataset_name}_faiss_hnsw_{model_slug}_m{m}_ef{ef_construction}.index"
        )

        doc_ids = list(corpus.keys())
        if hnsw_path.exists() and ids_path.exists():
            cached_ids = json.loads(ids_path.read_text(encoding="utf-8"))
            if cached_ids == doc_ids:
                index = faiss.read_index(str(hnsw_path))
                index.hnsw.efSearch = ef_search
                return cls(
                    doc_ids=doc_ids,
                    hnsw_index=index,
                    encoder=encoder,
                    ef_search=ef_search,
                )

        doc_embs = None
        if emb_path.exists() and ids_path.exists():
            cached_ids = json.loads(ids_path.read_text(encoding="utf-8"))
            if cached_ids == doc_ids:
                doc_embs = np.load(emb_path)

        if doc_embs is None:
            texts = []
            for doc_id in doc_ids:
                doc = corpus[doc_id]
                title = (doc.get("title") or "").strip()
                text = (doc.get("text") or "").strip()
                texts.append(f"{title} {text}".strip() if title else text)
            doc_embs = encoder.encode(
                texts,
                batch_size=batch_size,
                show_progress_bar=show_progress_bar,
            )
            doc_embs = np.ascontiguousarray(
                l2_normalize_rows(doc_embs), dtype=np.float32
            )
            np.save(emb_path, doc_embs)
            ids_path.write_text(json.dumps(doc_ids), encoding="utf-8")

        doc_embs = np.ascontiguousarray(doc_embs, dtype=np.float32)
        _, dim = doc_embs.shape
        # Inner product on L2-normalized vectors equals exact cosine similarity
        index = faiss.IndexHNSWFlat(dim, m, faiss.METRIC_INNER_PRODUCT)
        index.hnsw.efConstruction = ef_construction
        index.add(doc_embs)
        faiss.write_index(index, str(hnsw_path))

        index.hnsw.efSearch = ef_search
        return cls(
            doc_ids=doc_ids,
            hnsw_index=index,
            encoder=encoder,
            ef_search=ef_search,
        )

    def search(self, query_text: str, top_k: int = 1000) -> List[Tuple[str, float]]:
        if not query_text.strip() or self.N == 0:
            return []
        k = min(top_k, self.N)
        self.hnsw_index.hnsw.efSearch = max(self.ef_search, k)

        v_q = self.encoder.encode([query_text], batch_size=1, show_progress_bar=False)
        v_q = np.ascontiguousarray(l2_normalize_rows(v_q), dtype=np.float32)
        sims, labels = self.hnsw_index.search(v_q, k)

        results = [
            (self.doc_ids[int(idx)], float(sim))
            for idx, sim in zip(labels[0], sims[0])
            if int(idx) >= 0
        ]
        results.sort(key=lambda pair: (-pair[1], pair[0]))
        return results
