"""Offline vocabulary embedding matrix V and query encoder for LBM25.

Spec:
- Encode every corpus vocabulary term with all-MiniLM-L6-v2, L2-normalize,
  and cache the matrix V.
- For MS MARCO, keep terms with document frequency >= 5 and allow float16.
- Runtime: encode the raw query text once to get vQ.
"""

from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Protocol, Sequence

import numpy as np

from lbm25.preprocessing import stem_token


class TextEncoder(Protocol):
    """Minimal protocol for text encoders (real SentenceTransformer or test mock)."""

    def encode(
        self,
        texts: Sequence[str],
        batch_size: int = 256,
        show_progress_bar: bool = False,
    ) -> np.ndarray:
        """Return L2-normalized 2D float32 array of shape (len(texts), dim)."""
        ...


class SentenceTransformerEncoder:
    """CPU SentenceTransformer wrapper producing L2-normalized embeddings."""

    def __init__(
        self,
        model_name: str = "sentence-transformers/all-MiniLM-L6-v2",
        device: str = "cpu",
    ) -> None:
        from sentence_transformers import SentenceTransformer

        self.model_name = model_name
        self.device = device
        self.model = SentenceTransformer(model_name, device=device)

    def encode(
        self,
        texts: Sequence[str],
        batch_size: int = 256,
        show_progress_bar: bool = False,
    ) -> np.ndarray:
        if not texts:
            return np.zeros((0, 0), dtype=np.float32)
        embs = self.model.encode(
            list(texts),
            batch_size=batch_size,
            show_progress_bar=show_progress_bar,
            convert_to_numpy=True,
            normalize_embeddings=True,
        )
        return np.asarray(embs, dtype=np.float32)


def l2_normalize_rows(matrix: np.ndarray) -> np.ndarray:
    """L2-normalize each row of a 2D array safely (zero rows stay zero)."""
    mat = np.asarray(matrix, dtype=np.float32)
    norms = np.linalg.norm(mat, axis=1, keepdims=True)
    norms = np.where(norms > 0.0, norms, 1.0)
    return mat / norms


class VocabularyMatrix:
    """Cached L2-normalized vocabulary embedding matrix V with fast stem lookup."""

    def __init__(
        self,
        terms: List[str],
        embeddings: np.ndarray,
        model_name: str = "sentence-transformers/all-MiniLM-L6-v2",
    ) -> None:
        if len(terms) != embeddings.shape[0]:
            raise ValueError(
                f"Length mismatch: {len(terms)} terms vs {embeddings.shape[0]} rows"
            )
        self.terms: List[str] = list(terms)
        self.embeddings: np.ndarray = embeddings
        self.model_name: str = model_name

        # Fast O(1) lookup for surface form and Porter stem exclusion at query time
        self.term_to_idx: Dict[str, int] = {
            term: idx for idx, term in enumerate(self.terms)
        }
        stem_map: Dict[str, List[int]] = defaultdict(list)
        for idx, term in enumerate(self.terms):
            stem_map[stem_token(term)].append(idx)
        self.stem_to_indices: Dict[str, List[int]] = dict(stem_map)

    @property
    def dtype(self) -> np.dtype:
        return self.embeddings.dtype

    @property
    def shape(self) -> tuple[int, int]:
        return self.embeddings.shape

    def cosine_similarities(self, v_q: np.ndarray) -> np.ndarray:
        """Compute sim = V @ vQ as float32 vector of shape (|V|,)."""
        vq32 = np.asarray(v_q, dtype=np.float32).reshape(-1)
        if self.embeddings.dtype == np.float16:
            # Chunked float32 matmul avoids allocating a full float32 copy of V
            n = self.embeddings.shape[0]
            sims = np.empty(n, dtype=np.float32)
            chunk_size = 65536
            for start in range(0, n, chunk_size):
                end = min(start + chunk_size, n)
                sims[start:end] = self.embeddings[start:end].astype(np.float32) @ vq32
            return sims
        return self.embeddings @ vq32

    def excluded_indices(self, query_tokens: Sequence[str]) -> List[int]:
        """Return all vocabulary indices matching any query token surface form or stem."""
        excl: set[int] = set()
        for tok in query_tokens:
            low = tok.lower()
            idx = self.term_to_idx.get(low)
            if idx is not None:
                excl.add(idx)
            st = stem_token(low)
            for s_idx in self.stem_to_indices.get(st, ()):
                excl.add(s_idx)
        return sorted(excl)

    def save(self, cache_prefix: Path) -> None:
        """Save embeddings (.npy) and metadata/terms (.json) to disk."""
        cache_prefix.parent.mkdir(parents=True, exist_ok=True)
        np.save(f"{cache_prefix}.npy", self.embeddings)
        meta = {"model_name": self.model_name, "terms": self.terms}
        Path(f"{cache_prefix}.json").write_text(
            json.dumps(meta), encoding="utf-8"
        )

    @classmethod
    def load(cls, cache_prefix: Path) -> "VocabularyMatrix":
        """Load cached VocabularyMatrix from disk."""
        emb_path = Path(f"{cache_prefix}.npy")
        meta_path = Path(f"{cache_prefix}.json")
        embeddings = np.load(emb_path)
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        return cls(
            terms=meta["terms"],
            embeddings=embeddings,
            model_name=meta.get("model_name", "unknown"),
        )

    @classmethod
    def build_or_load(
        cls,
        terms: List[str],
        encoder: TextEncoder,
        cache_dir: str | Path,
        dataset_name: str,
        model_name: str = "sentence-transformers/all-MiniLM-L6-v2",
        min_df: int = 1,
        use_fp16: bool = False,
        batch_size: int = 256,
        show_progress_bar: bool = True,
    ) -> "VocabularyMatrix":
        """Load cached vocabulary matrix V if available, else encode and cache it."""
        model_slug = model_name.replace("/", "_")
        dtype_tag = "fp16" if use_fp16 else "fp32"
        cache_prefix = (
            Path(cache_dir)
            / f"{dataset_name}_vocab_{model_slug}_mindf{min_df}_{dtype_tag}"
        )
        if Path(f"{cache_prefix}.npy").exists() and Path(f"{cache_prefix}.json").exists():
            cached = cls.load(cache_prefix)
            if cached.terms == terms:
                return cached

        embs = encoder.encode(
            terms,
            batch_size=batch_size,
            show_progress_bar=show_progress_bar,
        )
        embs = l2_normalize_rows(embs)
        if use_fp16:
            embs = embs.astype(np.float16)
        vocab_matrix = cls(terms=terms, embeddings=embs, model_name=model_name)
        vocab_matrix.save(cache_prefix)
        return vocab_matrix
