"""
IndexEngine using FAISS for fast similarity search.
Handles index creation, saving/loading, and querying.
"""

import os
import faiss
import numpy as np
import logging
from typing import List, Tuple, Optional

logging.basicConfig(level=logging.INFO)


class IndexEngine:
    """FAISS index manager for embeddings."""

    def __init__(self, dim: int, index_path: str = "outputs/index.faiss"):
        """Initialize engine. dim: embedding size, index_path: save/load path."""
        self.dim = dim
        self.index_path = index_path
        self.index: Optional[faiss.Index] = None
        self.id_map: dict[int, str] = {}

    def build_index(self, embeddings: np.ndarray, ids: List[str]) -> None:
        """Build FAISS index from embeddings and IDs."""
        if embeddings.shape[1] != self.dim:
            raise ValueError(f"Embedding dim {embeddings.shape[1]} != expected {self.dim}")

        logging.info("Building FAISS index...")
        self.index = faiss.IndexFlatIP(self.dim)  # Inner Product (cosine after normalization)
        faiss.normalize_L2(embeddings)
        self.index.add(embeddings)

        self.id_map = {i: ids[i] for i in range(len(ids))}
        logging.info("Index built with %d vectors.", len(ids))

    def search(self, query_vec: np.ndarray, top_k: int = 5) -> List[Tuple[str, float]]:
        """Return top-k nearest neighbors (id, score) for a query vector."""
        if self.index is None:
            raise RuntimeError("Index not built or loaded.")

        if query_vec.ndim == 1:
            query_vec = query_vec.reshape(1, -1)

        faiss.normalize_L2(query_vec)
        scores, indices = self.index.search(query_vec, top_k)

        results = [(self.id_map.get(idx, str(idx)), float(score))
                   for idx, score in zip(indices[0], scores[0]) if idx != -1]
        return results

    def save(self) -> None:
        """Save index and ID map to disk."""
        if self.index is None:
            raise RuntimeError("No index to save.")

        os.makedirs(os.path.dirname(self.index_path), exist_ok=True)
        faiss.write_index(self.index, self.index_path)
        np.save(self.index_path + ".ids", self.id_map)
        logging.info("Index and ID map saved: %s", self.index_path)

    def load(self) -> None:
        """Load index and ID map from disk."""
        if not os.path.exists(self.index_path):
            raise FileNotFoundError(f"No index file at {self.index_path}")

        self.index = faiss.read_index(self.index_path)
        id_map_path = self.index_path + ".ids.npy"
        if os.path.exists(id_map_path):
            self.id_map = np.load(id_map_path, allow_pickle=True).item()
        else:
            logging.warning("No ID map found; numeric IDs used.")

        logging.info("Index loaded: %s", self.index_path)


if __name__ == "__main__":
    # Demo with random embeddings
    dim = 384
    ids = [f"text_{i}" for i in range(10)]
    embeddings = np.random.rand(10, dim).astype("float32")

    engine = IndexEngine(dim=dim)
    engine.build_index(embeddings, ids)

    query = np.random.rand(dim).astype("float32")
    results = engine.search(query, top_k=3)
    print("Search results:", results)

    engine.save()
    engine.load()
    results = engine.search(query, top_k=3)
    print("Search results after reload:", results)
