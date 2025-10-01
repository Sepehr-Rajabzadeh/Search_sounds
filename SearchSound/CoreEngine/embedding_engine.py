import os
import logging
from typing import List, Optional, Union
import numpy as np
import pandas as pd
from sentence_transformers import SentenceTransformer


class EmbeddingEngine:
    """Generate text embeddings using SentenceTransformers."""

    def __init__(self, model_name: str = "sentence-transformers/all-MiniLM-L6-v2", device: Optional[str] = None):
        """Initialize embedding model. device: 'cpu', 'cuda', or None."""
        self.model_name = model_name
        self.device = device
        self.model = self._load_model()
        logging.info(f"Embedding model loaded: {model_name} (device={self.device})")

    def _load_model(self) -> SentenceTransformer:
        """Load SentenceTransformer model."""
        try:
            return SentenceTransformer(self.model_name, device=self.device or "cpu")
        except Exception as e:
            logging.error(f"Failed to load model {self.model_name}: {e}")
            raise

    def encode_texts(self, texts: List[str], batch_size: int = 32, normalize: bool = True) -> np.ndarray:
        """Encode texts to embeddings. Returns np.ndarray."""
        if not texts:
            logging.warning("Empty text list passed.")
            return np.array([])

        embeddings = self.model.encode(
            texts,
            batch_size=batch_size,
            normalize_embeddings=normalize,
            show_progress_bar=False,
        )
        return np.array(embeddings)

    def encode_dataframe(
        self,
        df: pd.DataFrame,
        text_col: str = "text",
        embed_col: str = "embedding",
        batch_size: int = 32,
        normalize: bool = True,
    ) -> pd.DataFrame:
        """Add embeddings column to DataFrame."""
        if text_col not in df.columns:
            raise ValueError(f"Missing column: {text_col}")

        texts = df[text_col].astype(str).tolist()
        embeddings = self.encode_texts(texts, batch_size=batch_size, normalize=normalize)
        df[embed_col] = [emb.tolist() for emb in embeddings]
        return df

    def save_embeddings(self, embeddings: Union[np.ndarray, List[List[float]]], path: str) -> None:
        """Save embeddings to .npy file."""
        os.makedirs(os.path.dirname(path), exist_ok=True)
        np.save(path, np.array(embeddings))
        logging.info(f"Embeddings saved: {path}")

    def load_embeddings(self, path: str) -> np.ndarray:
        """Load embeddings from .npy file."""
        if not os.path.exists(path):
            raise FileNotFoundError(f"File not found: {path}")

        embeddings = np.load(path, allow_pickle=True)
        logging.info(f"Embeddings loaded: {path}")
        return embeddings


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)

    # Example usage
    engine = EmbeddingEngine()
    sample_texts = ["Hello world", "Embedding engine test", "AI is the future"]

    emb = engine.encode_texts(sample_texts)
    print("Embeddings shape:", emb.shape)

    df = pd.DataFrame({"text": sample_texts})
    df = engine.encode_dataframe(df)
    print(df.head())

    engine.save_embeddings(emb, "outputs/embeddings.npy")
    loaded = engine.load_embeddings("outputs/embeddings.npy")
    print("Loaded embeddings shape:", loaded.shape)
