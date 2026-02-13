"""
Embedding model handler using HuggingFace sentence-transformers
"""

from sentence_transformers import SentenceTransformer
from typing import List
import logging

from .config import EMBEDDING_MODEL

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class EmbeddingModel:
    """Wrapper class for sentence transformer embedding model"""

    def __init__(self, model_name: str = EMBEDDING_MODEL):
        """
        Initialize embedding model

        Args:
            model_name: Name of the sentence transformer model
        """
        logger.info(f"Loading embedding model: {model_name}")
        self.model = SentenceTransformer(model_name)
        logger.info("Embedding model loaded successfully")

    def embed_documents(self, texts: List[str]) -> List[List[float]]:
        """
        Generate embeddings for multiple documents

        Args:
            texts: List of text documents

        Returns:
            List of embeddings (vectors)
        """
        embeddings = self.model.encode(texts, show_progress_bar=True)
        return embeddings.tolist()

    def embed_query(self, text: str) -> List[float]:
        """
        Generate embedding for a single query

        Args:
            text: Query text

        Returns:
            Embedding vector
        """
        embedding = self.model.encode(text)
        return embedding.tolist()

    def __call__(self, texts: List[str]) -> List[List[float]]:
        """
        Make the class callable for compatibility with ChromaDB

        Args:
            texts: List of text documents

        Returns:
            List of embeddings
        """
        return self.embed_documents(texts)
