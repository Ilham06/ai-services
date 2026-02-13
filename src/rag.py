"""
RAG (Retrieval Augmented Generation) logic using FAISS
"""

import logging
import pickle
from typing import List, Dict, Tuple

import faiss
import numpy as np
from groq import Groq

from .config import (
    FAISS_INDEX_PATH,
    FAISS_METADATA_PATH,
    GROQ_API_KEY,
    LLM_MODEL,
    TOP_K_RESULTS,
    SIMILARITY_THRESHOLD,
    SYSTEM_PROMPT,
    DEFAULT_CONTEXT,
    get_context_paths,
)
from .embeddings import EmbeddingModel

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class RAGChatbot:
    """RAG-based chatbot using Groq and FAISS"""

    def __init__(self, context: str = DEFAULT_CONTEXT):
        """
        Initialize the RAG chatbot

        Args:
            context: Context/namespace for this chatbot
        """
        self.context = context

        # Initialize embedding model
        self.embedding_model = EmbeddingModel()

        # Initialize Groq client
        self.groq_client = Groq(api_key=GROQ_API_KEY)

        # Get context-specific paths
        self.index_path, self.metadata_path = get_context_paths(context)

        # Load FAISS index and metadata
        try:
            self.index = faiss.read_index(str(self.index_path))
            with open(self.metadata_path, 'rb') as f:
                self.metadata = pickle.load(f)
            logger.info(f"[{self.context}] Loaded FAISS index with {len(self.metadata)} documents")
        except Exception as e:
            logger.error(f"[{self.context}] Failed to load FAISS index: {str(e)}")
            logger.error("Please run ingestion first: python -m src.ingest")
            raise

    def retrieve_context(self, query: str, top_k: int = TOP_K_RESULTS) -> List[Dict]:
        """
        Retrieve relevant context from FAISS

        Args:
            query: User query
            top_k: Number of top results to retrieve

        Returns:
            List of relevant documents with metadata
        """
        # Generate query embedding
        query_embedding = self.embedding_model.embed_query(query)
        query_embedding_np = np.array([query_embedding], dtype='float32')

        # Search FAISS index
        distances, indices = self.index.search(query_embedding_np, top_k)

        # Prepare results
        results = []
        for distance, idx in zip(distances[0], indices[0]):
            if idx < len(self.metadata):
                # Convert L2 distance to similarity score (lower distance = higher similarity)
                # Normalize: similarity = 1 / (1 + distance)
                similarity = 1 / (1 + distance)

                result = {
                    "text": self.metadata[idx]["text"],
                    "source": self.metadata[idx]["source"],
                    "page": self.metadata[idx]["page"],
                    "similarity": similarity,
                    "distance": float(distance),
                }
                results.append(result)

        return results

    def format_context(self, results: List[Dict]) -> str:
        """
        Format retrieved documents into context string

        Args:
            results: Results from FAISS search

        Returns:
            Formatted context string
        """
        if not results:
            return ""

        context_parts = []
        for result in results:
            # Filter by similarity threshold
            if result["similarity"] >= SIMILARITY_THRESHOLD:
                source = result["source"]
                page = result["page"]
                text = result["text"]
                context_parts.append(f"[Sumber: {source}, Hal: {page}]\n{text}")

        if not context_parts:
            return ""

        return "\n\n---\n\n".join(context_parts)

    def generate_response(self, query: str, context: str) -> str:
        """
        Generate response using Groq LLM

        Args:
            query: User query
            context: Retrieved context

        Returns:
            Generated response
        """
        # Format prompt
        prompt = SYSTEM_PROMPT.format(context=context, question=query)

        # Call Groq API
        try:
            chat_completion = self.groq_client.chat.completions.create(
                messages=[
                    {
                        "role": "user",
                        "content": prompt,
                    }
                ],
                model=LLM_MODEL,
                temperature=0.3,
                max_tokens=1024,
            )

            response = chat_completion.choices[0].message.content
            return response

        except Exception as e:
            logger.error(f"Error calling Groq API: {str(e)}")
            return "Maaf, terjadi kesalahan saat memproses pertanyaan Anda."

    def chat(self, query: str, debug: bool = False) -> str:
        """
        Main chat function

        Args:
            query: User query
            debug: If True, show retrieved chunks

        Returns:
            Chatbot response
        """
        logger.info(f"Query: {query}")

        # Retrieve context
        results = self.retrieve_context(query)

        # Debug: show all retrieved results
        if debug:
            print("\n[DEBUG] Retrieved chunks:")
            for i, r in enumerate(results):
                print(f"\n  Chunk {i+1}:")
                print(f"    Similarity: {r['similarity']:.3f}")
                print(f"    Source: {r['source']}, Page: {r['page']}")
                print(f"    Text: {r['text'][:100]}...")
            print()

        context = self.format_context(results)

        # Check if context is found
        if not context:
            logger.info("No relevant context found")
            if debug:
                print(f"[DEBUG] No chunks passed similarity threshold of {SIMILARITY_THRESHOLD}")
            return "Data tidak ditemukan di dokumen."

        logger.info(f"Retrieved {len([r for r in results if r['similarity'] >= SIMILARITY_THRESHOLD])} relevant chunks")

        # Generate response
        response = self.generate_response(query, context)

        return response

    def get_collection_info(self) -> Dict:
        """
        Get information about the current index

        Returns:
            Dictionary with index information
        """
        return {
            "total_chunks": len(self.metadata),
            "index_size": self.index.ntotal,
            "embedding_model": "all-MiniLM-L6-v2",
            "llm_model": LLM_MODEL,
            "vector_db": "FAISS",
        }
