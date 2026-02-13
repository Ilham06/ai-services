"""
PDF ingestion and processing module using FAISS
"""

import os
import logging
import pickle
from pathlib import Path
from typing import List, Dict

import faiss
import numpy as np
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.document_loaders import PyPDFLoader

from .config import (
    DATA_DIR,
    FAISS_INDEX_PATH,
    FAISS_METADATA_PATH,
    CHUNK_SIZE,
    CHUNK_OVERLAP,
    DEFAULT_CONTEXT,
    get_context_paths,
)
from .embeddings import EmbeddingModel

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class PDFIngestor:
    """Handle PDF document ingestion to FAISS"""

    def __init__(self, context: str = DEFAULT_CONTEXT):
        """
        Initialize the PDF ingestor

        Args:
            context: Context/namespace for this ingestor
        """
        self.context = context
        self.embedding_model = EmbeddingModel()
        self.text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=CHUNK_SIZE,
            chunk_overlap=CHUNK_OVERLAP,
            length_function=len,
        )

        # Get context-specific paths
        self.index_path, self.metadata_path = get_context_paths(context)

        # Initialize or load FAISS index
        self.index = None
        self.metadata = []
        self.embedding_dim = 384  # Dimension for all-MiniLM-L6-v2

        self._load_or_create_index()

        logger.info(f"[{self.context}] FAISS index initialized with {len(self.metadata)} documents")

    def _load_or_create_index(self):
        """Load existing FAISS index or create new one"""
        if self.index_path.exists() and self.metadata_path.exists():
            # Load existing index
            try:
                self.index = faiss.read_index(str(self.index_path))
                with open(self.metadata_path, 'rb') as f:
                    self.metadata = pickle.load(f)
                logger.info(f"[{self.context}] Loaded existing FAISS index")
            except Exception as e:
                logger.warning(f"[{self.context}] Error loading index: {e}. Creating new index.")
                self._create_new_index()
        else:
            self._create_new_index()

    def _create_new_index(self):
        """Create a new FAISS index"""
        # Using L2 distance (can also use IndexFlatIP for inner product)
        self.index = faiss.IndexFlatL2(self.embedding_dim)
        self.metadata = []
        logger.info("Created new FAISS index")

    def _save_index(self):
        """Save FAISS index and metadata to disk"""
        faiss.write_index(self.index, str(self.index_path))
        with open(self.metadata_path, 'wb') as f:
            pickle.dump(self.metadata, f)
        logger.info(f"[{self.context}] FAISS index saved to disk")

    def load_pdf(self, pdf_path: Path) -> List:
        """
        Load and extract text from PDF file

        Args:
            pdf_path: Path to PDF file

        Returns:
            List of extracted text chunks
        """
        logger.info(f"Loading PDF: {pdf_path.name}")

        loader = PyPDFLoader(str(pdf_path))
        pages = loader.load()

        # Split documents into chunks
        chunks = self.text_splitter.split_documents(pages)

        logger.info(f"PDF split into {len(chunks)} chunks")

        return chunks

    def ingest_pdf(self, pdf_path: Path) -> None:
        """
        Ingest a single PDF file into FAISS

        Args:
            pdf_path: Path to PDF file
        """
        # Load and chunk PDF
        chunks = self.load_pdf(pdf_path)

        if not chunks:
            logger.warning(f"No content extracted from {pdf_path.name}")
            return

        # Prepare data
        documents = [chunk.page_content for chunk in chunks]

        # Generate embeddings
        logger.info("Generating embeddings...")
        embeddings = self.embedding_model.embed_documents(documents)
        embeddings_np = np.array(embeddings, dtype='float32')

        # Add to FAISS index
        self.index.add(embeddings_np)

        # Store metadata
        for i, chunk in enumerate(chunks):
            metadata = {
                "text": chunk.page_content,
                "source": pdf_path.name,
                "page": chunk.metadata.get("page", 0),
                "chunk_id": len(self.metadata) + i,
            }
            self.metadata.append(metadata)

        # Save to disk
        self._save_index()

        logger.info(f"Successfully ingested {pdf_path.name} ({len(chunks)} chunks)")

    def ingest_text(self, text: str, source_name: str = "direct_input") -> None:
        """
        Ingest raw text directly

        Args:
            text: Raw text content
            source_name: Name of the source for metadata
        """
        logger.info(f"Ingesting text from: {source_name}")

        # Split text into chunks
        chunks = self.text_splitter.split_text(text)

        if not chunks:
            logger.warning(f"No content to ingest from {source_name}")
            return

        logger.info(f"Text split into {len(chunks)} chunks")

        # Generate embeddings
        logger.info("Generating embeddings...")
        embeddings = self.embedding_model.embed_documents(chunks)
        embeddings_np = np.array(embeddings, dtype='float32')

        # Add to FAISS index
        self.index.add(embeddings_np)

        # Store metadata
        for i, chunk_text in enumerate(chunks):
            metadata = {
                "text": chunk_text,
                "source": source_name,
                "page": 0,  # Not applicable for text
                "chunk_id": len(self.metadata) + i,
            }
            self.metadata.append(metadata)

        # Save to disk
        self._save_index()

        logger.info(f"Successfully ingested text from {source_name} ({len(chunks)} chunks)")

    def ingest_text_file(self, text_file_path: Path) -> None:
        """
        Ingest a text file

        Args:
            text_file_path: Path to text file
        """
        logger.info(f"Loading text file: {text_file_path.name}")

        with open(text_file_path, 'r', encoding='utf-8') as f:
            text = f.read()

        self.ingest_text(text, source_name=text_file_path.name)

    def ingest_directory(self, directory: Path = DATA_DIR) -> None:
        """
        Ingest all PDF and TXT files from a directory

        Args:
            directory: Directory containing files
        """
        pdf_files = list(directory.glob("*.pdf"))
        txt_files = list(directory.glob("*.txt"))

        total_files = len(pdf_files) + len(txt_files)

        if total_files == 0:
            logger.warning(f"No PDF or TXT files found in {directory}")
            return

        logger.info(f"Found {len(pdf_files)} PDF file(s) and {len(txt_files)} TXT file(s)")

        # Ingest PDFs
        for pdf_file in pdf_files:
            try:
                self.ingest_pdf(pdf_file)
            except Exception as e:
                logger.error(f"Error ingesting {pdf_file.name}: {str(e)}")

        # Ingest TXT files
        for txt_file in txt_files:
            try:
                self.ingest_text_file(txt_file)
            except Exception as e:
                logger.error(f"Error ingesting {txt_file.name}: {str(e)}")

        logger.info("Ingestion complete!")

    def clear_index(self) -> None:
        """Clear all documents from the index"""
        self._create_new_index()
        self._save_index()
        logger.info("Index cleared")

    def get_stats(self) -> Dict:
        """
        Get statistics about the index

        Returns:
            Dictionary with index statistics
        """
        return {
            "total_chunks": len(self.metadata),
            "index_size": self.index.ntotal if self.index else 0,
            "embedding_dimension": self.embedding_dim,
        }


def main():
    """Main function to run ingestion"""
    ingestor = PDFIngestor()

    # Show current stats
    stats = ingestor.get_stats()
    logger.info(f"Current index stats: {stats}")

    # Ingest PDFs from data directory
    ingestor.ingest_directory()

    # Show updated stats
    stats = ingestor.get_stats()
    logger.info(f"Updated index stats: {stats}")


if __name__ == "__main__":
    main()
