"""
Configuration file for RAG Chatbot
"""

import os
from pathlib import Path
from dotenv import load_dotenv

# Load environment variables
load_dotenv()

# Project paths
BASE_DIR = Path(__file__).parent.parent
DATA_DIR = BASE_DIR / "data"
VECTOR_DB_DIR = BASE_DIR / "vector_db"

# Create directories if they don't exist
DATA_DIR.mkdir(exist_ok=True)
VECTOR_DB_DIR.mkdir(exist_ok=True)

# API Configuration
GROQ_API_KEY = os.getenv("GROQ_API_KEY")
if not GROQ_API_KEY:
    raise ValueError("GROQ_API_KEY tidak ditemukan di environment variables")

# Model Configuration
LLM_MODEL = "llama-3.1-8b-instant"  # Updated to active model
EMBEDDING_MODEL = "all-MiniLM-L6-v2"

# FAISS Configuration (Default context)
DEFAULT_CONTEXT = "default"
FAISS_INDEX_PATH = VECTOR_DB_DIR / "faiss_index.bin"
FAISS_METADATA_PATH = VECTOR_DB_DIR / "metadata.pkl"

# Multi-Context Configuration
def get_context_paths(context_name: str = DEFAULT_CONTEXT):
    """
    Get FAISS paths for a specific context

    Args:
        context_name: Name of the context

    Returns:
        Tuple of (index_path, metadata_path)
    """
    context_dir = VECTOR_DB_DIR / context_name
    context_dir.mkdir(exist_ok=True, parents=True)

    return (
        context_dir / "faiss_index.bin",
        context_dir / "metadata.pkl"
    )

# Text Splitter Configuration
CHUNK_SIZE = 1000
CHUNK_OVERLAP = 200

# RAG Configuration
TOP_K_RESULTS = 5
SIMILARITY_THRESHOLD = 0.3  # Lowered for better recall with L2 distance

# Prompt Template
SYSTEM_PROMPT = """Anda adalah asisten yang membantu menjawab pertanyaan berdasarkan dokumen yang diberikan.

ATURAN PENTING:
1. Jawab HANYA berdasarkan konteks dokumen yang diberikan
2. Jika informasi tidak ada dalam konteks, jawab: "Data tidak ditemukan di dokumen."
3. Jangan membuat informasi atau asumsi di luar konteks
4. Berikan jawaban yang jelas dan ringkas
5. Gunakan bahasa Indonesia

Konteks dari dokumen:
{context}

Pertanyaan: {question}

Jawaban:"""
