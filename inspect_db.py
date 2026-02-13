"""
Script to inspect FAISS database contents
"""

import pickle
from pathlib import Path

# Load metadata
VECTOR_DB_DIR = Path("vector_db")
METADATA_PATH = VECTOR_DB_DIR / "metadata.pkl"

if METADATA_PATH.exists():
    with open(METADATA_PATH, 'rb') as f:
        metadata = pickle.load(f)

    print(f"Total chunks: {len(metadata)}\n")
    print("=" * 80)

    for i, meta in enumerate(metadata):
        print(f"\nChunk {i+1}:")
        print(f"  Source: {meta['source']}")
        print(f"  Page: {meta['page']}")
        print(f"  Text: {meta['text']}")
        print("-" * 80)
else:
    print("Metadata file not found!")
