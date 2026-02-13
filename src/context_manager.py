"""
Context Manager for Multi-Tenant RAG System
Manages separate databases for different contexts/services
"""

import logging
from pathlib import Path
from typing import Dict, Optional
import re

from .config import BASE_DIR

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class ContextManager:
    """Manage multiple isolated contexts for different services"""

    def __init__(self):
        """Initialize context manager"""
        self.base_vector_db_dir = BASE_DIR / "vector_db"
        self.base_vector_db_dir.mkdir(exist_ok=True)

        # Store active contexts
        self.contexts: Dict[str, Path] = {}

        # Load existing contexts
        self._load_existing_contexts()

    def _validate_context_name(self, context_name: str) -> bool:
        """
        Validate context name (alphanumeric, underscore, hyphen only)

        Args:
            context_name: Name of the context

        Returns:
            True if valid, False otherwise
        """
        pattern = r'^[a-zA-Z0-9_-]+$'
        return bool(re.match(pattern, context_name))

    def _load_existing_contexts(self):
        """Load existing contexts from filesystem"""
        if self.base_vector_db_dir.exists():
            for context_dir in self.base_vector_db_dir.iterdir():
                if context_dir.is_dir():
                    self.contexts[context_dir.name] = context_dir
                    logger.info(f"Loaded context: {context_dir.name}")

    def create_context(self, context_name: str) -> Path:
        """
        Create a new context (if doesn't exist)

        Args:
            context_name: Name of the context

        Returns:
            Path to context directory
        """
        if not self._validate_context_name(context_name):
            raise ValueError(
                f"Invalid context name: {context_name}. "
                "Use only alphanumeric, underscore, or hyphen."
            )

        context_path = self.base_vector_db_dir / context_name

        if context_name not in self.contexts:
            context_path.mkdir(exist_ok=True)
            self.contexts[context_name] = context_path
            logger.info(f"Created new context: {context_name}")
        else:
            logger.info(f"Context already exists: {context_name}")

        return context_path

    def get_context_path(self, context_name: str) -> Path:
        """
        Get path for a context (create if doesn't exist)

        Args:
            context_name: Name of the context

        Returns:
            Path to context directory
        """
        if context_name not in self.contexts:
            return self.create_context(context_name)

        return self.contexts[context_name]

    def list_contexts(self) -> list:
        """
        List all available contexts

        Returns:
            List of context names
        """
        return list(self.contexts.keys())

    def delete_context(self, context_name: str) -> bool:
        """
        Delete a context and all its data

        Args:
            context_name: Name of the context to delete

        Returns:
            True if deleted, False if not found
        """
        if context_name not in self.contexts:
            logger.warning(f"Context not found: {context_name}")
            return False

        context_path = self.contexts[context_name]

        # Delete all files in context directory
        for file in context_path.glob("*"):
            file.unlink()

        # Delete directory
        context_path.rmdir()

        # Remove from contexts dict
        del self.contexts[context_name]

        logger.info(f"Deleted context: {context_name}")
        return True

    def get_context_stats(self, context_name: str) -> Dict:
        """
        Get statistics for a specific context

        Args:
            context_name: Name of the context

        Returns:
            Dictionary with context stats
        """
        if context_name not in self.contexts:
            return {
                "exists": False,
                "context_name": context_name,
            }

        context_path = self.contexts[context_name]
        index_path = context_path / "faiss_index.bin"
        metadata_path = context_path / "metadata.pkl"

        return {
            "exists": True,
            "context_name": context_name,
            "path": str(context_path),
            "has_index": index_path.exists(),
            "has_metadata": metadata_path.exists(),
        }


# Global context manager instance
context_manager = ContextManager()
