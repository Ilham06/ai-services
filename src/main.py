"""
Main entry point for RAG Chatbot
"""

import sys
import logging
from pathlib import Path

from .rag import RAGChatbot

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
)
logger = logging.getLogger(__name__)


def print_banner():
    """Print chatbot banner"""
    banner = """
===============================================================
           RAG CHATBOT - PDF Question Answering
===============================================================

Powered by:
  - Groq (LLM)
  - HuggingFace Embeddings (all-MiniLM-L6-v2)
  - FAISS (Vector Database)

Commands:
  - Ketik pertanyaan Anda untuk memulai
  - Ketik 'info' untuk melihat informasi koleksi
  - Ketik 'debug on/off' untuk toggle debug mode
  - Ketik 'exit' atau 'quit' untuk keluar

===============================================================
"""
    print(banner)


def print_info(chatbot: RAGChatbot):
    """Print collection information"""
    info = chatbot.get_collection_info()
    print("\n[Informasi Koleksi]")
    print(f"  - Vector Database: {info['vector_db']}")
    print(f"  - Total Chunks: {info['total_chunks']}")
    print(f"  - Index Size: {info['index_size']}")
    print(f"  - Model Embedding: {info['embedding_model']}")
    print(f"  - Model LLM: {info['llm_model']}")
    print()


def main():
    """Main function to run the chatbot"""
    try:
        # Print banner
        print_banner()

        # Initialize chatbot
        logger.info("Initializing RAG Chatbot...")
        chatbot = RAGChatbot()

        # Check if collection has documents
        info = chatbot.get_collection_info()
        if info["total_chunks"] == 0:
            print("[!] WARNING: Tidak ada dokumen dalam database!")
            print("   Silakan jalankan ingestion terlebih dahulu:")
            print("   python -m src.ingest")
            print()
            sys.exit(1)

        logger.info("Chatbot ready!")
        print("[OK] Chatbot siap digunakan!\n")

        # Debug mode flag
        debug_mode = False

        # Main chat loop
        while True:
            try:
                # Get user input
                user_input = input("You: ").strip()

                # Check for empty input
                if not user_input:
                    continue

                # Check for exit commands
                if user_input.lower() in ["exit", "quit", "keluar"]:
                    print("\nTerima kasih! Sampai jumpa!")
                    break

                # Check for info command
                if user_input.lower() == "info":
                    print_info(chatbot)
                    continue

                # Check for debug command
                if user_input.lower().startswith("debug"):
                    if "on" in user_input.lower():
                        debug_mode = True
                        print("[DEBUG] Debug mode enabled\n")
                    elif "off" in user_input.lower():
                        debug_mode = False
                        print("[DEBUG] Debug mode disabled\n")
                    else:
                        print(f"[DEBUG] Debug mode is currently: {'ON' if debug_mode else 'OFF'}\n")
                    continue

                # Get chatbot response
                print("\nBot: ", end="", flush=True)
                response = chatbot.chat(user_input, debug=debug_mode)
                print(response)
                print()

            except KeyboardInterrupt:
                print("\n\nTerima kasih! Sampai jumpa!")
                break
            except Exception as e:
                logger.error(f"Error during chat: {str(e)}")
                print(f"\n[ERROR] {str(e)}\n")

    except Exception as e:
        logger.error(f"Failed to initialize chatbot: {str(e)}")
        print(f"\n[ERROR] {str(e)}")
        print("\nPastikan:")
        print("  1. File .env sudah dibuat dengan GROQ_API_KEY")
        print("  2. Sudah menjalankan ingestion: python -m src.ingest")
        sys.exit(1)


if __name__ == "__main__":
    main()
