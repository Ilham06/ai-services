"""
Script to ingest text from various sources
"""

import sys
from pathlib import Path
from src.ingest import PDFIngestor

def print_menu():
    """Print menu options"""
    menu = """
===============================================================
              TEXT INGESTION TOOL
===============================================================

Pilih mode ingestion:
  1. Paste text langsung (copy-paste)
  2. Dari file .txt
  3. Dari folder data/ (auto-detect .txt dan .pdf)
  4. Exit

===============================================================
"""
    print(menu)

def ingest_from_paste():
    """Ingest from pasted text"""
    print("\n[Paste Text Mode]")
    print("Paste text Anda di bawah ini.")
    print("Tekan Ctrl+Z lalu Enter (Windows) atau Ctrl+D (Linux/Mac) untuk selesai:")
    print("-" * 60)

    lines = []
    try:
        while True:
            line = input()
            lines.append(line)
    except EOFError:
        pass

    text = "\n".join(lines)

    if not text.strip():
        print("[!] Text kosong, dibatalkan.")
        return

    source_name = input("\nNama sumber (contoh: artikel_1): ").strip() or "pasted_text"

    ingestor = PDFIngestor()
    ingestor.ingest_text(text, source_name=source_name)

    print(f"\n[OK] Text berhasil di-ingest sebagai '{source_name}'!")

def ingest_from_file():
    """Ingest from text file"""
    print("\n[File Mode]")
    file_path = input("Path ke file .txt: ").strip()

    path = Path(file_path)
    if not path.exists():
        print(f"[!] File tidak ditemukan: {file_path}")
        return

    if not path.suffix == '.txt':
        print("[!] Hanya file .txt yang didukung")
        return

    ingestor = PDFIngestor()
    ingestor.ingest_text_file(path)

    print(f"\n[OK] File '{path.name}' berhasil di-ingest!")

def ingest_from_directory():
    """Ingest all files from data directory"""
    print("\n[Directory Mode]")
    print("Mengambil semua file .pdf dan .txt dari folder 'data/'...")

    ingestor = PDFIngestor()
    ingestor.ingest_directory()

    stats = ingestor.get_stats()
    print(f"\n[OK] Ingestion selesai!")
    print(f"Total chunks: {stats['total_chunks']}")

def main():
    """Main function"""
    while True:
        print_menu()

        try:
            choice = input("Pilih (1-4): ").strip()

            if choice == "1":
                ingest_from_paste()
            elif choice == "2":
                ingest_from_file()
            elif choice == "3":
                ingest_from_directory()
            elif choice == "4":
                print("\nTerima kasih!")
                break
            else:
                print("\n[!] Pilihan tidak valid!")

            input("\nTekan Enter untuk melanjutkan...")
            print("\n" * 2)

        except KeyboardInterrupt:
            print("\n\nTerima kasih!")
            break
        except Exception as e:
            print(f"\n[ERROR] {str(e)}")
            input("\nTekan Enter untuk melanjutkan...")

if __name__ == "__main__":
    main()
