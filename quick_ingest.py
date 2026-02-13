"""
Quick text ingestion via command line
Usage:
  python quick_ingest.py "Your long text here..." --name "article_1"
  python quick_ingest.py --file path/to/file.txt
"""

import argparse
from pathlib import Path
from src.ingest import PDFIngestor

def main():
    parser = argparse.ArgumentParser(description='Quick text ingestion tool')
    parser.add_argument('text', nargs='?', help='Text to ingest (use quotes for long text)')
    parser.add_argument('--name', '-n', default='quick_text', help='Source name for the text')
    parser.add_argument('--file', '-f', help='Path to text file')
    parser.add_argument('--clear', action='store_true', help='Clear database before ingesting')

    args = parser.parse_args()

    ingestor = PDFIngestor()

    # Clear database if requested
    if args.clear:
        confirm = input("Clear database? (yes/no): ")
        if confirm.lower() == 'yes':
            ingestor.clear_index()
            print("[OK] Database cleared!")

    # Ingest from file
    if args.file:
        file_path = Path(args.file)
        if not file_path.exists():
            print(f"[ERROR] File not found: {args.file}")
            return

        ingestor.ingest_text_file(file_path)
        print(f"[OK] File '{file_path.name}' ingested successfully!")

    # Ingest from text argument
    elif args.text:
        ingestor.ingest_text(args.text, source_name=args.name)
        print(f"[OK] Text ingested as '{args.name}'!")

    else:
        print("[ERROR] Please provide text or --file argument")
        parser.print_help()
        return

    # Show stats
    stats = ingestor.get_stats()
    print(f"\nTotal chunks in database: {stats['total_chunks']}")

if __name__ == "__main__":
    main()
