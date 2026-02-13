# 🤖 AI Chatbot RAG (Retrieval Augmented Generation)

Chatbot berbasis RAG yang menjawab pertanyaan berdasarkan dokumen PDF dan text menggunakan Groq API, HuggingFace Embeddings, dan FAISS.

## 📋 Fitur

- ✅ Question Answering berbasis dokumen **PDF** dan **Text**
- ✅ Retrieval Augmented Generation (RAG)
- ✅ Vector search menggunakan **FAISS** (compatible Python 3.14)
- ✅ Embedding dengan HuggingFace sentence-transformers
- ✅ LLM menggunakan Groq API (llama-3.1-8b-instant)
- ✅ Chunking otomatis dengan RecursiveCharacterTextSplitter
- ✅ **Support multiple data sources**: PDF, TXT, direct text input
- ✅ **Debug mode** untuk troubleshooting
- ✅ Clean code dengan modular architecture

## 🏗️ Struktur Project

```
ai-chatbot/
├── data/                   # Folder untuk file PDF
├── chroma_db/              # Database ChromaDB (auto-generated)
├── src/
│   ├── __init__.py
│   ├── config.py           # Konfigurasi dan constants
│   ├── embeddings.py       # Embedding model handler
│   ├── ingest.py           # PDF ingestion & processing
│   ├── rag.py              # RAG logic
│   └── main.py             # Entry point chatbot
├── requirements.txt        # Python dependencies
├── .env                    # Environment variables (buat sendiri)
├── .env.example            # Template environment variables
└── README.md               # Dokumentasi
```

## 🚀 Instalasi

### 1. Clone atau Download Project

```bash
cd ai-chatbot
```

### 2. Buat Virtual Environment (Recommended)

**Windows:**
```bash
python -m venv venv
venv\Scripts\activate
```

**Linux/Mac:**
```bash
python3 -m venv venv
source venv/bin/activate
```

### 3. Install Dependencies

```bash
pip install -r requirements.txt
```

### 4. Setup Environment Variables

Buat file `.env` di root folder dengan isi:

```env
GROQ_API_KEY=your_groq_api_key_here
```

**Cara mendapatkan Groq API Key:**
1. Buka [https://console.groq.com](https://console.groq.com)
2. Login atau buat akun baru (gratis)
3. Buat API Key di menu API Keys
4. Copy API Key ke file `.env`

### 5. Tambahkan Data (PDF atau TXT)

Letakkan file PDF atau TXT Anda di folder `data/`:

```bash
# Contoh:
data/
├── dokumen1.pdf
├── dokumen2.pdf
├── artikel.txt
└── notes.txt
```

## 📖 Cara Menggunakan

### Step 1: Ingest Data

Ada beberapa cara untuk ingest data:

#### Cara 1: Auto-ingest dari folder `data/`

```bash
python -m src.ingest
```

Ini akan otomatis ingest **semua file .pdf dan .txt** dari folder `data/`.

#### Cara 2: Ingest text langsung (interactive)

```bash
python ingest_text.py
```

Menu interaktif untuk:
- Paste text langsung (copy-paste)
- Dari file .txt
- Dari folder data/

#### Cara 3: Quick ingest via command line

```bash
# Ingest text langsung
python quick_ingest.py "Ini adalah text panjang yang ingin saya masukkan..." --name "artikel_1"

# Ingest dari file
python quick_ingest.py --file path/to/file.txt

# Clear database lalu ingest
python quick_ingest.py --file data.txt --clear
```

**Output yang diharapkan:**
```
INFO - Loading embedding model: all-MiniLM-L6-v2
INFO - Embedding model loaded successfully
INFO - ChromaDB initialized at: chroma_db
INFO - Found 3 PDF file(s)
INFO - Loading PDF: dokumen1.pdf
INFO - PDF split into 45 chunks
INFO - Generating embeddings...
INFO - Successfully ingested dokumen1.pdf (45 chunks)
...
INFO - Ingestion complete!
```

### Step 2: Jalankan Chatbot

```bash
python -m src.main
```

**Atau:**

```bash
python -m src.main
```

### Step 3: Mulai Bertanya

```
You: Apa isi dari dokumen?

Bot: [Jawaban berdasarkan dokumen PDF Anda]

You: exit
```

## 🎮 Perintah Chatbot

| Perintah | Deskripsi |
|----------|-----------|
| `<pertanyaan>` | Ajukan pertanyaan tentang dokumen |
| `info` | Lihat informasi koleksi database |
| `exit` atau `quit` | Keluar dari chatbot |

## ⚙️ Konfigurasi

Anda dapat mengubah konfigurasi di file [`src/config.py`](src/config.py):

```python
# Model Configuration
LLM_MODEL = "llama3-8b-8192"          # Model Groq
EMBEDDING_MODEL = "all-MiniLM-L6-v2"  # Model embedding

# Text Splitter Configuration
CHUNK_SIZE = 1000        # Ukuran chunk
CHUNK_OVERLAP = 200      # Overlap antar chunk

# RAG Configuration
TOP_K_RESULTS = 3               # Jumlah chunks yang diambil
SIMILARITY_THRESHOLD = 0.7      # Threshold similarity
```

## 🔧 Troubleshooting

### Error: "GROQ_API_KEY tidak ditemukan"

**Solusi:** Pastikan file `.env` sudah dibuat dan berisi `GROQ_API_KEY`

### Error: "No PDF files found"

**Solusi:** Pastikan ada file PDF di folder `data/`

### Error: "Failed to get collection"

**Solusi:** Jalankan ingestion terlebih dahulu:
```bash
python -m src.ingest
```

### Chatbot menjawab: "Data tidak ditemukan di dokumen."

**Kemungkinan:**
- Pertanyaan Anda tidak relevan dengan isi dokumen
- Similarity threshold terlalu tinggi (ubah di `config.py`)
- Dokumen belum ter-ingest dengan baik

## 📚 Dependencies

- **groq**: Groq API client untuk LLM
- **chromadb**: Vector database
- **sentence-transformers**: Embedding model
- **langchain**: Framework untuk RAG
- **pypdf**: PDF processing
- **python-dotenv**: Environment variables

## 🎯 Best Practices

1. **Gunakan PDF yang jelas dan terstruktur** untuk hasil terbaik
2. **Sesuaikan CHUNK_SIZE** berdasarkan panjang dokumen Anda
3. **Gunakan pertanyaan yang spesifik** untuk hasil lebih akurat
4. **Re-ingest dokumen** jika Anda menambah/mengubah PDF

## 📝 Catatan

- Chatbot **HANYA** menjawab berdasarkan dokumen yang sudah di-ingest
- Jika tidak ada informasi di dokumen, chatbot akan menjawab: "Data tidak ditemukan di dokumen."
- Groq API memiliki rate limit untuk tier gratis

## 🤝 Kontribusi

Silakan fork project ini dan buat pull request untuk improvement!

## 📄 License

MIT License - Silakan gunakan untuk project pribadi atau komersial

---

**Happy Coding! 🚀**
