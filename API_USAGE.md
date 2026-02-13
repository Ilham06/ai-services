# 🌐 AI Chatbot API Usage Guide

REST API documentation for AI Chatbot RAG Service.

## 🚀 Quick Start

### Local Development

```bash
# Install dependencies
pip install -r requirements.txt

# Run the API
python api.py

# Or with uvicorn
uvicorn api:app --reload --host 0.0.0.0 --port 8000
```

### Docker Deployment

```bash
# Build and run with Docker Compose
docker-compose up -d

# View logs
docker-compose logs -f

# Stop service
docker-compose down
```

---

## 📡 API Endpoints

Base URL: `http://localhost:8000`

### 1. Health Check

#### `GET /`
Simple health check

**Response:**
```json
{
  "service": "AI Chatbot RAG Service",
  "status": "running",
  "version": "1.0.0"
}
```

#### `GET /health`
Detailed health check

**Response:**
```json
{
  "status": "healthy",
  "chatbot": "ready",
  "database_chunks": 32
}
```

---

### 2. Chat with AI

#### `POST /chat`
Send a query to the chatbot

**Request Body:**
```json
{
  "query": "What is Machine Learning?",
  "debug": false
}
```

**Response:**
```json
{
  "answer": "Machine Learning adalah subset dari AI yang memungkinkan komputer untuk belajar dari data...",
  "sources": null
}
```

**cURL Example:**
```bash
curl -X POST "http://localhost:8000/chat" \
  -H "Content-Type: application/json" \
  -d '{"query": "What is AI?"}'
```

**Python Example:**
```python
import requests

response = requests.post(
    "http://localhost:8000/chat",
    json={"query": "What is Machine Learning?"}
)

print(response.json()["answer"])
```

**JavaScript Example:**
```javascript
fetch('http://localhost:8000/chat', {
  method: 'POST',
  headers: {'Content-Type': 'application/json'},
  body: JSON.stringify({query: 'What is AI?'})
})
.then(res => res.json())
.then(data => console.log(data.answer));
```

---

### 3. Ingest Text

#### `POST /ingest/text`
Ingest text directly into the database

**Request Body:**
```json
{
  "text": "Long text content here...",
  "source_name": "article_1"
}
```

**Response:**
```json
{
  "success": true,
  "message": "Text from 'article_1' ingested successfully",
  "chunks_added": 5
}
```

**cURL Example:**
```bash
curl -X POST "http://localhost:8000/ingest/text" \
  -H "Content-Type: application/json" \
  -d '{
    "text": "This is a long article about AI...",
    "source_name": "ai_article"
  }'
```

---

### 4. Ingest File

#### `POST /ingest/file`
Upload and ingest a PDF or TXT file

**Request:** multipart/form-data
- `file`: The file to upload (PDF or TXT)
- `source_name`: (optional) Custom name for the source

**Response:**
```json
{
  "success": true,
  "message": "File 'document.pdf' ingested successfully",
  "chunks_added": 10
}
```

**cURL Example:**
```bash
curl -X POST "http://localhost:8000/ingest/file" \
  -F "file=@/path/to/document.pdf" \
  -F "source_name=my_document"
```

**Python Example:**
```python
import requests

files = {'file': open('document.pdf', 'rb')}
data = {'source_name': 'my_document'}

response = requests.post(
    "http://localhost:8000/ingest/file",
    files=files,
    data=data
)

print(response.json())
```

---

### 5. Get Statistics

#### `GET /stats`
Get database statistics

**Response:**
```json
{
  "total_chunks": 32,
  "index_size": 32,
  "embedding_model": "all-MiniLM-L6-v2",
  "llm_model": "llama-3.1-8b-instant",
  "vector_db": "FAISS"
}
```

**cURL Example:**
```bash
curl "http://localhost:8000/stats"
```

---

### 6. Clear Database

#### `DELETE /database/clear`
⚠️ **Warning:** This will delete all ingested data!

**Response:**
```json
{
  "success": true,
  "message": "Database cleared successfully"
}
```

**cURL Example:**
```bash
curl -X DELETE "http://localhost:8000/database/clear"
```

---

## 📚 Interactive API Documentation

FastAPI provides automatic interactive documentation:

- **Swagger UI**: http://localhost:8000/docs
- **ReDoc**: http://localhost:8000/redoc

---

## 🔒 Security Considerations

For production deployment:

1. **Add Authentication**: Implement API key or OAuth
2. **Rate Limiting**: Prevent abuse
3. **CORS**: Configure specific allowed origins
4. **HTTPS**: Use SSL/TLS certificates
5. **Environment Variables**: Never commit `.env` file

---

## 🌍 Deployment Examples

### Deploy to Cloud

#### Docker Hub
```bash
# Build
docker build -t yourusername/ai-chatbot-api:v1 .

# Push
docker push yourusername/ai-chatbot-api:v1

# Run on server
docker pull yourusername/ai-chatbot-api:v1
docker run -d -p 8000:8000 \
  -e GROQ_API_KEY=your_key \
  -v $(pwd)/vector_db:/app/vector_db \
  yourusername/ai-chatbot-api:v1
```

#### Railway.app
```bash
# Install Railway CLI
npm install -g @railway/cli

# Login and deploy
railway login
railway init
railway up
```

#### Render.com
- Connect your GitHub repo
- Select "Web Service"
- Build Command: `pip install -r requirements.txt`
- Start Command: `uvicorn api:app --host 0.0.0.0 --port $PORT`

---

## 💡 Integration Examples

### React App

```jsx
import { useState } from 'react';

function ChatBot() {
  const [query, setQuery] = useState('');
  const [answer, setAnswer] = useState('');

  const handleChat = async () => {
    const response = await fetch('http://localhost:8000/chat', {
      method: 'POST',
      headers: {'Content-Type': 'application/json'},
      body: JSON.stringify({query})
    });

    const data = await response.json();
    setAnswer(data.answer);
  };

  return (
    <div>
      <input value={query} onChange={(e) => setQuery(e.target.value)} />
      <button onClick={handleChat}>Ask</button>
      <p>{answer}</p>
    </div>
  );
}
```

### Python Client

```python
class AIClient:
    def __init__(self, base_url="http://localhost:8000"):
        self.base_url = base_url

    def chat(self, query):
        response = requests.post(
            f"{self.base_url}/chat",
            json={"query": query}
        )
        return response.json()["answer"]

    def ingest_text(self, text, source_name):
        response = requests.post(
            f"{self.base_url}/ingest/text",
            json={"text": text, "source_name": source_name}
        )
        return response.json()

# Usage
client = AIClient()
answer = client.chat("What is AI?")
print(answer)
```

---

## 🐛 Troubleshooting

### Issue: Connection refused
**Solution:** Make sure the API is running on the correct port

### Issue: CORS error in browser
**Solution:** Configure CORS origins in `api.py`

### Issue: Out of memory
**Solution:** Reduce `CHUNK_SIZE` in config or use smaller model

---

## 📞 Support

For issues and questions:
- GitHub Issues: [your-repo-url]
- Email: your-email@example.com

---

**Happy Building! 🚀**
