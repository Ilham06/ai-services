"""
AI Chatbot REST API Service
FastAPI-based service for RAG chatbot
"""

from fastapi import FastAPI, HTTPException, UploadFile, File, Form
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from typing import Optional, List
import logging
from pathlib import Path
import tempfile
import os

from src.rag import RAGChatbot
from src.ingest import PDFIngestor
from src.config import LLM_MODEL, EMBEDDING_MODEL

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Initialize FastAPI app
app = FastAPI(
    title="AI Chatbot RAG Service",
    description="REST API for RAG-based chatbot with multi-source document support",
    version="1.0.0",
)

# CORS middleware - adjust origins for production
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # Change to specific origins in production
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Global instances
chatbot: Optional[RAGChatbot] = None
ingestor: Optional[PDFIngestor] = None


# Request/Response Models
class ChatRequest(BaseModel):
    query: str
    debug: bool = False

class ChatResponse(BaseModel):
    answer: str
    sources: Optional[List[dict]] = None

class TextIngestRequest(BaseModel):
    text: str
    source_name: str = "api_input"

class IngestResponse(BaseModel):
    success: bool
    message: str
    chunks_added: int

class StatsResponse(BaseModel):
    total_chunks: int
    index_size: int
    embedding_model: str
    llm_model: str
    vector_db: str


# Startup event
@app.on_event("startup")
async def startup_event():
    """Initialize chatbot and ingestor on startup"""
    global chatbot, ingestor
    try:
        logger.info("Initializing AI Chatbot Service...")
        chatbot = RAGChatbot()
        ingestor = PDFIngestor()
        logger.info("AI Chatbot Service initialized successfully!")
    except Exception as e:
        logger.error(f"Failed to initialize service: {str(e)}")
        raise


# Health check endpoint
@app.get("/")
async def root():
    """Health check endpoint"""
    return {
        "service": "AI Chatbot RAG Service",
        "status": "running",
        "version": "1.0.0",
    }


@app.get("/health")
async def health_check():
    """Detailed health check"""
    try:
        stats = chatbot.get_collection_info()
        return {
            "status": "healthy",
            "chatbot": "ready",
            "database_chunks": stats["total_chunks"],
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Service unhealthy: {str(e)}")


# Chat endpoint
@app.post("/chat", response_model=ChatResponse)
async def chat(request: ChatRequest):
    """
    Chat with the AI chatbot

    - **query**: Your question
    - **debug**: Enable debug mode to see retrieved chunks (optional)
    """
    try:
        if not request.query.strip():
            raise HTTPException(status_code=400, detail="Query cannot be empty")

        answer = chatbot.chat(request.query, debug=request.debug)

        return ChatResponse(
            answer=answer,
            sources=None  # Can be extended to return source chunks
        )

    except Exception as e:
        logger.error(f"Error in chat endpoint: {str(e)}")
        raise HTTPException(status_code=500, detail=str(e))


# Ingest text endpoint
@app.post("/ingest/text", response_model=IngestResponse)
async def ingest_text(request: TextIngestRequest):
    """
    Ingest text directly into the database

    - **text**: The text content to ingest
    - **source_name**: Name/identifier for this text source
    """
    try:
        if not request.text.strip():
            raise HTTPException(status_code=400, detail="Text cannot be empty")

        initial_chunks = len(ingestor.metadata)
        ingestor.ingest_text(request.text, source_name=request.source_name)
        chunks_added = len(ingestor.metadata) - initial_chunks

        # Reload chatbot to use updated index
        global chatbot
        chatbot = RAGChatbot()

        return IngestResponse(
            success=True,
            message=f"Text from '{request.source_name}' ingested successfully",
            chunks_added=chunks_added
        )

    except Exception as e:
        logger.error(f"Error ingesting text: {str(e)}")
        raise HTTPException(status_code=500, detail=str(e))


# Ingest file endpoint
@app.post("/ingest/file", response_model=IngestResponse)
async def ingest_file(
    file: UploadFile = File(...),
    source_name: Optional[str] = Form(None)
):
    """
    Ingest a file (PDF or TXT) into the database

    - **file**: The file to upload (PDF or TXT)
    - **source_name**: Optional custom name for the source
    """
    try:
        # Validate file type
        if not file.filename.endswith(('.pdf', '.txt')):
            raise HTTPException(
                status_code=400,
                detail="Only PDF and TXT files are supported"
            )

        # Create temporary file
        suffix = Path(file.filename).suffix
        with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp_file:
            content = await file.read()
            tmp_file.write(content)
            tmp_path = Path(tmp_file.name)

        try:
            initial_chunks = len(ingestor.metadata)

            # Ingest based on file type
            if suffix == '.pdf':
                ingestor.ingest_pdf(tmp_path)
            else:  # .txt
                ingestor.ingest_text_file(tmp_path)

            chunks_added = len(ingestor.metadata) - initial_chunks

            # Reload chatbot
            global chatbot
            chatbot = RAGChatbot()

            return IngestResponse(
                success=True,
                message=f"File '{file.filename}' ingested successfully",
                chunks_added=chunks_added
            )

        finally:
            # Clean up temporary file
            if tmp_path.exists():
                os.unlink(tmp_path)

    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Error ingesting file: {str(e)}")
        raise HTTPException(status_code=500, detail=str(e))


# Get stats endpoint
@app.get("/stats", response_model=StatsResponse)
async def get_stats():
    """
    Get database statistics
    """
    try:
        stats = chatbot.get_collection_info()
        return StatsResponse(**stats)

    except Exception as e:
        logger.error(f"Error getting stats: {str(e)}")
        raise HTTPException(status_code=500, detail=str(e))


# Clear database endpoint
@app.delete("/database/clear")
async def clear_database():
    """
    Clear all documents from the database
    ⚠️ Use with caution - this will delete all ingested data
    """
    try:
        ingestor.clear_index()

        # Reload chatbot
        global chatbot
        chatbot = RAGChatbot()

        return {
            "success": True,
            "message": "Database cleared successfully"
        }

    except Exception as e:
        logger.error(f"Error clearing database: {str(e)}")
        raise HTTPException(status_code=500, detail=str(e))


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
