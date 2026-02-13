"""
AI Chatbot REST API Service with Multi-Context Support
FastAPI-based service for RAG chatbot with context isolation
"""

from fastapi import FastAPI, HTTPException, UploadFile, File, Form
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from typing import Optional, List, Dict
import logging
from pathlib import Path
import tempfile
import os

from src.rag import RAGChatbot
from src.ingest import PDFIngestor
from src.config import LLM_MODEL, EMBEDDING_MODEL, DEFAULT_CONTEXT
from src.context_manager import context_manager

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Initialize FastAPI app
app = FastAPI(
    title="AI Chatbot RAG Service (Multi-Context)",
    description="REST API for RAG-based chatbot with multi-context/tenant support",
    version="2.0.0",
)

# CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # Change to specific origins in production
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Context-aware instances cache
chatbot_instances: Dict[str, RAGChatbot] = {}
ingestor_instances: Dict[str, PDFIngestor] = {}


# Request/Response Models
class ChatRequest(BaseModel):
    query: str
    context: str = DEFAULT_CONTEXT
    debug: bool = False

class ChatResponse(BaseModel):
    answer: str
    context: str
    sources: Optional[List[dict]] = None

class TextIngestRequest(BaseModel):
    text: str
    context: str = DEFAULT_CONTEXT
    source_name: str = "api_input"

class IngestResponse(BaseModel):
    success: bool
    message: str
    context: str
    chunks_added: int

class StatsResponse(BaseModel):
    context: str
    total_chunks: int
    index_size: int
    embedding_model: str
    llm_model: str
    vector_db: str

class ContextListResponse(BaseModel):
    contexts: List[str]
    total: int


# Helper functions
def get_chatbot(context: str) -> RAGChatbot:
    """Get or create chatbot instance for context"""
    if context not in chatbot_instances:
        try:
            chatbot_instances[context] = RAGChatbot(context=context)
        except Exception as e:
            raise HTTPException(
                status_code=404,
                detail=f"Context '{context}' not found or empty. Please ingest data first."
            )
    return chatbot_instances[context]


def get_ingestor(context: str) -> PDFIngestor:
    """Get or create ingestor instance for context"""
    if context not in ingestor_instances:
        ingestor_instances[context] = PDFIngestor(context=context)
    return ingestor_instances[context]


def reload_chatbot(context: str):
    """Reload chatbot for a context"""
    if context in chatbot_instances:
        del chatbot_instances[context]
    chatbot_instances[context] = RAGChatbot(context=context)


# Health check endpoints
@app.get("/")
async def root():
    """Health check endpoint"""
    return {
        "service": "AI Chatbot RAG Service (Multi-Context)",
        "status": "running",
        "version": "2.0.0",
        "features": ["multi-context", "pdf", "text", "file-upload"]
    }


@app.get("/health")
async def health_check():
    """Detailed health check"""
    contexts = context_manager.list_contexts()
    return {
        "status": "healthy",
        "total_contexts": len(contexts),
        "contexts": contexts,
    }


# Context management endpoints
@app.get("/contexts", response_model=ContextListResponse)
async def list_contexts():
    """List all available contexts"""
    contexts = context_manager.list_contexts()
    return ContextListResponse(
        contexts=contexts,
        total=len(contexts)
    )


@app.post("/contexts/{context_name}")
async def create_context(context_name: str):
    """Create a new context"""
    try:
        context_manager.create_context(context_name)
        return {
            "success": True,
            "message": f"Context '{context_name}' created successfully",
            "context": context_name
        }
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))


@app.delete("/contexts/{context_name}")
async def delete_context(context_name: str):
    """Delete a context and all its data"""
    if context_name == DEFAULT_CONTEXT:
        raise HTTPException(
            status_code=403,
            detail=f"Cannot delete default context '{DEFAULT_CONTEXT}'"
        )

    success = context_manager.delete_context(context_name)

    if not success:
        raise HTTPException(
            status_code=404,
            detail=f"Context '{context_name}' not found"
        )

    # Remove from cache
    if context_name in chatbot_instances:
        del chatbot_instances[context_name]
    if context_name in ingestor_instances:
        del ingestor_instances[context_name]

    return {
        "success": True,
        "message": f"Context '{context_name}' deleted successfully"
    }


# Chat endpoint
@app.post("/chat", response_model=ChatResponse)
async def chat(request: ChatRequest):
    """
    Chat with the AI chatbot

    - **query**: Your question
    - **context**: Context/namespace (default: 'default')
    - **debug**: Enable debug mode (optional)
    """
    try:
        if not request.query.strip():
            raise HTTPException(status_code=400, detail="Query cannot be empty")

        chatbot = get_chatbot(request.context)
        answer = chatbot.chat(request.query, debug=request.debug)

        return ChatResponse(
            answer=answer,
            context=request.context,
            sources=None
        )

    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Error in chat endpoint: {str(e)}")
        raise HTTPException(status_code=500, detail=str(e))


# Ingest text endpoint
@app.post("/ingest/text", response_model=IngestResponse)
async def ingest_text(request: TextIngestRequest):
    """
    Ingest text directly into the database

    - **text**: The text content to ingest
    - **context**: Context/namespace (default: 'default')
    - **source_name**: Name/identifier for this text source
    """
    try:
        if not request.text.strip():
            raise HTTPException(status_code=400, detail="Text cannot be empty")

        ingestor = get_ingestor(request.context)
        initial_chunks = len(ingestor.metadata)

        ingestor.ingest_text(request.text, source_name=request.source_name)
        chunks_added = len(ingestor.metadata) - initial_chunks

        # Reload chatbot
        reload_chatbot(request.context)

        return IngestResponse(
            success=True,
            message=f"Text from '{request.source_name}' ingested successfully",
            context=request.context,
            chunks_added=chunks_added
        )

    except Exception as e:
        logger.error(f"Error ingesting text: {str(e)}")
        raise HTTPException(status_code=500, detail=str(e))


# Ingest file endpoint
@app.post("/ingest/file", response_model=IngestResponse)
async def ingest_file(
    file: UploadFile = File(...),
    context: str = Form(DEFAULT_CONTEXT),
    source_name: Optional[str] = Form(None)
):
    """
    Ingest a file (PDF or TXT) into the database

    - **file**: The file to upload (PDF or TXT)
    - **context**: Context/namespace (default: 'default')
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
            ingestor = get_ingestor(context)
            initial_chunks = len(ingestor.metadata)

            # Ingest based on file type
            if suffix == '.pdf':
                ingestor.ingest_pdf(tmp_path)
            else:  # .txt
                ingestor.ingest_text_file(tmp_path)

            chunks_added = len(ingestor.metadata) - initial_chunks

            # Reload chatbot
            reload_chatbot(context)

            return IngestResponse(
                success=True,
                message=f"File '{file.filename}' ingested successfully",
                context=context,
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
@app.get("/stats/{context_name}", response_model=StatsResponse)
async def get_stats(context_name: str = DEFAULT_CONTEXT):
    """
    Get database statistics for a specific context

    - **context_name**: Context/namespace
    """
    try:
        chatbot = get_chatbot(context_name)
        stats = chatbot.get_collection_info()

        return StatsResponse(
            context=context_name,
            **stats
        )

    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Error getting stats: {str(e)}")
        raise HTTPException(status_code=500, detail=str(e))


# Clear database endpoint
@app.delete("/database/clear/{context_name}")
async def clear_database(context_name: str):
    """
    Clear all documents from a specific context
    ⚠️ Use with caution - this will delete all ingested data in this context
    """
    try:
        ingestor = get_ingestor(context_name)
        ingestor.clear_index()

        # Reload chatbot
        reload_chatbot(context_name)

        return {
            "success": True,
            "message": f"Database for context '{context_name}' cleared successfully",
            "context": context_name
        }

    except Exception as e:
        logger.error(f"Error clearing database: {str(e)}")
        raise HTTPException(status_code=500, detail=str(e))


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
