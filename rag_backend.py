"""
PDF RAG Agent Backend - Groq Version
Production-grade RAG with Groq's ultra-fast inference
"""

from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.responses import StreamingResponse
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from groq import Groq
from sentence_transformers import SentenceTransformer
import numpy as np
from sklearn.metrics.pairwise import cosine_similarity
import faiss
from pypdf import PdfReader
import json
import os
import hashlib
import asyncio
from typing import Optional, List
from datetime import datetime
import redis
from contextlib import asynccontextmanager

# ============ Configuration ============
class Config:
    GROQ_API_KEY = os.environ.get("GROQ_API_KEY")
    REDIS_URL = os.environ.get("REDIS_URL", "redis://localhost:6379")
    EMBEDDING_MODEL = "all-MiniLM-L6-v2"  # 384 dims, fast & good
    CHUNK_SIZE = 500
    CHUNK_OVERLAP = 100
    MAX_FILE_SIZE = 50 * 1024 * 1024
    CACHE_TTL = 3600  # 1 hour
    
config = Config()

# ============ Lifespan Management ============
@asynccontextmanager
async def lifespan(app: FastAPI):
    # Startup
    print("🚀 Loading embedding model...")
    app.state.embedding_model = SentenceTransformer(config.EMBEDDING_MODEL)
    print("✅ Embedding model loaded")
    
    # Initialize Groq client
    app.state.groq_client = Groq(api_key=config.GROQ_API_KEY)
    
    # Redis connection (for production)
    try:
        app.state.redis_client = redis.from_url(config.REDIS_URL, decode_responses=True)
        print("✅ Redis connected")
    except:
        print("⚠️ Redis not available, using in-memory cache (not for production)")
        app.state.redis_client = None
    
    # In-memory fallback (remove in production)
    app.state.pdf_store = {}
    
    yield
    
    # Shutdown
    print("👋 Shutting down...")

app = FastAPI(title="PDF RAG Agent - Groq Edition", version="2.0.0", lifespan=lifespan)

# CORS
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# ============ Pydantic Models ============
class ChatRequest(BaseModel):
    session_id: str
    query: str
    top_k: int = 3
    temperature: float = 0.3

class DocumentChunk(BaseModel):
    id: int
    text: str
    page: int
    embedding: Optional[List[float]] = None

# ============ PDF Processing ============
def extract_pdf_with_metadata(file: UploadFile) -> dict:
    """Extract text with page numbers and metadata."""
    pdf_reader = PdfReader(file.file)
    pages = []
    
    for page_num, page in enumerate(pdf_reader.pages, 1):
        text = page.extract_text()
        if text.strip():  # Skip empty pages
            pages.append({
                "page": page_num,
                "text": text,
                "length": len(text)
            })
    
    # Calculate file hash for caching
    file.file.seek(0)
    file_hash = hashlib.md5(file.file.read()).hexdigest()
    file.file.seek(0)
    
    return {
        "total_pages": len(pdf_reader.pages),
        "pages": pages,
        "total_chars": sum(p["length"] for p in pages),
        "file_hash": file_hash
    }

def smart_chunk_with_pages(pages: List[dict], chunk_size: int = 500, overlap: int = 100) -> List[DocumentChunk]:
    """
    Advanced chunking that preserves page boundaries and semantic coherence.
    """
    chunks = []
    current_chunk = ""
    current_page = 1
    chunk_id = 0
    
    for page in pages:
        # Split page text into sentences
        sentences = page["text"].replace("\n", " ").split(". ")
        
        for sentence in sentences:
            sentence = sentence.strip()
            if not sentence:
                continue
                
            # Add period back if needed
            if not sentence.endswith("."):
                sentence += "."
            
            # Check if adding this sentence exceeds chunk size
            if len(current_chunk) + len(sentence) > chunk_size and current_chunk:
                # Save current chunk
                chunks.append(DocumentChunk(
                    id=chunk_id,
                    text=current_chunk.strip(),
                    page=current_page,
                    embedding=None  # Will compute later
                ))
                
                # Start new chunk with overlap
                overlap_text = current_chunk[-overlap:] if overlap > 0 else ""
                current_chunk = overlap_text + " " + sentence
                chunk_id += 1
                current_page = page["page"]
            else:
                current_chunk += " " + sentence
    
    # Add final chunk
    if current_chunk.strip():
        chunks.append(DocumentChunk(
            id=chunk_id,
            text=current_chunk.strip(),
            page=current_page,
            embedding=None
        ))
    
    return chunks

# ============ Embeddings & Vector Search ============
def compute_embeddings_batch(chunks: List[DocumentChunk], model) -> np.ndarray:
    """
    Compute embeddings in batch for efficiency.
    Returns numpy array of shape (n_chunks, embedding_dim)
    """
    texts = [chunk.text for chunk in chunks]
    embeddings = model.encode(texts, show_progress_bar=False)
    return embeddings

def build_faiss_index(embeddings: np.ndarray) -> faiss.Index:
    """
    Build FAISS index for fast similarity search.
    """
    dimension = embeddings.shape[1]
    index = faiss.IndexFlatIP(dimension)  # Inner product (cosine after normalization)
    
    # Normalize embeddings for cosine similarity
    faiss.normalize_L2(embeddings)
    index.add(embeddings)
    
    return index

def retrieve_chunks_faiss(
    query: str,
    query_embedding: np.ndarray,
    index: faiss.Index,
    chunks: List[DocumentChunk],
    top_k: int = 3
) -> List[dict]:
    """
    Retrieve top-k chunks using FAISS for fast similarity search.
    """
    # Normalize query embedding
    query_embedding = query_embedding / np.linalg.norm(query_embedding)
    query_embedding = query_embedding.reshape(1, -1)
    
    # Search
    distances, indices = index.search(query_embedding, top_k)
    
    results = []
    for idx, score in zip(indices[0], distances[0]):
        if idx < len(chunks):
            results.append({
                "chunk": chunks[idx],
                "score": float(score),
                "similarity": (score + 1) / 2  # Convert to 0-1 scale
            })
    
    return results

# ============ Cache Management ============
def get_cached_session(session_id: str):
    """Get session from cache."""
    if app.state.redis_client:
        data = app.state.redis_client.get(f"pdf_session:{session_id}")
        if data:
            return json.loads(data)
    return app.state.pdf_store.get(session_id)

def set_cached_session(session_id: str, data: dict):
    """Cache session data."""
    if app.state.redis_client:
        app.state.redis_client.setex(
            f"pdf_session:{session_id}",
            config.CACHE_TTL,
            json.dumps(data, default=str)
        )
    else:
        app.state.pdf_store[session_id] = data

def delete_cached_session(session_id: str):
    """Delete cached session."""
    if app.state.redis_client:
        app.state.redis_client.delete(f"pdf_session:{session_id}")
    else:
        app.state.pdf_store.pop(session_id, None)

# ============ API Endpoints ============
@app.get("/health")
async def health():
    return {
        "status": "ok",
        "service": "PDF RAG Agent - Groq Edition",
        "model": config.EMBEDDING_MODEL,
        "cache": "redis" if app.state.redis_client else "memory"
    }

@app.post("/upload")
async def upload_pdf(file: UploadFile = File(...)):
    """
    Upload PDF, chunk it, compute embeddings, and build FAISS index.
    """
    # Validation
    if file.content_type != "application/pdf":
        raise HTTPException(status_code=400, detail="File must be PDF")
    
    if file.size > config.MAX_FILE_SIZE:
        raise HTTPException(status_code=413, detail=f"File too large (max {config.MAX_FILE_SIZE // 1024 // 1024}MB)")
    
    try:
        # Extract text
        pdf_data = extract_pdf_with_metadata(file)
        
        # Check if already processed (by file hash)
        existing_session = None
        if app.state.redis_client:
            existing_session = app.state.redis_client.get(f"pdf_hash:{pdf_data['file_hash']}")
        
        if existing_session:
            session_id = existing_session
            cached_data = get_cached_session(session_id)
            return {
                "session_id": session_id,
                "filename": file.filename,
                "pages": cached_data["pages"],
                "chunks": len(cached_data["chunks"]),
                "total_chars": cached_data["total_chars"],
                "cached": True
            }
        
        # Smart chunking
        chunks = smart_chunk_with_pages(
            pdf_data["pages"],
            chunk_size=config.CHUNK_SIZE,
            overlap=config.CHUNK_OVERLAP
        )
        
        # Compute embeddings in batch
        embeddings = compute_embeddings_batch(chunks, app.state.embedding_model)
        
        # Build FAISS index
        index = build_faiss_index(embeddings)
        
        # Store FAISS index as bytes
        index_bytes = faiss.serialize_index(index)
        
        # Generate session ID
        session_id = f"session_{hashlib.md5(f'{file.filename}{pdf_data["file_hash"]}'.encode()).hexdigest()[:12]}"
        
        # Prepare session data
        session_data = {
            "session_id": session_id,
            "filename": file.filename,
            "pages": pdf_data["total_pages"],
            "total_chars": pdf_data["total_chars"],
            "chunks": [chunk.dict() for chunk in chunks],
            "embeddings": embeddings.tolist(),
            "faiss_index": index_bytes.hex(),  # Store as hex
            "file_hash": pdf_data["file_hash"],
            "created_at": datetime.now().isoformat()
        }
        
        # Cache session
        set_cached_session(session_id, session_data)
        
        # Cache file hash mapping
        if app.state.redis_client:
            app.state.redis_client.setex(
                f"pdf_hash:{pdf_data['file_hash']}",
                config.CACHE_TTL,
                session_id
            )
        
        return {
            "session_id": session_id,
            "filename": file.filename,
            "pages": pdf_data["total_pages"],
            "chunks": len(chunks),
            "total_chars": pdf_data["total_chars"],
            "embedding_dim": embeddings.shape[1],
            "cached": False
        }
    
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Error processing PDF: {str(e)}")

@app.post("/chat")
async def chat(request: ChatRequest):
    """
    Query PDF using RAG with Groq's ultra-fast inference.
    Streams response token by token.
    """
    # Get session
    session_data = get_cached_session(request.session_id)
    if not session_data:
        raise HTTPException(status_code=404, detail="Session not found or expired")
    
    try:
        # Reconstruct chunks
        chunks = [DocumentChunk(**c) for c in session_data["chunks"]]
        
        # Reconstruct FAISS index from hex
        index_bytes = bytes.fromhex(session_data["faiss_index"])
        index = faiss.deserialize_index(index_bytes)
        
        # Compute query embedding
        query_embedding = app.state.embedding_model.encode([request.query])[0]
        
        # Retrieve relevant chunks using FAISS
        results = retrieve_chunks_faiss(
            request.query,
            query_embedding,
            index,
            chunks,
            top_k=request.top_k
        )
        
        # Build context with metadata
        context_parts = []
        for r in results:
            chunk = r["chunk"]
            context_parts.append(
                f"[Page {chunk.page}] (relevance: {r['similarity']:.2f})\n{chunk.text}"
            )
        
        context = "\n\n---\n\n".join(context_parts)
        avg_relevance = sum(r["similarity"] for r in results) / len(results)
        
        # Prepare prompt for Groq
        system_prompt = """You are an expert document analyst. Answer questions using ONLY the provided context.

Guidelines:
- Be precise and cite page numbers when possible
- If the context doesn't contain the answer, say "I cannot find this information in the document"
- Use bullet points for lists
- Keep responses concise (2-3 paragraphs max)
- Always reference the source pages"""
        
        user_message = f"""Document: {session_data["filename"]}
Total pages: {session_data["pages"]}

Context from document:
{context}

Question: {request.query}

Answer based strictly on the context above."""

        # Stream from Groq
        async def generate_stream():
            try:
                # Groq streaming
                stream = app.state.groq_client.chat.completions.create(
                    model="mixtral-8x7b-32768",  # Fastest model on Groq
                    messages=[
                        {"role": "system", "content": system_prompt},
                        {"role": "user", "content": user_message}
                    ],
                    temperature=request.temperature,
                    max_tokens=1024,
                    stream=True
                )
                
                # Yield tokens as they arrive
                for chunk in stream:
                    if chunk.choices[0].delta.content:
                        token = chunk.choices[0].delta.content
                        yield f"data: {json.dumps({'chunk': token})}\n"
                
                # Yield metadata
                yield f"data: {json.dumps({
                    'sources': [f"Page {r['chunk'].page} (score: {r['similarity']:.2f})" for r in results],
                    'confidence': avg_relevance,
                    'total_chunks_retrieved': len(results)
                })}\n"
                
            except Exception as e:
                yield f"data: {json.dumps({'error': str(e)})}\n"
        
        return StreamingResponse(
            generate_stream(),
            media_type="text/event-stream",
            headers={
                "Cache-Control": "no-cache",
                "X-Accel-Buffering": "no",
            }
        )
    
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Chat error: {str(e)}")

@app.post("/chat/sync")
async def chat_sync(request: ChatRequest):
    """
    Non-streaming version for simpler integrations.
    """
    session_data = get_cached_session(request.session_id)
    if not session_data:
        raise HTTPException(status_code=404, detail="Session not found")
    
    # Same retrieval logic as streaming version
    chunks = [DocumentChunk(**c) for c in session_data["chunks"]]
    index_bytes = bytes.fromhex(session_data["faiss_index"])
    index = faiss.deserialize_index(index_bytes)
    query_embedding = app.state.embedding_model.encode([request.query])[0]
    results = retrieve_chunks_faiss(request.query, query_embedding, index, chunks, top_k=request.top_k)
    
    context = "\n\n".join([f"[Page {r['chunk'].page}]\n{r['chunk'].text}" for r in results])
    
    response = app.state.groq_client.chat.completions.create(
        model="mixtral-8x7b-32768",
        messages=[
            {"role": "system", "content": "Answer based on context. Be concise."},
            {"role": "user", "content": f"Context: {context}\n\nQuestion: {request.query}"}
        ],
        temperature=request.temperature,
        max_tokens=1024
    )
    
    return {
        "answer": response.choices[0].message.content,
        "sources": [f"Page {r['chunk'].page}" for r in results],
        "confidence": sum(r["similarity"] for r in results) / len(results)
    }

@app.get("/sessions/{session_id}")
async def get_session_info(session_id: str):
    """Get session info."""
    session_data = get_cached_session(session_id)
    if not session_data:
        raise HTTPException(status_code=404, detail="Session not found")
    
    return {
        "session_id": session_data["session_id"],
        "filename": session_data["filename"],
        "pages": session_data["pages"],
        "chunks": len(session_data["chunks"]),
        "total_chars": session_data["total_chars"],
        "created_at": session_data.get("created_at")
    }

@app.delete("/sessions/{session_id}")
async def delete_session(session_id: str):
    """Delete session."""
    delete_cached_session(session_id)
    return {"message": f"Session {session_id} deleted"}

# ============ Frontend Updates (React) ============
"""
Update the frontend API_BASE to point to Groq backend:

const API_BASE = process.env.REACT_APP_API_URL || 'http://localhost:8000';

// Add Groq-specific features
const sendQuery = async () => {
  // ... existing code ...
  
  const response = await fetch(`${API_BASE}/chat`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({
      session_id: sessionId,
      query: query,
      top_k: 3,
      temperature: 0.3  // Control randomness
    }),
  });
  
  // ... rest of streaming logic ...
};
"""

# ============ Requirements File ============
"""
requirements.txt:
fastapi==0.104.1
uvicorn[standard]==0.24.0
groq==0.4.2
sentence-transformers==2.2.2
faiss-cpu==1.7.4
pypdf==3.17.4
redis==5.0.1
numpy==1.24.3
scikit-learn==1.3.2
python-multipart==0.0.6
pydantic==2.5.0
"""

# ============ Docker Setup ============
"""
Dockerfile:
FROM python:3.11-slim

WORKDIR /app

# Install system dependencies
RUN apt-get update && apt-get install -y \
    gcc \
    g++ \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY . .

# Download embedding model
RUN python -c "from sentence_transformers import SentenceTransformer; SentenceTransformer('all-MiniLM-L6-v2')"

EXPOSE 8000

CMD ["uvicorn", "main:app", "--host", "0.0.0.0", "--port", "8000", "--reload"]

docker-compose.yml:
version: '3.8'

services:
  redis:
    image: redis:7-alpine
    ports:
      - "6379:6379"
    volumes:
      - redis_data:/data

  pdf-rag:
    build: .
    ports:
      - "8000:8000"
    environment:
      - GROQ_API_KEY=${GROQ_API_KEY}
      - REDIS_URL=redis://redis:6379
    depends_on:
      - redis
    volumes:
      - ./:/app

volumes:
  redis_data:
"""

if __name__ == "__main__":
    import uvicorn
    print("=" * 60)
    print("🚀 PDF RAG Agent with Groq")
    print("📊 Model: Mixtral-8x7B (via Groq)")
    print("🔍 Embeddings: Sentence Transformers (all-MiniLM-L6-v2)")
    print("⚡ Vector Search: FAISS (GPU-ready)")
    print("💾 Cache: Redis")
    print("=" * 60)
    print("📝 API Docs: http://localhost:8000/docs")
    print("=" * 60)
    uvicorn.run(app, host="0.0.0.0", port=8000)