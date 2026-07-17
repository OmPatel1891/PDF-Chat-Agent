# PDF Chat Agent: Streaming RAG Over Any PDF
Drop in a PDF, ask it questions in plain English, get streamed answers with cited page numbers.

Stack: FastAPI · Groq (Llama models) · Sentence-Transformers · FAISS · Server-Sent Events · React (optional client) · Render

## The Problem
Reading through long PDFs to find one answer is slow, and most "chat with your PDF" tools either require a paid API, a heavyweight vector DB, or a multi-service deployment just to try. There's no reason a single Python process can't parse the file, embed it, index it, and answer questions — all in one place, for free.

## What PDF Chat Agent Does
Upload a PDF. The agent extracts and chunks the text, embeds each chunk, and builds a per-session FAISS index. Every question you ask is embedded, matched against the index, and answered by an LLM that's shown only the retrieved context — with the source pages and a confidence score attached, streamed back token by token.

```
"What were the study's main limitations?"
        ↓
Query embedded (Sentence-Transformers)
        ↓
Top-k chunks retrieved from FAISS (cosine similarity)
        ↓
Context + question sent to Groq LLM
        ↓
Answer streamed via SSE, with cited pages + confidence score
```

## System Architecture
```
PDF Upload
    │
    ▼
┌──────────────────┐
│  Text Extractor   │  ← pypdf: per-page extraction, MD5 hash for caching/dedup
└─────────┬─────────┘
          │
          ▼
┌──────────────────┐
│  Smart Chunker    │  ← sentence-aware splitting, 500 chars, 100 char overlap
└─────────┬─────────┘
          │
          ▼
┌──────────────────┐
│  Embedding Model  │  ← Sentence-Transformers (all-MiniLM-L6-v2, 384-dim)
└─────────┬─────────┘
          │
          ▼
┌──────────────────┐
│  FAISS Index      │  ← in-memory, per-session, cosine similarity search
└─────────┬─────────┘
          │
   session cached (1hr TTL)
          │
          ▼
User query ──▶ embed ──▶ top-k retrieval ──▶ context assembled
                                                    │
                                                    ▼
                                          ┌──────────────────┐
                                          │  Groq LLM         │  ← streamed response (SSE)
                                          └─────────┬──────────┘
                                                    │
                                                    ▼
                                     Answer + cited pages + confidence score
```

## Quickstart
### Prerequisites
```bash
# 1. Clone and install dependencies
git clone https://github.com/OmPatel1891/pdf-chat-agent.git
cd pdf-chat-agent
pip install -r requirements.txt

# 2. Set your Groq API key (free at console.groq.com)
echo "GROQ_API_KEY=gsk_..." > .env
```

### Run locally
```bash
python app.py
```
The FastAPI server serves both the API and the embedded HTML frontend at `http://localhost:8000`. A standalone React client (`PdfRagAgent.jsx`) is also included if you'd rather run the frontend separately — point it at the backend with `REACT_APP_API_URL`.

### Deploy
Deploys to Render's free tier as a single web service — see `DEPLOY_RENDER.md` for the full walkthrough.

## REST API
```bash
# Upload and index a PDF
curl -X POST http://localhost:8000/upload \
  -F "file=@document.pdf"

# Ask a question (streams back via SSE)
curl -X POST http://localhost:8000/chat \
  -H "Content-Type: application/json" \
  -d '{"session_id": "session_xxx", "query": "What is the main conclusion?", "top_k": 3}'
```

| Endpoint | Method | Description |
|---|---|---|
| `/` | GET | Serves the embedded HTML frontend |
| `/health` | GET | Service status, active session count |
| `/upload` | POST | Extracts, chunks, embeds, and indexes a PDF |
| `/chat` | POST | Streams an answer for a query (SSE) |
| `/sessions/{id}` | GET | Session metadata (pages, chunks, size) |
| `/sessions/{id}` | DELETE | Clears a session |

## Retrieval Details
| Step | Approach |
|---|---|
| Chunking | Sentence-aware, 500 chars/chunk, 100 char overlap, page boundaries preserved |
| Embeddings | `all-MiniLM-L6-v2`, 384 dimensions |
| Index | FAISS `IndexFlatIP` over L2-normalized vectors (cosine similarity) |
| Caching | PDFs are hashed (MD5) so re-uploading the same file reuses its session |
| Session TTL | 1 hour, cleaned up in-memory |

## Tech Stack
| Layer | Tools |
|---|---|
| Backend | FastAPI + Uvicorn |
| LLM | Groq API (Llama models) |
| Embeddings | Sentence-Transformers (`all-MiniLM-L6-v2`) |
| Vector search | FAISS (in-memory, per-session) |
| PDF parsing | pypdf |
| Frontend | Embedded HTML/JS (single-file) + optional React client |
| Deployment | Render (free tier) |

## Author
Om Mehulbhai Patel · MS Data Science, University of Michigan
GitHub · LinkedIn
