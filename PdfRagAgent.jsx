import React, { useState, useRef, useEffect } from 'react';
import './PdfRagAgent.css';

const API_BASE = process.env.REACT_APP_API_URL || 'http://localhost:8000';

export default function PdfRagAgent() {
  const [sessionId, setSessionId] = useState(null);
  const [fileName, setFileName] = useState(null);
  const [loading, setLoading] = useState(false);
  const [messages, setMessages] = useState([]);
  const [query, setQuery] = useState('');
  const [dragActive, setDragActive] = useState(false);
  const [pdfInfo, setPdfInfo] = useState(null);
  const [streaming, setStreaming] = useState(false);
  const messagesEndRef = useRef(null);
  const fileInputRef = useRef(null);

  const scrollToBottom = () => {
    messagesEndRef.current?.scrollIntoView({ behavior: 'smooth' });
  };

  useEffect(() => {
    scrollToBottom();
  }, [messages]);

  const handleDrag = (e) => {
    e.preventDefault();
    e.stopPropagation();
    if (e.type === 'dragenter' || e.type === 'dragover') {
      setDragActive(true);
    } else if (e.type === 'dragleave') {
      setDragActive(false);
    }
  };

  const handleDrop = (e) => {
    e.preventDefault();
    e.stopPropagation();
    setDragActive(false);
    
    const file = e.dataTransfer.files?.[0];
    if (file?.type === 'application/pdf') {
      uploadPdf(file);
    }
  };

  const uploadPdf = async (file) => {
    setLoading(true);
    const formData = new FormData();
    formData.append('file', file);

    try {
      const response = await fetch(`${API_BASE}/upload`, {
        method: 'POST',
        body: formData,
      });

      if (!response.ok) throw new Error('Upload failed');

      const data = await response.json();
      setSessionId(data.session_id);
      setFileName(data.filename);
      setPdfInfo({
        pages: data.pages,
        chunks: data.chunks,
        totalChars: data.total_chars,
      });

      setMessages([
        {
          id: 'system',
          type: 'system',
          text: `✅ ${data.filename} loaded • ${data.pages} pages • ${data.chunks} chunks`,
        },
      ]);
    } catch (error) {
      setMessages([
        {
          id: 'error',
          type: 'error',
          text: `❌ Error: ${error.message}`,
        },
      ]);
    } finally {
      setLoading(false);
    }
  };

  const handleFileSelect = (e) => {
    const file = e.target.files?.[0];
    if (file) uploadPdf(file);
  };

  const sendQuery = async () => {
    if (!query.trim() || !sessionId || streaming) return;

    const userMessage = {
      id: Date.now().toString(),
      type: 'user',
      text: query,
    };

    setMessages((prev) => [...prev, userMessage]);
    setQuery('');
    setStreaming(true);

    const assistantMessage = {
      id: (Date.now() + 1).toString(),
      type: 'assistant',
      text: '',
    };

    setMessages((prev) => [...prev, assistantMessage]);

    try {
      const response = await fetch(`${API_BASE}/chat`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          session_id: sessionId,
          query: query,
          top_k: 3,
        }),
      });

      if (!response.ok) throw new Error('Query failed');

      const reader = response.body?.getReader();
      if (!reader) throw new Error('No response stream');

      const decoder = new TextDecoder();
      let fullText = '';

      while (true) {
        const { done, value } = await reader.read();
        if (done) break;

        const chunk = decoder.decode(value);
        const lines = chunk.split('\n');

        for (const line of lines) {
          if (line.startsWith('data: ')) {
            try {
              const data = JSON.parse(line.slice(6));
              if (data.chunk) {
                fullText += data.chunk;
                setMessages((prev) => {
                  const updated = [...prev];
                  updated[updated.length - 1] = {
                    ...updated[updated.length - 1],
                    text: fullText,
                  };
                  return updated;
                });
              }
            } catch (e) {
              // Parse error, skip
            }
          }
        }
      }
    } catch (error) {
      setMessages((prev) => [
        ...prev,
        {
          id: Date.now().toString(),
          type: 'error',
          text: `Error: ${error.message}`,
        },
      ]);
    } finally {
      setStreaming(false);
    }
  };

  return (
    <div className="rag-container">
      <header className="rag-header">
        <div className="header-content">
          <div className="header-title">
            <h1>📄 PDF Chat Agent</h1>
            <p>Ask questions about your PDFs using RAG and semantic search</p>
          </div>
          {fileName && (
            <div className="header-badge">
              {fileName}
              <span className="badge-icon">✓</span>
            </div>
          )}
        </div>
      </header>

      <div className="rag-layout">
        {!sessionId ? (
          <div className="upload-section">
            <div className={`upload-zone ${dragActive ? 'active' : ''}`}
              onDragEnter={handleDrag}
              onDragLeave={handleDrag}
              onDragOver={handleDrag}
              onDrop={handleDrop}
              onClick={() => fileInputRef.current?.click()}
            >
              <input
                type="file"
                ref={fileInputRef}
                onChange={handleFileSelect}
                accept=".pdf"
                hidden
              />

              <div className="upload-content">
                <div className="upload-icon">📤</div>
                <h2>Upload your PDF</h2>
                <p>Drag and drop or click to select</p>
                <span className="upload-hint">Max 50MB</span>
              </div>

              {loading && <div className="spinner"></div>}
            </div>

            <div className="features-grid">
              <div className="feature-card">
                <span className="feature-icon">🔍</span>
                <div>
                  <strong>Semantic Search</strong>
                  <p>Find relevant sections instantly</p>
                </div>
              </div>
              <div className="feature-card">
                <span className="feature-icon">⚡</span>
                <div>
                  <strong>Fast Retrieval</strong>
                  <p>Vector embeddings for accuracy</p>
                </div>
              </div>
              <div className="feature-card">
                <span className="feature-icon">📊</span>
                <div>
                  <strong>Smart Chunking</strong>
                  <p>Respects context boundaries</p>
                </div>
              </div>
              <div className="feature-card">
                <span className="feature-icon">💡</span>
                <div>
                  <strong>AI Powered</strong>
                  <p>Claude models for accuracy</p>
                </div>
              </div>
            </div>
          </div>
        ) : (
          <div className="chat-section">
            <div className="pdf-header">
              <div className="pdf-meta">
                <h2>{fileName}</h2>
                <div className="meta-tags">
                  <span className="tag">{pdfInfo?.pages} pages</span>
                  <span className="tag">{pdfInfo?.chunks} chunks</span>
                  <span className="tag">{(pdfInfo?.totalChars / 1024).toFixed(0)}KB</span>
                </div>
              </div>
              <button
                className="reset-btn"
                onClick={() => {
                  setSessionId(null);
                  setFileName(null);
                  setPdfInfo(null);
                  setMessages([]);
                }}
              >
                ↻ New PDF
              </button>
            </div>

            <div className="messages-container">
              {messages.map((msg) => (
                <div key={msg.id} className={`message ${msg.type}`}>
                  {msg.type === 'user' && <div className="message-bubble user-message">{msg.text}</div>}
                  {msg.type === 'assistant' && (
                    <div className="message-bubble assistant-message">
                      {msg.text || <span className="typing">Thinking...</span>}
                    </div>
                  )}
                  {msg.type === 'system' && <div className="system-message">{msg.text}</div>}
                  {msg.type === 'error' && <div className="error-message">{msg.text}</div>}
                </div>
              ))}
              <div ref={messagesEndRef} />
            </div>

            <div className="input-section">
              <div className="input-wrapper">
                <input
                  type="text"
                  value={query}
                  onChange={(e) => setQuery(e.target.value)}
                  onKeyPress={(e) => e.key === 'Enter' && sendQuery()}
                  placeholder="Ask a question about your PDF..."
                  disabled={streaming}
                  className="query-input"
                />
                <button
                  onClick={sendQuery}
                  disabled={!query.trim() || streaming}
                  className="send-btn"
                >
                  {streaming ? <span className="spinner-small"></span> : '→'}
                </button>
              </div>
              {streaming && <div className="status-hint">Analyzing document...</div>}
            </div>
          </div>
        )}
      </div>
    </div>
  );
}
