import os
import re
import math
import time
from collections import Counter
import fitz  # PyMuPDF
from google import genai
from google.genai import types
from fastapi import FastAPI, UploadFile, File, Form, HTTPException
from fastapi.responses import HTMLResponse
import uvicorn

# ---------- Ultra-Fast In-Memory BM25 & Chunk Pipeline ----------

DEFAULT_GEMINI_MODEL = "gemini-flash-latest"
FALLBACK_GEMINI_MODELS = (
    "gemini-flash-latest",
    "gemini-3.8-flash",
    "gemini-3.6-flash",
    "gemini-3.5-flash-lite",
)


class BM25Retriever:
    def __init__(self, chunks, k1=1.5, b=0.75):
        self.chunks = chunks
        self.k1 = k1
        self.b = b
        self.doc_len = [len(self.tokenize(c["text"])) for c in chunks]
        self.avgdl = sum(self.doc_len) / max(len(chunks), 1)
        self.doc_freqs = []
        self.idf = {}
        self.num_docs = len(chunks)
        self.initialize()

    def tokenize(self, text):
        return re.findall(r'\w+', text.lower())

    def initialize(self):
        df = Counter()
        for c in self.chunks:
            tokens = self.tokenize(c["text"])
            set_tokens = set(tokens)
            for t in set_tokens:
                df[t] += 1
            self.doc_freqs.append(Counter(tokens))

        for term, freq in df.items():
            self.idf[term] = math.log((self.num_docs - freq + 0.5) / (freq + 0.5) + 1.0)

    def search(self, query, top_k=5):
        query_tokens = self.tokenize(query)
        scores = []
        for idx, doc_freq in enumerate(self.doc_freqs):
            score = 0
            doc_l = self.doc_len[idx]
            for token in query_tokens:
                if token in doc_freq:
                    freq = doc_freq[token]
                    idf = self.idf.get(token, 0)
                    numerator = idf * freq * (self.k1 + 1)
                    denominator = freq + self.k1 * (1 - self.b + self.b * (doc_l / max(self.avgdl, 1)))
                    score += numerator / denominator
            scores.append((score, self.chunks[idx]))

        scores.sort(key=lambda x: x[0], reverse=True)
        # If all scores are 0, return top_k chunks anyway for fallback context
        results = [chunk for _, chunk in scores[:top_k]]
        return results


# Global in-memory storage for fast document retrieval
STORED_DOCUMENT = {
    "filename": "",
    "pages": 0,
    "chunks": [],
    "retriever": None
}


def get_server_api_key():
    return os.environ.get("GEMINI_API_KEY", "").strip().strip('"').strip("'")


def extract_chunks(file_bytes, chunk_size=1000, overlap=100):
    chunk_size = max(200, min(int(chunk_size), 3000))
    overlap = min(overlap, chunk_size // 2)
    doc = fitz.open(stream=file_bytes, filetype="pdf")
    chunks = []
    for page_num, page in enumerate(doc, start=1):
        text = page.get_text()
        text = " ".join(text.split())
        if not text:
            continue
        start = 0
        while start < len(text):
            end = start + chunk_size
            chunk_text = text[start:end]
            chunks.append({"text": chunk_text, "page": page_num})
            if end >= len(text):
                break
            start = end - overlap
    return doc.page_count, chunks


def ask_gemini(question, context_chunks, api_key, model=DEFAULT_GEMINI_MODEL):
    client = genai.Client(api_key=api_key)
    context_str = "\n\n".join(f"[Page {c['page']}]: {c['text']}" for c in context_chunks)

    prompt = f"""Answer the question clearly using ONLY the context below. \
Organize your response with clean Markdown headers, bullet points, and bold key terms. \
Cite page numbers cleanly at the end of relevant points like (p.X). Avoid repeating citations after every phrase. \
If the answer isn't in the context, say so clearly instead of guessing.

Context:
{context_str}

Question: {question}"""

    candidate_models = [model] + [m for m in FALLBACK_GEMINI_MODELS if m != model]
    last_error = None

    for candidate in candidate_models:
        try:
            response = client.models.generate_content(
                model=candidate,
                contents=prompt,
                config=types.GenerateContentConfig(max_output_tokens=2048),
            )
            answer_text = (response.text or "").strip()
            if not answer_text:
                raise ValueError("Gemini returned an empty response.")
            return answer_text
        except Exception as exc:
            last_error = exc
            err_lower = str(exc).lower()
            is_transient_or_missing = (
                "not_found" in err_lower
                or "not found" in err_lower
                or "404" in err_lower
                or "is not supported" in err_lower
                or "503" in err_lower
                or "unavailable" in err_lower
                or "high demand" in err_lower
                or "overloaded" in err_lower
            )
            if is_transient_or_missing:
                if "503" in err_lower or "unavailable" in err_lower:
                    time.sleep(0.5)
                continue
            raise exc

    raise last_error


# ---------- FastAPI Application ----------

app = FastAPI(title="PDF Reader")

HTML_TEMPLATE = """<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>PDF Reader</title>
    <link rel="preconnect" href="https://fonts.googleapis.com">
    <link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>
    <link href="https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&display=swap" rel="stylesheet">
    <script src="https://cdn.jsdelivr.net/npm/marked/marked.min.js"></script>
    <style>
        * { box-sizing: border-box; margin: 0; padding: 0; }
        body {
            font-family: 'Inter', -apple-system, sans-serif;
            background-color: #000000;
            color: #f4f4f5;
            min-height: 100vh;
            display: flex;
            justify-content: center;
            padding: 2rem 1rem;
        }
        #answerText h1, #answerText h2, #answerText h3 {
            color: #ffffff;
            margin-top: 1rem;
            margin-bottom: 0.5rem;
            font-weight: 600;
        }
        #answerText h1 { font-size: 1.25rem; border-bottom: 1px solid #27272a; padding-bottom: 0.3rem; }
        #answerText h2 { font-size: 1.1rem; }
        #answerText h3 { font-size: 1rem; }
        #answerText p {
            margin-bottom: 0.75rem;
            line-height: 1.6;
        }
        #answerText ul, #answerText ol {
            margin-left: 1.25rem;
            margin-bottom: 0.75rem;
        }
        #answerText li {
            margin-bottom: 0.35rem;
        }
        #answerText hr {
            border: none;
            border-top: 1px solid #27272a;
            margin: 1rem 0;
        }
        #answerText strong {
            color: #ffffff;
            font-weight: 600;
        }
        .container {
            width: 100%;
            max-width: 1000px;
        }
        .header {
            text-align: center;
            padding: 2rem 1.5rem;
            background: #09090b;
            border: 1px solid #27272a;
            border-radius: 14px;
            margin-bottom: 1.5rem;
        }
        .header h1 {
            font-size: 2.5rem;
            font-weight: 700;
            color: #ffffff;
            letter-spacing: -0.02em;
            margin-bottom: 0.4rem;
        }
        .header p {
            color: #a1a1aa;
            font-size: 1rem;
        }
        .grid {
            display: grid;
            grid-template-columns: 320px 1fr;
            gap: 1.5rem;
        }
        @media (max-width: 768px) {
            .grid { grid-template-columns: 1fr; }
        }
        .card {
            background: #09090b;
            border: 1px solid #27272a;
            border-radius: 14px;
            padding: 1.5rem;
            margin-bottom: 1.5rem;
        }
        .card h2 {
            font-size: 1.1rem;
            font-weight: 600;
            margin-bottom: 1rem;
            color: #ffffff;
            display: flex;
            align-items: center;
            gap: 0.5rem;
        }
        .field {
            margin-bottom: 1.25rem;
        }
        .field label {
            display: block;
            font-size: 0.85rem;
            font-weight: 500;
            color: #e4e4e7;
            margin-bottom: 0.4rem;
        }
        .hint {
            font-size: 0.75rem;
            color: #a1a1aa;
            margin-top: 0.35rem;
            display: block;
        }
        .hint a {
            color: #60a5fa;
            text-decoration: none;
        }
        .hint a:hover {
            text-decoration: underline;
        }
        input[type="text"], input[type="password"], select, textarea {
            width: 100%;
            background: #18181b;
            border: 1px solid #27272a;
            color: #f4f4f5;
            padding: 0.65rem 0.85rem;
            border-radius: 8px;
            font-size: 0.9rem;
            outline: none;
            transition: border-color 0.15s;
        }
        input:focus, select:focus, textarea:focus {
            border-color: #3b82f6;
        }
        .dropzone {
            border: 2px dashed #27272a;
            border-radius: 12px;
            padding: 2rem 1rem;
            text-align: center;
            cursor: pointer;
            background: #121215;
            transition: border-color 0.2s, background 0.2s;
        }
        .dropzone:hover {
            border-color: #3b82f6;
            background: #18181b;
        }
        .dropzone svg {
            width: 40px;
            height: 40px;
            fill: none;
            stroke: #60a5fa;
            stroke-width: 2;
            margin-bottom: 0.75rem;
        }
        .dropzone p {
            font-size: 0.95rem;
            color: #e4e4e7;
            font-weight: 500;
        }
        .dropzone span {
            font-size: 0.8rem;
            color: #a1a1aa;
        }
        .btn {
            background: #2563eb;
            color: #ffffff;
            border: none;
            border-radius: 8px;
            padding: 0.75rem 1.25rem;
            font-size: 0.95rem;
            font-weight: 600;
            cursor: pointer;
            width: 100%;
            transition: background 0.2s;
        }
        .btn:hover {
            background: #1d4ed8;
        }
        .btn:disabled {
            opacity: 0.6;
            cursor: not-allowed;
        }
        .metrics-grid {
            display: grid;
            grid-template-columns: 2fr 1fr 1fr;
            gap: 0.75rem;
            margin-top: 1rem;
        }
        .metric-item {
            background: #121215;
            border: 1px solid #27272a;
            border-radius: 10px;
            padding: 0.85rem;
            text-align: center;
        }
        .metric-val {
            font-size: 1.2rem;
            font-weight: 700;
            color: #3b82f6;
            overflow: hidden;
            text-overflow: ellipsis;
            white-space: nowrap;
        }
        .metric-lbl {
            font-size: 0.7rem;
            color: #a1a1aa;
            text-transform: uppercase;
            font-weight: 500;
            margin-top: 2px;
        }
        .page-tag {
            background: #1e3a8a;
            color: #93c5fd;
            border: 1px solid #3b82f6;
            padding: 2px 8px;
            border-radius: 6px;
            font-size: 0.8rem;
            font-weight: 600;
            display: inline-block;
            margin: 2px 4px;
        }
        .source-card {
            background: #121215;
            border: 1px solid #27272a;
            border-left: 3px solid #3b82f6;
            border-radius: 0 8px 8px 0;
            padding: 1rem;
            margin-bottom: 0.75rem;
        }
        .source-page {
            color: #60a5fa;
            font-weight: 600;
            font-size: 0.85rem;
            margin-bottom: 0.3rem;
        }
        .source-text {
            color: #e4e4e7;
            font-size: 0.9rem;
            line-height: 1.5;
        }
        .error-box {
            margin-top: 1rem;
            background: rgba(239, 68, 68, 0.12);
            border: 1px solid rgba(248, 113, 113, 0.45);
            color: #fca5a5;
            padding: 0.85rem 1rem;
            border-radius: 8px;
            font-size: 0.9rem;
            line-height: 1.4;
        }
        .hidden { display: none; }
        .spinner {
            display: inline-block;
            width: 18px;
            height: 18px;
            border: 2px solid rgba(255,255,255,0.3);
            border-radius: 50%;
            border-top-color: #fff;
            animation: spin 0.8s linear infinite;
            vertical-align: middle;
            margin-right: 8px;
        }
        @keyframes spin { to { transform: rotate(360deg); } }
    </style>
</head>
<body>
    <div class="container">
        <div class="header">
            <h1>📄 PDF Reader</h1>
            <p>Upload your PDF document to ask questions, search content, and get answers with page citations.</p>
        </div>

        <div class="grid">
            <div class="sidebar">
                <div class="card">
                    <h2>⚙️ Settings</h2>
                    <div class="field">
                        <label for="apiKey">Gemini API Key __SERVER_KEY_STATUS__</label>
                        <input type="password" id="apiKey" placeholder="__API_KEY_PLACEHOLDER__" value="">
                        <span class="hint">Free key from <a href="https://aistudio.google.com/apikey" target="_blank" rel="noopener">Google AI Studio</a></span>
                    </div>
                    <div class="field">
                        <label for="model">Gemini Model</label>
                        <select id="model">
                            <option value="gemini-flash-latest" selected>gemini-flash-latest (Recommended)</option>
                            <option value="gemini-3.8-flash">gemini-3.8-flash</option>
                            <option value="gemini-3.6-flash">gemini-3.6-flash</option>
                            <option value="gemini-3.5-flash-lite">gemini-3.5-flash-lite</option>
                        </select>
                    </div>
                    <div class="field">
                        <label for="chunkSize">Chunk Size (chars): <span id="chunkSizeVal">1000</span></label>
                        <input type="range" id="chunkSize" min="400" max="1500" step="100" value="1000" oninput="document.getElementById('chunkSizeVal').innerText = this.value">
                    </div>
                    <div class="field">
                        <label for="topK">Chunks Retrieved: <span id="topKVal">5</span></label>
                        <input type="range" id="topK" min="3" max="10" step="1" value="5" oninput="document.getElementById('topKVal').innerText = this.value">
                    </div>
                </div>
            </div>

            <div class="main">
                <div class="card">
                    <h2>📁 Document Upload</h2>
                    <div class="dropzone" id="dropzone" onclick="document.getElementById('fileInput').click()">
                        <svg viewBox="0 0 24 24"><path d="M7 16a4 4 0 01-.88-7.903A5 5 0 1115.9 6L16 6a5 5 0 011 9.9M15 13l-3-3m0 0l-3 3m3-3v12" stroke-linecap="round" stroke-linejoin="round"/></svg>
                        <p id="uploadPrompt">Click or Drag PDF file here</p>
                        <span>Supports .pdf documents</span>
                        <input type="file" id="fileInput" accept=".pdf" class="hidden" onchange="uploadFile(this.files[0])">
                    </div>
                    <div id="uploadStatus" style="margin-top:10px; font-size:0.9rem; text-align:center;"></div>
                    <div id="metricsPanel" class="metrics-grid hidden">
                        <div class="metric-item">
                            <div class="metric-val" id="metaName">-</div>
                            <div class="metric-lbl">Document</div>
                        </div>
                        <div class="metric-item">
                            <div class="metric-val" id="metaPages">-</div>
                            <div class="metric-lbl">Pages</div>
                        </div>
                        <div class="metric-item">
                            <div class="metric-val" id="metaChunks">-</div>
                            <div class="metric-lbl">Chunks</div>
                        </div>
                    </div>
                </div>

                <div class="card hidden" id="queryCard">
                    <h2>💬 Ask a Question</h2>
                    <div class="field">
                        <input type="text" id="questionInput" placeholder="e.g., What are the key findings or main topics in this document?" onkeydown="if(event.key==='Enter') submitQuery()">
                    </div>
                    <button class="btn" id="submitBtn" onclick="submitQuery()">Ask PDF Reader</button>
                    <div id="queryError" class="error-box hidden"></div>

                    <div id="answerSection" class="hidden" style="margin-top: 1.5rem;">
                        <div style="background: #121215; border: 1px solid #27272a; border-radius: 10px; padding: 1.25rem;">
                            <h3 style="font-size: 1rem; color: #a1a1aa; margin-bottom: 0.75rem; text-transform: uppercase; font-weight: 600; letter-spacing: 0.05em;">Answer</h3>
                            <div id="answerText" style="font-size: 1rem; line-height: 1.6; color: #f4f4f5;"></div>
                        </div>

                        <details style="margin-top: 1rem;">
                            <summary style="cursor: pointer; color: #60a5fa; font-size: 0.9rem; font-weight: 500;">View Cited Sources & Context</summary>
                            <div id="sourcesContainer" style="margin-top: 0.75rem;"></div>
                        </details>
                    </div>
                </div>
            </div>
        </div>
    </div>

    <script>
        function escapeHtml(str) {
            return String(str)
                .replace(/&/g, '&amp;')
                .replace(/</g, '&lt;')
                .replace(/>/g, '&gt;')
                .replace(/"/g, '&quot;')
                .replace(/'/g, '&#39;');
        }

        async function uploadFile(file) {
            if (!file) return;
            const prompt = document.getElementById('uploadPrompt');
            const status = document.getElementById('uploadStatus');
            const metrics = document.getElementById('metricsPanel');
            const queryCard = document.getElementById('queryCard');
            const queryError = document.getElementById('queryError');

            prompt.innerHTML = `<span class="spinner"></span> Reading & Indexing ${escapeHtml(file.name)}...`;
            status.innerText = '';
            queryError.classList.add('hidden');

            const formData = new FormData();
            formData.append('file', file);
            formData.append('chunk_size', document.getElementById('chunkSize').value);

            try {
                const res = await fetch('/api/upload', { method: 'POST', body: formData });

                let data;
                const contentType = res.headers.get("content-type") || "";
                if (contentType.includes("application/json")) {
                    data = await res.json();
                } else {
                    const text = await res.text();
                    data = { detail: text || `Server returned status ${res.status}` };
                }

                if (res.ok) {
                    prompt.innerText = `📄 ${file.name}`;
                    document.getElementById('metaName').innerText = data.filename;
                    document.getElementById('metaPages').innerText = data.pages;
                    document.getElementById('metaChunks').innerText = data.chunks;
                    metrics.classList.remove('hidden');
                    queryCard.classList.remove('hidden');
                    status.innerHTML = `<span style="color:#4ade80;">✓ Indexed successfully in ${data.elapsed_sec ?? '0.05'}s.</span>`;
                } else {
                    prompt.innerText = 'Click or Drag PDF file here';
                    status.innerHTML = `<span style="color:#f87171;">⚠️ ${escapeHtml(data.detail || 'Failed to upload PDF')}</span>`;
                }
            } catch (err) {
                prompt.innerText = 'Click or Drag PDF file here';
                status.innerHTML = `<span style="color:#f87171;">⚠️ Connection error: ${escapeHtml(err.message)}</span>`;
            }
        }

        async function submitQuery() {
            const question = document.getElementById('questionInput').value.trim();
            const apiKey = document.getElementById('apiKey').value.trim();
            const model = document.getElementById('model').value;
            const topK = document.getElementById('topK').value;
            const submitBtn = document.getElementById('submitBtn');
            const answerSection = document.getElementById('answerSection');
            const answerText = document.getElementById('answerText');
            const sourcesContainer = document.getElementById('sourcesContainer');
            const queryError = document.getElementById('queryError');

            if (!question) return;

            submitBtn.disabled = true;
            submitBtn.innerHTML = `<span class="spinner"></span> Querying Gemini...`;
            answerSection.classList.add('hidden');
            queryError.classList.add('hidden');
            queryError.innerText = '';

            try {
                const formData = new FormData();
                formData.append('question', question);
                formData.append('api_key', apiKey);
                formData.append('model', model);
                formData.append('top_k', topK);

                const res = await fetch('/api/query', { method: 'POST', body: formData });

                let data;
                const contentType = res.headers.get("content-type") || "";
                if (contentType.includes("application/json")) {
                    data = await res.json();
                } else {
                    const text = await res.text();
                    data = { detail: text || `Server returned status ${res.status}` };
                }

                if (res.ok) {
                    let parsedMarkdown = (typeof marked !== 'undefined' && marked.parse)
                        ? marked.parse(data.answer)
                        : escapeHtml(data.answer);
                    let formatted = parsedMarkdown.replace(/\((?:p\.|page\s+)(\d+)\)|\[(?:p\.|page\s+)(\d+)\]/gi, (match, p1, p2) => {
                        const page = p1 || p2;
                        return `<span class="page-tag">Page ${page}</span>`;
                    });

                    answerText.innerHTML = formatted;

                    sourcesContainer.innerHTML = data.sources.map(s => `
                        <div class="source-card">
                            <div class="source-page">Page ${escapeHtml(s.page)}</div>
                            <div class="source-text">${escapeHtml(s.text)}</div>
                        </div>
                    `).join('');

                    answerSection.classList.remove('hidden');
                } else {
                    queryError.innerText = `⚠️ ${data.detail || 'Failed to query Gemini'}`;
                    queryError.classList.remove('hidden');
                }
            } catch (err) {
                queryError.innerText = `⚠️ ${err.message}`;
                queryError.classList.remove('hidden');
            } finally {
                submitBtn.disabled = false;
                submitBtn.innerText = 'Ask PDF Reader';
            }
        }

        const dropzone = document.getElementById('dropzone');
        dropzone.addEventListener('dragover', (e) => { e.preventDefault(); dropzone.style.borderColor = '#3b82f6'; });
        dropzone.addEventListener('dragleave', (e) => { e.preventDefault(); dropzone.style.borderColor = '#27272a'; });
        dropzone.addEventListener('drop', (e) => {
            e.preventDefault();
            dropzone.style.borderColor = '#27272a';
            if (e.dataTransfer.files.length) uploadFile(e.dataTransfer.files[0]);
        });
    </script>
</body>
</html>
"""


@app.get("/", response_class=HTMLResponse)
def index():
    has_server_key = bool(get_server_api_key())
    if has_server_key:
        status_badge = '<span style="font-size:0.75rem; color:#4ade80; font-weight:normal;">(Default Active on Server)</span>'
        placeholder = "Leave empty to use default server key"
    else:
        status_badge = '<span style="font-size:0.75rem; color:#fbbf24; font-weight:normal;">(Enter Key Below)</span>'
        placeholder = "Paste your AIza... Gemini API key"

    html = HTML_TEMPLATE.replace("__SERVER_KEY_STATUS__", status_badge)
    html = html.replace("__API_KEY_PLACEHOLDER__", placeholder)
    return html


@app.post("/api/upload")
async def handle_upload(file: UploadFile = File(...), chunk_size: int = Form(1000)):
    if not file.filename or not file.filename.lower().endswith(".pdf"):
        raise HTTPException(status_code=400, detail="Only PDF files are supported.")

    try:
        started_at = time.perf_counter()
        content = await file.read()
        page_count, chunks = extract_chunks(content, chunk_size=chunk_size)
        if not chunks:
            raise HTTPException(
                status_code=400,
                detail="No extractable text found in this PDF (scanned/image-only PDFs are not supported).",
            )

        retriever = BM25Retriever(chunks)
        STORED_DOCUMENT["filename"] = file.filename
        STORED_DOCUMENT["pages"] = page_count
        STORED_DOCUMENT["chunks"] = chunks
        STORED_DOCUMENT["retriever"] = retriever
        elapsed_sec = round(time.perf_counter() - started_at, 2)

        return {
            "filename": file.filename,
            "pages": page_count,
            "chunks": len(chunks),
            "elapsed_sec": elapsed_sec,
        }
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/api/query")
def handle_query(
    question: str = Form(...),
    api_key: str = Form(""),
    model: str = Form(DEFAULT_GEMINI_MODEL),
    top_k: int = Form(5),
):
    resolved_api_key = api_key.strip().strip('"').strip("'") or get_server_api_key()
    if not resolved_api_key:
        raise HTTPException(
            status_code=400,
            detail="Please enter your Gemini API Key in Settings (get a free key at aistudio.google.com/apikey).",
        )

    if not STORED_DOCUMENT["retriever"]:
        raise HTTPException(status_code=400, detail="Please upload a PDF document first.")

    try:
        retriever = STORED_DOCUMENT["retriever"]
        clamped_top_k = max(1, min(int(top_k), 15))
        top_chunks = retriever.search(question, top_k=clamped_top_k)
        answer = ask_gemini(question, top_chunks, resolved_api_key, model=model)
        sources = [{"page": c["page"], "text": c["text"]} for c in top_chunks]
        return {
            "answer": answer,
            "sources": sources,
        }
    except Exception as e:
        err_lower = str(e).lower()
        if (
            "api_key_invalid" in err_lower
            or "api key not valid" in err_lower
            or "unauthenticated" in err_lower
            or "permission_denied" in err_lower
            or "401" in err_lower
            or "403" in err_lower
        ):
            raise HTTPException(
                status_code=401,
                detail="Invalid Gemini API key. Check GEMINI_API_KEY in Render Environment or paste a valid key from aistudio.google.com/apikey in Settings.",
            )
        if "resource_exhausted" in err_lower or "429" in err_lower or "quota" in err_lower:
            raise HTTPException(
                status_code=429,
                detail="Gemini API rate limit reached. Please wait a moment and try again.",
            )
        if "503" in err_lower or "unavailable" in err_lower or "high demand" in err_lower:
            raise HTTPException(
                status_code=503,
                detail="Gemini models are temporarily experiencing high demand. Please try again in a few seconds.",
            )
        raise HTTPException(status_code=500, detail=str(e))


if __name__ == "__main__":
    port = int(os.environ.get("PORT", 7860))
    uvicorn.run("app:app", host="0.0.0.0", port=port)
