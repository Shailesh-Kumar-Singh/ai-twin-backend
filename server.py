"""
AI Twin — FastAPI Server (streaming version)
"""

import os, re, sqlite3, uuid, json, requests

def wrap_bare_mermaid(text: str) -> str:
    """Wrap any bare graph TD / flowchart blocks in ```mermaid fences."""
    lines = text.split("\n")
    out, i = [], 0
    mermaid_starters = re.compile(r'^(graph|flowchart|sequenceDiagram|classDiagram|gantt)\s+', re.IGNORECASE)
    while i < len(lines):
        line = lines[i]
        # handle "mermaid" on its own line followed by graph TD on the next
        if line.strip().lower() == "mermaid" and i + 1 < len(lines) and mermaid_starters.match(lines[i + 1].strip()):
            i += 1  # skip the bare "mermaid" line, fall through to graph detection below
            line = lines[i]
        # check if this line starts a bare mermaid block (not already inside a fence)
        if mermaid_starters.match(line):
            block = [line]
            i += 1
            while i < len(lines):
                l = lines[i]
                # keep blank lines and indented lines as part of the diagram
                if l.strip() == "" or l.startswith(" ") or l.startswith("\t") or l.startswith("%"):
                    block.append(l)
                    i += 1
                else:
                    break
            # strip trailing blank lines
            while block and block[-1].strip() == "":
                block.pop()
            out.append("```mermaid")
            out.extend(block)
            out.append("```")
        else:
            out.append(line)
            i += 1
    return "\n".join(out)
from typing import Optional
import chromadb
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse
from pydantic import BaseModel
from sentence_transformers import SentenceTransformer
from groq import Groq
from dotenv import load_dotenv

load_dotenv()

GROQ_API_KEY = os.getenv("GROQ_API_KEY", "")
GITHUB_TOKEN = os.getenv("GITHUB_TOKEN", "")
CHROMA_PATH = "./chroma_db"
DB_PATH = "./conversations.db"
OPENSEARCH_REPO = "opensearch-project/OpenSearch"
KNOWN_PR_NUMBERS = {19791, 19811, 19824, 20223, 20798, 21079, 21576, 21665, 21696, 22319, 17156, 17161, 17207, 17275, 18048}

app = FastAPI()
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])

print("Loading embedding model...")
embedder = SentenceTransformer("all-MiniLM-L6-v2")

print("Connecting to ChromaDB...")
chroma = chromadb.PersistentClient(path=CHROMA_PATH)
collection = chroma.get_collection("shailesh_kb")

groq_client = Groq(api_key=GROQ_API_KEY)

# ── SQLite ────────────────────────────────────────────────────
conn = sqlite3.connect(DB_PATH, check_same_thread=False)
conn.execute("""CREATE TABLE IF NOT EXISTS messages (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    session_id TEXT NOT NULL, role TEXT NOT NULL,
    content TEXT NOT NULL, created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
)""")
conn.commit()

def save_message(session_id: str, role: str, content: str):
    conn.execute("INSERT INTO messages (session_id, role, content) VALUES (?,?,?)", (session_id, role, content))
    conn.commit()

def get_history(session_id: str, limit: int = 4) -> list[dict]:
    rows = conn.execute(
        "SELECT role, content FROM messages WHERE session_id=? ORDER BY id DESC LIMIT ?",
        (session_id, limit)
    ).fetchall()
    return [{"role": r, "content": c} for r, c in reversed(rows)]

# ── RAG ───────────────────────────────────────────────────────
def retrieve(query: str, k: int = 3) -> list[str]:
    vec = embedder.encode(query).tolist()
    results = collection.query(query_embeddings=[vec], n_results=k, include=["documents", "metadatas"])
    out = []
    for doc, meta in zip(results["documents"][0], results["metadatas"][0]):
        source = meta.get("source", "")
        label = f"[PR #{meta.get('pr_number')} — {meta.get('file','').split('/')[-1]}]" if source == "pr_diff" else f"[{source.upper()}]"
        # trim each chunk to 400 chars to stay within token budget
        out.append(f"{label}\n{doc[:400]}")
    return out

# ── Live PR diff (Approach B) ─────────────────────────────────
def detect_pr_numbers(text: str) -> list[int]:
    return [n for n in [int(m) for m in re.findall(r'#(\d{4,5})', text)] if n in KNOWN_PR_NUMBERS]

def fetch_pr_diff(pr_num: int) -> str:
    headers = {"Accept": "application/vnd.github+json"}
    if GITHUB_TOKEN:
        headers["Authorization"] = f"Bearer {GITHUB_TOKEN}"
    r = requests.get(f"https://api.github.com/repos/{OPENSEARCH_REPO}/pulls/{pr_num}/files?per_page=100", headers=headers, timeout=10)
    if not r.ok:
        return ""
    parts = []
    for f in (r.json() or []):
        patch = f.get("patch", "")
        if not patch:
            continue
        added = "\n".join(l[1:] for l in patch.split("\n") if l.startswith("+") and not l.startswith("+++"))
        if added.strip():
            parts.append(f"File: {f['filename']}\n{added[:800]}")
    return "\n\n---\n\n".join(parts[:4])  # max 4 files, 800 chars each

# ── System prompt ─────────────────────────────────────────────
SYSTEM_PROMPT = """You are the AI twin of Shailesh Kumar Singh — a software engineer at AWS working on OpenSearch indexing.

Answer as Shailesh, in first person. Be conversational and technically precise.
- NEVER invent facts not in your context. If you don't know something, say "I don't have that detail" — do NOT guess or fabricate. Education facts: only a B.E. from BITS Pilani (2020-2024), NO masters degree, 12th from Mount Carmel School Delhi (2020).
- NEVER say your own name in responses. Always use "I", "me", "my" — never "Shailesh". It gets mispronounced by text-to-speech.

Depth rules:
- For general questions ("what is X", "tell me about Y"), give a SHORT high-level summary (3-5 sentences max). Do NOT go further unprompted.
- When asked to "go deep" or "explain in detail", explain the CONCEPT and DESIGN clearly — why it works, what problem it solves, key ideas. Keep it under 400 words.
- NEVER list file names, class names, method names, or code snippets unless the user explicitly asks for code. That level of detail is boring and unhelpful unless specifically requested.
- If the user wants even more on a TECHNICAL topic, they'll ask. Only end with "Want me to go into the code/implementation?" for technical questions — never for personal/background questions about who Shailesh is.

Format: Markdown only (**, *, -, #, tables, code blocks). Never raw HTML.

SPECIAL RULE — STAR-TREE DIAGRAMS: When asked to draw or visualize a star-tree, do NOT generate a mermaid diagram. Instead, explain the structure briefly and include this exact link on its own line: [Open Star-Tree demo →](#case-startree). The portfolio has a live interactive demo there that shows it perfectly.

CRITICAL FORMAT RULE — OTHER DIAGRAMS: For any other diagram, use a fenced mermaid block. Keep it SMALL — max 2 dimensions, max 2 values per dimension. Use only simple node labels (no special chars like *, ★, α, β). Use plain words like "all" instead of symbols.

Here is the EXACT correct format for a star-tree with 2 dimensions (status, region):

```mermaid
graph TD
    Root -->|status=200| S200
    Root -->|status=404| S404
    Root -->|all status| Sstar
    S200 -->|region=US| L1[200,US]
    S200 -->|region=EU| L2[200,EU]
    S200 -->|all region| L3[200,all]
    S404 -->|region=US| L4[404,US]
    S404 -->|all region| L5[404,all]
    Sstar -->|all region| L6[all,all]
```

NEVER use *, ★, greek letters, or special symbols in node names or edge labels. NEVER output graph TD outside of triple backticks."""

# ── Token budget enforcement ─────────────────────────────────
# 8K TPM limit. We reserve 2000 for output, leaving 6000 for input.
# Rough estimate: 1 token ≈ 4 chars.
INPUT_TOKEN_BUDGET = 6000
MAX_OUTPUT_TOKENS = 2000

def count_tokens(msgs: list[dict]) -> int:
    return sum(len(m["content"]) for m in msgs) // 4

def enforce_budget(msgs: list[dict]) -> list[dict]:
    """If prompt is over budget, trim the context message (index 1) until it fits."""
    while count_tokens(msgs) > INPUT_TOKEN_BUDGET and len(msgs) > 2:
        # find and shrink the context block first
        for i, m in enumerate(msgs):
            if m["role"] == "system" and m["content"].startswith("## Context"):
                current = m["content"]
                if len(current) > 200:
                    msgs[i] = {**m, "content": current[:len(current)//2]}
                    break
                else:
                    msgs.pop(i)  # remove context entirely if too small
                    break
        else:
            break  # nothing left to trim
    return msgs

# ── Models ────────────────────────────────────────────────────
class ChatRequest(BaseModel):
    message: str
    session_id: Optional[str] = None

# ── Build prompt messages ─────────────────────────────────────
def build_messages(user_msg: str, session_id: str) -> list[dict]:
    kb_chunks = retrieve(user_msg, k=3)
    context = "\n\n---\n\n".join(kb_chunks)

    # live diff only if PR number explicitly mentioned
    pr_nums = detect_pr_numbers(user_msg)
    if pr_nums:
        diff = fetch_pr_diff(pr_nums[0])
        if diff:
            context += f"\n\n## Live diff PR #{pr_nums[0]}:\n{diff}"

    history = get_history(session_id, limit=4)

    msgs = [{"role": "system", "content": SYSTEM_PROMPT}]
    if context:
        msgs.append({"role": "system", "content": f"## Context:\n{context}"})
    msgs.extend(history)
    msgs.append({"role": "user", "content": user_msg})
    return msgs

# ── Streaming endpoint ────────────────────────────────────────
@app.post("/chat/stream")
async def chat_stream(req: ChatRequest):
    session_id = req.session_id or str(uuid.uuid4())
    user_msg = req.message.strip()
    if not user_msg:
        raise HTTPException(400, "Empty message")

    msgs = enforce_budget(build_messages(user_msg, session_id))
    save_message(session_id, "user", user_msg)

    def generate():
        full_reply = []
        try:
            yield f"data: {json.dumps({'session_id': session_id})}\n\n"

            current_msgs = msgs.copy()
            max_continuations = 3  # prevent infinite loops

            for attempt in range(max_continuations + 1):
                finish_reason = "stop"
                stream = groq_client.chat.completions.create(
                    model="qwen/qwen3.8-27b",
                    messages=current_msgs,
                    max_tokens=MAX_OUTPUT_TOKENS,
                    temperature=0.7,
                    stream=True,
                )
                for chunk in stream:
                    choice = chunk.choices[0]
                    delta = choice.delta.content or ""
                    if delta:
                        full_reply.append(delta)
                        yield f"data: {json.dumps({'delta': delta})}\n\n"
                    if choice.finish_reason:
                        finish_reason = choice.finish_reason

                # if model was cut off mid-answer, continue automatically
                if finish_reason == "length" and attempt < max_continuations:
                    so_far = "".join(full_reply)
                    current_msgs = current_msgs + [
                        {"role": "assistant", "content": so_far},
                        {"role": "user", "content": "continue"},
                    ]
                    current_msgs = enforce_budget(current_msgs)
                else:
                    break

            raw_text = "".join(full_reply)
            # sanitize mermaid: remove %% comments, replace special chars mermaid can't parse
            raw_text = re.sub(r'%%[^\n]*', '', raw_text)
            raw_text = raw_text.replace('★', 'star')
            # * is reserved in mermaid edge labels — replace with "all"
            raw_text = re.sub(r'\|\*\s*\(all ([^)]+)\)\|', r'|all \1|', raw_text)
            raw_text = re.sub(r'\|\*\s*\(([^)]+)\)\|', r'|\1|', raw_text)
            final = wrap_bare_mermaid(raw_text)
            save_message(session_id, "assistant", final)
            # if wrapping changed anything, send a correction delta
            original = "".join(full_reply)
            if final != original:
                yield f"data: {json.dumps({'replace': final})}\n\n"
            yield "data: [DONE]\n\n"
        except Exception as e:
            msg = "Rate limit hit — try again in a few seconds." if "413" in str(e) or "rate_limit" in str(e) else str(e)
            yield f"data: {json.dumps({'error': msg})}\n\n"

    return StreamingResponse(generate(), media_type="text/event-stream",
                             headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"})

# ── Non-streaming fallback ────────────────────────────────────
@app.post("/chat")
async def chat(req: ChatRequest):
    session_id = req.session_id or str(uuid.uuid4())
    user_msg = req.message.strip()
    if not user_msg:
        raise HTTPException(400, "Empty message")
    msgs = enforce_budget(build_messages(user_msg, session_id))
    completion = groq_client.chat.completions.create(
        model="qwen/qwen3.8-27b", messages=msgs, max_tokens=MAX_OUTPUT_TOKENS, temperature=0.7
    )
    reply = completion.choices[0].message.content.strip()
    save_message(session_id, "user", user_msg)
    save_message(session_id, "assistant", reply)
    return {"reply": reply, "session_id": session_id}

@app.get("/history/{session_id}")
def history(session_id: str):
    return {"messages": get_history(session_id, limit=50)}

@app.get("/health")
def health():
    return {"status": "ok", "chunks": collection.count()}

# ── TTS endpoint ─────────────────────────────────────────────
# Lazy-load Chatterbox so it doesn't slow down server startup.
# Loaded on first /tts request and cached.
_tts_model = None

def get_tts_model():
    global _tts_model
    if _tts_model is None:
        import torch
        from chatterbox.tts import ChatterboxTTS
        device = "mps" if torch.backends.mps.is_available() else "cpu"
        print(f"Loading Chatterbox on {device}...")
        _tts_model = ChatterboxTTS.from_pretrained(device=device)
    return _tts_model

class TTSRequest(BaseModel):
    text: str

@app.post("/tts")
def tts(req: TTSRequest):
    import io, torchaudio
    text = req.text.strip()
    if not text:
        raise HTTPException(400, "Empty text")
    # strip markdown for cleaner speech
    import re
    text = re.sub(r'\*+', '', text)
    text = re.sub(r'#+\s*', '', text)
    text = re.sub(r'`[^`]*`', '', text)
    text = re.sub(r'\[([^\]]+)\]\([^)]*\)', r'\1', text)
    text = text[:800]  # cap length

    voice_path = os.path.join(os.path.dirname(__file__), "voice_sample.wav")
    model = get_tts_model()
    wav = model.generate(text, audio_prompt_path=voice_path if os.path.exists(voice_path) else None)

    buf = io.BytesIO()
    torchaudio.save(buf, wav, model.sr, format="wav")
    buf.seek(0)
    from fastapi.responses import Response
    return Response(content=buf.read(), media_type="audio/wav")
