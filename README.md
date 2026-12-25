# learnWithBot — Conversational Python Study Companion

**Ask in plain words. Learn Python clearly.**

`learnWithBot` (upgraded from PyPal) is a conversational Python study companion that pairs fast, verified local knowledge-base retrieval (`TF-IDF` + `all-MiniLM-L6-v2` on CPU) with multi-turn follow-up resolution, Python traceback/error diagnosis, SSE response streaming, and an optional grounded local-LLM (Ollama) synthesis tier.

---

## Key Capabilities

1. **`kb_exact` (Verified KB Card):** High-confidence matches return curated Python 3.11+ explanations, runnable code examples, level/version pills, official `docs.python.org/3/` links, and clickable related topics (`159` verified entries).
2. **`debug_traceback` (Code & Error Diagnosis):** Detects Python tracebacks, exception classes (`KeyError`, `UnboundLocalError`, `TypeError`, etc.), fenced code, or pasted snippets (`code_snippet`) and routes directly to matching error diagnoses and fixes.
3. **`synthesized` (Optional Grounded Local-LLM Fallback):** When enabled (`KB + Local LLM` toggle or `LEARNWITHBOT_LLM_ENABLED=true`), uncovered Python topics or explicit *"Ask AI to synthesize anyway"* requests query local Ollama grounded on the top retrieved KB entries, explicitly badged as `Generated from context (not directly in verified KB)`. Degrades cleanly when Ollama is offline.
4. **Multi-Turn Context (`QueryContextualizer`):** Uses bounded conversation history (last 8 turns) to resolve quick actions (`Explain more`, `Show example`, `Edge cases`, `Quiz me`) and rewrite anaphoric follow-ups (e.g., *"how do I sort it?"* → *"Lists (What is a list in Python?): how do I sort it?"*).
5. **SSE Streaming (`POST /api/chat/stream`):** Streams `status` (`searching_kb`, `analyzing_traceback`, `synthesizing`), `meta`, incremental `delta` tokens, and `done` payloads with client cancellation (`Stop generating`).
6. **Honest Guardrails & Active Learning:** Runs a pre-match off-topic and non-Python language guard (`off_topic` for queries like `"what are data typed in cpp"` without Python signals), filters low-scoring `not_found` suggestions (`min_suggestion_score`), keeps `TextPreprocessor` strictly for TF-IDF while sending raw unmutated prompts to `all-MiniLM-L6-v2` and LLMs, and clusters opt-in missed queries via `backend/scripts/triage_misses.py`.

---

## Architecture & Repository Layout

See [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) for the full system specification, decision pipeline, SSE streaming sequence, and module inventory.

```mermaid
flowchart LR
    UI["React + Vite + TS UI"] -->|REST / SSE| API["FastAPI (/api/chat, /api/chat/stream)"]
    API --> Guard["Pre-Match Language & Off-Topic Guard"]
    Guard --> Ctx["Multi-Turn QueryContextualizer + Traceback Analyzer"]
    Ctx --> Sparse["TextPreprocessor + TF-IDF (0.35)"]
    Ctx --> Dense["Raw Prompt + all-MiniLM-L6-v2 (0.65)"]
    Sparse --> Gate["Confidence & Margin Gate"]
    Dense --> Gate
    Gate -->|kb_exact / debug_traceback / clarify / not_found| KB["159-Entry Verified Python KB"]
    Gate -->|optional synthesized fallback| Ollama["Local Ollama (CPU/iGPU)"]
```

```text
backend/
  app/
    config.py                 # Env config (LEARNWITHBOT_* with PYPAL_* fallbacks)
    main.py                   # FastAPI app, startup loading, CORS
    routes.py                 # /api/health, /api/chat, /api/chat/stream, /api/topics, /api/sandbox/run
    schemas.py                # Pydantic request/response & streaming schemas
    services/
      preprocess.py           # Syntax-safe TextPreprocessor (used strictly for TF-IDF)
      matcher.py              # TF-IDF (word+char), Semantic (raw text), and Hybrid matching
      context.py              # Multi-turn QueryContextualizer
      traceback_analyzer.py   # Traceback / exception / code snippet detector
      llm_client.py           # Ollama HTTP & streaming client + grounded prompt builder
      sandbox.py              # Disabled-by-default isolated subprocess Python runner
      chatbot.py              # Multi-mode orchestration & SSE event generator
  data/
    knowledge_base.json       # 159 verified Python 3.11+ entries
    eval/                     # validation.json (60), test.json (115), evaluation_report.json
    index/                    # Precomputed tfidf_index.pkl & semantic_embeddings.npz
  scripts/
    build_index.py            # Precomputes TF-IDF + raw semantic embeddings
    evaluate.py               # Threshold tuning & A/B/C comparison
    triage_misses.py          # Clusters opt-in unanswered.jsonl into draft KB skeletons
  tests/                      # pytest suite (175 tests)
frontend/src/
  api/client.ts               # REST + SSE streamChatQuestion client
  components/                 # CodeBlock, MessageBubble, TopicSidebar
  pages/ChatPage.tsx          # Streaming chat workspace + traceback drawer + mode toggles
  utils/storage.ts            # learnwithbot_* localStorage with pypal_* migration
run.sh                        # One-command Linux/macOS launcher
```

---

## Evaluation Results (Held-Out `test.json`, 115 Unseen Questions)

With `TextPreprocessor` restricted strictly to TF-IDF and raw unmutated text passed to `all-MiniLM-L6-v2` (thresholds tuned on `validation.json`):

| Approach | Tuned Thresholds (`ans` / `clar` / `margin`) | Top-1 Acc | Top-3 Acc | Exact Answer | Wrong Answer | Correct Rejection | False Rejection | Ambiguous | Mean Latency |
|---|---|---|---|---|---|---|---|---|---|
| A. TF-IDF (Baseline) | `0.42 / 0.28 / 0.04` | 82.7% | 94.7% | 46.7% | 0.0% | 76.7% | 22.7% | 80.0% | 6.60 ms |
| B. Semantic (`all-MiniLM-L6-v2`) | `0.54 / 0.46 / 0.02` | 88.0% | 98.7% | 78.7% | 2.9% | 83.3% | 4.0% | 60.0% | 10.53 ms |
| **C. Hybrid (Default)** | `0.42 / 0.34 / 0.06` (`sem>=0.46`) | **98.7%** | **100.0%** | **82.7%** | **0.9%** | **83.3%** | **1.3%** | **100.0%** | **10.22 ms** |

*(Note: Hybrid achieves 98.7% Top-1, 100% Top-3, 100% Ambiguous handling, and 0.9% Wrong Answer Rate across 115 unseen test queries; 1 remaining typo clarifies instead of auto-answering, and 1 uncovered descriptor query collides with `sets_001` due to `__get__`/`__set__` overlap.)*

---

## Environment Configuration

| Variable | Legacy Fallback | Default | Purpose |
|---|---|---|---|
| `LEARNWITHBOT_ENABLE_SEMANTIC` | `PYPAL_ENABLE_SEMANTIC` | `true` | Load `all-MiniLM-L6-v2` on CPU |
| `LEARNWITHBOT_APPROACH` | `PYPAL_APPROACH` | `hybrid` | Default approach (`tfidf`, `semantic`, `hybrid`) |
| `LEARNWITHBOT_LLM_PROVIDER` | — | `ollama` | Local LLM provider (`ollama` or `none`) |
| `LEARNWITHBOT_LLM_ENABLED` | — | `false` | Enable server-wide LLM fallback by default |
| `LEARNWITHBOT_OLLAMA_URL` | — | `http://127.0.0.1:11434` | Ollama HTTP endpoint |
| `LEARNWITHBOT_OLLAMA_MODEL` | — | `qwen2.5-coder:3b` | Ollama model name |
| `LEARNWITHBOT_ENABLE_SANDBOX` | — | `false` | Enable `/api/sandbox/run` isolated subprocess runner |

---

## Setup & Running

### Quick Start (Linux / macOS)

```bash
./run.sh
```

Open `http://127.0.0.1:5173`. Press `Ctrl+C` to stop both servers cleanly.

### Windows PowerShell

```powershell
# Backend setup
cd backend
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
python scripts\build_index.py
pytest -v

# Start backend (Terminal 1)
uvicorn app.main:app --host 127.0.0.1 --port 8000

# Start frontend (Terminal 2)
cd ..\frontend
npm install
npm run dev -- --host 127.0.0.1 --port 5173
```

### Evaluation & Active-Learning CLI

```bash
cd backend
PYTHONPATH=. .venv/bin/python scripts/evaluate.py
PYTHONPATH=. .venv/bin/python scripts/triage_misses.py --output data/eval/draft_kb_entries.json
```

---

## Screenshots

| Desktop (Light Mode) | Desktop (Dark Mode) | Mobile (390×844) |
|---|---|---|
| ![learnWithBot Desktop Light](docs/screenshots/desktop_light_chat.png) | ![learnWithBot Desktop Dark](docs/screenshots/desktop_dark_clarify.png) | ![learnWithBot Mobile](docs/screenshots/mobile_chat.png) |

---

## Limitations & Future Work

- **Local LLM availability:** Synthesized fallback requires a running local Ollama instance with the configured model pulled; when offline, `learnWithBot` degrades gracefully to verified KB suggestions.
- **In-browser code execution:** Server-side `sandbox.py` is disabled by default; future work could add client-side WebAssembly Python (Pyodide) execution inside a Web Worker.
- **Two-stage re-ranking:** Adding a cross-encoder re-ranker on top-10 hybrid candidates would further separate advanced uncovered Python internals (`descriptors`, `metaclasses`) from core KB entries.
