# learnWithBot — System Architecture

This document describes the end-to-end architecture of **learnWithBot**, covering the React frontend, FastAPI API layer, multi-mode conversation pipeline, dual-path NLP retrieval engine, confidence gating, SSE streaming, and optional local-LLM / sandbox integrations.

---

## 1. High-Level System Architecture

```mermaid
flowchart TD
    User["User Browser (React 19 + Vite + TypeScript + Tailwind CSS v4)"]
    Storage["localStorage (learnwithbot_* with pypal_* migration)"]

    subgraph Frontend["Frontend (frontend/src/)"]
        ChatPage["ChatPage.tsx (Streaming UI, Code/Traceback Drawer, Mode Toggle)"]
        Sidebar["TopicSidebar.tsx (159-Entry Search and Level Filter)"]
        Bubble["MessageBubble.tsx + CodeBlock.tsx (Safe JSX + Prism Highlighting)"]
        Client["api/client.ts (REST + SSE Fetch Stream + AbortController)"]
    end

    subgraph Backend["FastAPI Backend (backend/app/)"]
        Routes["routes.py (/api/health, /api/chat, /api/chat/stream, /api/topics, /api/sandbox/run)"]
        Bot["ChatbotService (chatbot.py)"]
        Guard["Pre-Match Guard (_looks_off_topic + _OTHER_LANGUAGE_RE)"]
        Context["QueryContextualizer (context.py, last 8 turns)"]
        TB["Traceback Analyzer (traceback_analyzer.py)"]
        Sandbox["Isolated Subprocess Runner (sandbox.py, opt-in)"]
    end

    subgraph Retrieval["Dual-Path Retrieval Engine (matcher.py)"]
        Pre["TextPreprocessor (preprocess.py: syntax protection, Damerau-Levenshtein d<=1)"]
        TFIDF["Approach A: TF-IDF (word 1-2 + char_wb 3-5)"]
        Raw["Raw Unmutated Query"]
        Sem["Approach B: Sentence Embeddings (all-MiniLM-L6-v2 on CPU)"]
        Hybrid["Approach C: Hybrid Blend (0.35 * TF-IDF + 0.65 * Semantic)"]
        Gate["Confidence & Margin Gate (answer_score, clarify_score, min_margin, semantic/sparse floors)"]
    end

    subgraph Data["Local Data & Artifacts (backend/data/)"]
        KB["knowledge_base.json (159 verified Python 3.11+ entries)"]
        Idx["index/ (tfidf_index.pkl, semantic_embeddings.npz)"]
        Logs["logs/unanswered.jsonl (opt-in only)"]
    end

    Ollama["Local Ollama Server (Optional: 127.0.0.1:11434)"]

    User <--> ChatPage
    ChatPage <--> Storage
    ChatPage --> Bubble
    Sidebar --> Client
    ChatPage --> Client
    Client <-->|JSON / SSE| Routes
    Routes --> Bot
    Routes -->|403 unless enabled| Sandbox
    Bot --> Guard
    Bot --> Context
    Bot --> TB
    Bot --> Gate
    Context --> Pre
    Context --> Raw
    Pre --> TFIDF
    Raw --> Sem
    TFIDF --> Hybrid
    Sem --> Hybrid
    Hybrid --> Gate
    KB --> Retrieval
    Idx --> Retrieval
    Gate -->|opt-in miss| Logs
    Bot -->|synthesized fallback| Ollama
```

---

## 2. Multi-Mode Request Decision Pipeline

Every request to `POST /api/chat` or `POST /api/chat/stream` passes through `ChatbotService._prepare_response()` in strict order so off-topic queries never leak into KB cards and verified KB entries are never overwritten by LLM guesses:

```mermaid
flowchart TD
    In["Incoming ChatRequest (question, code_snippet, history, allow_llm, force_synthesize)"]
    Val{"Empty or over length limit?"}
    Greet{"Greeting or thanks?"}
    OffTopic{"_looks_off_topic() or non-Python language without Python signal?"}
    Ctx["QueryContextualizer.resolve() (last 8 turns / last_topic_id)"]
    Quick{"Quick action: example, explain, edge_cases, quiz?"}
    TB{"Traceback, exception, or code_snippet detected?"}
    TBMatch["Match EXCEPTION_TO_ENTRY_ID or hybrid error query"]
    Match["MatchingEngine.match() (Hybrid default: 0.35 TF-IDF + 0.65 Semantic)"]
    Force{"force_synthesize and allow_llm?"}
    Low{"score < clarify_score?"}
    Ambig{"score < answer_score, tight margin, or semantic/sparse guardrail?"}

    OutInvalid["mode: invalid"]
    OutGreet["mode: greeting"]
    OutOff["mode: off_topic"]
    OutKB["mode: kb_exact (source: verified_kb)"]
    OutTB["mode: debug_traceback (source: error_diagnosis)"]
    OutClarify["mode: clarify (2-3 topic options)"]
    OutSynth["mode: synthesized (Ollama grounded on top-3 KB entries)"]
    OutNotFound["mode: not_found (filtered suggestions >= min_suggestion_score)"]

    In --> Val
    Val -->|Yes| OutInvalid
    Val -->|No| Greet
    Greet -->|Yes| OutGreet
    Greet -->|No| OffTopic
    OffTopic -->|Yes| OutOff
    OffTopic -->|No| Ctx
    Ctx --> Quick
    Quick -->|Yes| OutKB
    Quick -->|No| TB
    TB -->|Yes| TBMatch
    TBMatch -->|KB match| OutTB
    TBMatch -->|No KB match + allow_llm| OutSynth
    TB -->|No| Match
    Match --> Force
    Force -->|Yes| OutSynth
    Force -->|No| Low
    Low -->|Yes + allow_llm| OutSynth
    Low -->|Yes + KB only| OutNotFound
    Low -->|No| Ambig
    Ambig -->|Yes| OutClarify
    Ambig -->|No| OutKB
```

---

## 3. SSE Streaming Lifecycle (`POST /api/chat/stream`)

```mermaid
sequenceDiagram
    participant UI as ChatPage.tsx
    participant API as FastAPI /api/chat/stream
    participant Bot as ChatbotService
    participant LLM as OllamaClient (optional)

    UI->>API: POST /api/chat/stream (AbortSignal attached)
    API->>Bot: stream_answer(...)
    Bot-->>UI: event: status {"stage": "searching_kb" | "analyzing_traceback" | "synthesizing"}
    alt Verified KB / Traceback / Clarify / Off-topic
        Bot-->>UI: event: meta {mode, source, source_badge, code, related, suggestions}
        loop Word chunks
            Bot-->>UI: event: delta {"text": "..."}
        end
        Bot-->>UI: event: done {full ChatResponse}
    else Grounded Local LLM Synthesis (allow_llm=true)
        Bot-->>UI: event: meta {mode: "synthesized", source_badge, related}
        Bot->>LLM: POST /api/generate (stream=true)
        alt Ollama reachable
            loop Token stream
                LLM-->>Bot: NDJSON token
                Bot-->>UI: event: delta {"text": token}
            end
            Bot-->>UI: event: done {full ChatResponse}
        else Ollama offline
            Bot-->>UI: event: meta {mode: "not_found", llm_unavailable: true}
            Bot-->>UI: event: delta {"text": fallback message}
            Bot-->>UI: event: done {fallback ChatResponse}
        end
    end
```

---

## 4. Retrieval Engine & Preprocessing Guardrails

A core architectural decision in `learnWithBot` is **splitting text normalization by retriever type** (`backend/app/services/matcher.py`):

| Path | Input | Encoder | Weight in Hybrid | Purpose |
|---|---|---|---|---|
| **Lexical (Sparse)** | `TextPreprocessor.preprocess(text)` | `TfidfVectorizer` (`word` 1–2 n-grams `0.65` + `char_wb` 3–5 n-grams `0.35`) | `0.35` | Protects syntax (`==`, `*args`, `**kwargs`, `__init__`, `[]`, `{}`), expands `dict`/`func`/`venv`, fixes `max_dist = 1` typos (`wat is dictonary`) |
| **Semantic (Dense)** | Raw unmutated prompt | `all-MiniLM-L6-v2` (CPU, normalized) | `0.65` | Preserves real technical terms (`metaclasses`, `descriptors`, `printing`, `swapping`) without typo-corrector distortion |

### Validation-Tuned Thresholds (`ChatbotService.DEFAULT_THRESHOLDS`)

| Approach | `answer_score` | `clarify_score` | `min_margin` | `min_semantic_for_answer` | `min_suggestion_score` |
|---|---|---|---|---|---|
| `tfidf` | `0.42` | `0.28` | `0.04` | — | `0.25` |
| `semantic` | `0.54` | `0.46` | `0.02` | — | `0.38` |
| `hybrid` | `0.42` | `0.34` | `0.06` | `0.46` (when `tfidf < 0.50`) | `0.28` |

---

## 5. Component & Module Inventory

| Layer | File | Responsibility |
|---|---|---|
| **Config** | `backend/app/config.py` | Loads `LEARNWITHBOT_*` env vars with `PYPAL_*` backward-compatible fallbacks |
| **API** | `backend/app/main.py`, `routes.py`, `schemas.py` | Lifespan model/index startup loading, CORS, REST + SSE routes, Pydantic validation |
| **Context** | `backend/app/services/context.py` | Resolves `last_topic_id` from bounded `history`, handles quick actions, rewrites anaphora |
| **Traceback** | `backend/app/services/traceback_analyzer.py` | Detects tracebacks/exceptions/fenced code and maps to `errors_*` KB entries |
| **LLM** | `backend/app/services/llm_client.py` | `OllamaClient` (`is_available`, `generate`, `stream_generate`) and KB-grounded prompt builder |
| **Sandbox** | `backend/app/services/sandbox.py` | Opt-in isolated subprocess execution (`RLIMIT_CPU=2s`, `RLIMIT_AS=256MB`, stripped env) |
| **Scripts** | `backend/scripts/build_index.py`, `evaluate.py`, `triage_misses.py` | Index precomputation, validation/test evaluation, opt-in missed-query clustering |
| **UI** | `frontend/src/pages/ChatPage.tsx`, `components/*`, `api/client.ts`, `utils/storage.ts` | Streaming chat workspace, traceback drawer, Prism code blocks, topic sidebar, `localStorage` migration |

---

## 6. Offline & Startup Lifecycle

1. **One-time setup:** `python backend/scripts/build_index.py` downloads `all-MiniLM-L6-v2` (~91 MB) and saves `backend/data/index/tfidf_index.pkl` and `backend/data/index/semantic_embeddings.npz`.
2. **Runtime startup:** FastAPI loads `knowledge_base.json` (159 entries), loads precomputed `semantic_embeddings.npz` directly from disk if `entry_ids` and `raw_text` match, and initializes `SentenceTransformer` on CPU once for incoming query encoding.
3. **Optional Ollama tier:** Remains off per request unless toggled in the UI (`KB + Local LLM`) or enabled via `LEARNWITHBOT_LLM_ENABLED=true`. `GET /api/health` checks Ollama reachability (`llm_available`) in 0.5s so the UI accurately reflects online/offline synthesis availability.
