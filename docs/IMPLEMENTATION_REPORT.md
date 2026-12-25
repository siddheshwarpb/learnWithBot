# PyPal — Detailed Implementation & Build Report

**Project:** PyPal (*Personal Python Question-Answering Chatbot*)  
**Tagline:** *Ask in plain words. Learn Python clearly.*  
**Target Runtime:** Python 3.11+ (built & verified on Python 3.12.3), FastAPI, scikit-learn, `sentence-transformers` (`all-MiniLM-L6-v2` on CPU), React 19 + TypeScript + Vite + Tailwind CSS v4.

This document records everything implemented, tuned, fixed, and verified across all development loops (Loop 0 through Loop 8) up to the current state of the site.

---

## 1. Product Scope & Core Guarantees (Loop 0)

PyPal answers natural-language Python questions **strictly from a verified local knowledge base**—never calling external LLM APIs and never fabricating answers.

| Scenario | Behavior Implemented | Where Handled |
|---|---|---|
| Known question (`"What is a list?"`) | Returns verified explanation, runnable code snippet, level, Python version, docs URL, and clickable related topics | `ChatbotService.answer` / `MatchingEngine.match` |
| Paraphrase (`"how do i store many items in order"`) | Matches the target KB entry via hybrid TF-IDF + semantic cosine similarity | `MatchingEngine` (`hybrid` default) |
| Light typo (`"wat is dictonary"`) | Expands shorthand & fixes distance-1 typos without corrupting real words | `TextPreprocessor` |
| Ambiguous query (`"how to sort"`) | Detects low score or tight top-1/top-2 margin and returns `clarify` with 2–3 clickable topic options | `ChatbotService.answer` |
| Uncovered Python topic (`"how do Python metaclasses..."`) | Rejects via confidence thresholds (`not_found`) and offers close KB topics when relevant | `ChatbotService.answer` |
| Off-topic query (`"Who won the cricket match?"`) | Politely declines (`off_topic`) when clear non-Python hints appear without Python keywords | `ChatbotService._looks_off_topic` |
| Greeting / Thanks (`"hi"`, `"thanks"`) | Short friendly reply without hitting retrieval | `_GREETING_PATTERN`, `_THANKS_PATTERN` |
| Empty or >500-char input | Clean `invalid` validation message (empty) or HTTP 422 Pydantic validation (>500 chars) + UI char counter | `ChatRequest`, `ChatbotService`, `ChatPage.tsx` |
| Simple follow-ups (`"show an example"`, `"explain more"`) | Reuses `last_topic_id` from the conversation state | `ChatbotService.answer`, `ChatPage.tsx` |

Original specification preserved at `docs/PROJECT_BRIEF.md`.

---

## 2. Curated Knowledge Base (Loop 1)

**File:** `backend/data/knowledge_base.json`

- **Total entries:** **159** verified Python 3.11+ entries across **26 topic groups**:
  - `Basics`, `Built-in Functions`, `Common Errors`, `Comprehensions`, `Control Flow`, `Data Types`, `Decorators`, `Dictionaries`, `Exceptions`, `File Handling`, `Functions`, `Generators`, `Input and Output`, `Iterators`, `Lists`, `Loops`, `Modules and Packages`, `Object-Oriented Programming`, `Operators`, `Scope`, `Sets`, `Standard Library`, `Strings`, `Tuples`, `Variables`, `Virtual Environments`.
- **Difficulty distribution:** 86 `beginner`, 61 `intermediate`, 12 `advanced`.
- **Entry schema:** Each record contains `id`, `topic`, `level`, `python_version` (`"3.11+"`), `question`, `variations` (3–5 phrasings), `answer`, `code`, `raises_error` (boolean; optional `expected_error`), `related` (valid cross-referenced IDs), and `source_url` (`https://docs.python.org/3/...`).
- **Automated code & schema verification (`backend/tests/test_kb.py`):**
  - Enforces `len(entries) >= 150`, unique IDs, all required keys, 3–5 variations per entry, valid `related` targets (no self-links or broken IDs), and valid `docs.python.org/3/` URLs.
  - Executes **all 159 `code` examples** in isolated `subprocess.run([sys.executable, "-c", code])` calls.
  - **14 entries** intentionally demonstrate runtime exceptions (`KeyError`, `IndexError`, `TypeError`, `ValueError`, `NameError`, `AttributeError`, `IndentationError`, `SyntaxError`, `ZeroDivisionError`, `FileNotFoundError`, `ModuleNotFoundError`, `UnboundLocalError`, `RecursionError`, `StopIteration`) and are explicitly marked `"raises_error": true` with `"expected_error"`, asserted against `stderr`.

---

## 3. Text Preprocessing Pipeline (Loop 2)

**File:** `backend/app/services/preprocess.py` (`TextPreprocessor`)

The exact same pipeline runs on both knowledge-base entries (`topic`, `question`, `variations`, `answer`) and incoming user queries:

1. **Syntax Token Protection:** Before punctuation stripping or normalization, regex `_SYNTAX_PATTERN` stashes Python tokens (`**kwargs`, `*args`, `__dunder__` identifiers such as `__init__`, `==`, `!=`, `<=`, `>=`, `+=`, `-=`, `*=`, `/=`, `//=`, `**`, `//`, `->`, `:=`, `[]`, `{}`, `()`, `=`) into placeholders and restores them untouched.
2. **Meaningful Word Preservation:** No standard English stop-word removal is applied, keeping critical Python keywords (`is`, `in`, `not`, `for`, `while`, `and`, `or`, `if`, `else`, `with`, `try`, `except`, `def`, `class`, `return`, `yield`, `lambda`, etc.).
3. **Abbreviation & Shorthand Expansion:** Expands standalone tokens via `ABBREVIATIONS` (`dict` → `dictionary`, `dicts` → `dictionaries`, `func`/`fn` → `function`, `var` → `variable`, `param` → `parameter`, `oop` → `object oriented programming`, `venv` → `virtual environment`, `err` → `error`, `py` → `python`, `wat`/`wht` → `what`, etc.) while checking neighboring tokens so method calls like `dict.get()` are not rewritten.
4. **Conservative Typo Correction (Bug Found & Fixed During Evaluation):**
   - *Initial bug discovered:* Allowing Damerau-Levenshtein `max_dist = 2` on longer words caused valid words absent from the small vocabulary to warp into unrelated KB terms (`"printing"` → `"writing"`, `"dashes"` → `"caches"`, `"swapping"` → `"skipping"`, `"inception"` → `"exception"`, `"metaclasses"` → `"dataclasses"`).
   - *Fix applied:* Restricted `_correct_typo` to strict `max_dist = 1` (including adjacent transpositions via Damerau-Levenshtein) against the KB + `COMMON_ENGLISH_VOCAB` + `PROTECTED_PYTHON_WORDS`, with an extra shared-first-letter guard for 4-character words.

---

## 4. Retrieval Engine & Precomputed Indexing (Loop 3)

**Files:** `backend/app/services/matcher.py` (`MatchingEngine`), `backend/scripts/build_index.py`

Three retrieval approaches were implemented and compared on CPU:

- **Approach A — Baseline TF-IDF:**
  - Dual `TfidfVectorizer` pipeline (`sublinear_tf=True`): word 1–2 n-grams (`token_pattern=r"(?u)\S+"`, weight `0.65`) stacked with `char_wb` 3–5 character n-grams (weight `0.35`).
  - Scores each KB entry as `0.70 * max_variation_similarity + 0.30 * full_document_similarity`.
- **Approach B — Semantic Embeddings:**
  - Uses `sentence-transformers` (`all-MiniLM-L6-v2`, CPU, `normalize_embeddings=True`).
  - Scores each KB entry via dot product as `0.75 * max_variation_similarity + 0.25 * full_document_similarity`.
- **Approach C — Hybrid (Active Default):**
  - Blends sparse and dense scores: `0.35 * tfidf_scores + 0.65 * semantic_scores`.
- **Startup & Index Caching (`build_index.py`):**
  - Precomputes `backend/data/index/tfidf_index.pkl` and `backend/data/index/semantic_embeddings.npz`.
  - At FastAPI startup (`create_app`), `MatchingEngine` loads `semantic_embeddings.npz` directly from disk when `entry_ids` and variation counts match, and falls back gracefully to `tfidf` if semantic mode is disabled (`PYPAL_ENABLE_SEMANTIC=false`).

---

## 5. Confidence Gating, Fallback & Follow-ups (Loop 4)

**File:** `backend/app/services/chatbot.py` (`ChatbotService`, `ThresholdConfig`)

- **Score + Margin Decision Logic:**
  - `score < clarify_score` → **`not_found`** (returns up to 3 close topic suggestions if similarity $\ge 0.08$, or `off_topic` if `_looks_off_topic` matches).
  - `clarify_score <= score < answer_score` OR (`top_score - second_score < min_margin` and `second_score >= clarify_score`) → **`clarify`** (returns 2–3 clickable topic suggestions).
  - `score >= answer_score` and `margin >= min_margin` → **`answer`**.
- **Validation-Tuned Thresholds (`DEFAULT_THRESHOLDS`):**
  - `tfidf`: `answer_score=0.35`, `clarify_score=0.23`, `min_margin=0.04`
  - `semantic`: `answer_score=0.50`, `clarify_score=0.44`, `min_margin=0.02`
  - `hybrid`: `answer_score=0.41`, `clarify_score=0.35`, `min_margin=0.06`
- **No Fake Probabilities:** Similarity scores are used strictly for internal ranking/gating and are never presented to users as correctness probabilities.
- **Follow-Up Support:** Tracks `last_topic_id` to answer `"show an example"` / `"give an example"` and `"explain more"` / `"tell me more"` directly against the last matched topic (`is_follow_up=True`).
- **Opt-In Local Logging:** Unanswered/rejected queries are appended to `backend/data/logs/unanswered.jsonl` **only** when `log_unanswered=True` (controlled by a UI checkbox, off by default).

---

## 6. Evaluation Datasets & Observed Results (Loop 5)

**Files:** `backend/data/eval/validation.json`, `backend/data/eval/test.json`, `backend/scripts/evaluate.py`, `backend/data/eval/evaluation_report.json`

- **Zero Data Leakage:** `check_no_leakage()` verifies programmatically that zero evaluation questions match any stored `question` or `variations` string in `knowledge_base.json`.
- **Dataset Breakdown:**
  - `validation.json` (**60** items): 28 `paraphrase`, 12 `typo`, 6 `ambiguous`, 7 `uncovered`, 7 `off_topic`.
  - `test.json` (**115** items): 55 `paraphrase`, 20 `typo`, 10 `ambiguous`, 15 `uncovered`, 15 `off_topic`.

### Validation Set Results (60 Items — Used for Grid-Search Threshold Tuning)

| Approach | Top-1 Acc | Top-3 Acc | Exact Answer | Wrong Answer | Correct Rejection | False Rejection | Ambiguous | Mean Latency |
|---|---|---|---|---|---|---|---|---|
| TF-IDF | 55.0% | 92.5% | 40.0% | 1.85% | 71.4% | 22.5% | 83.3% | 3.02 ms |
| Semantic | 90.0% | 100.0% | 75.0% | 7.41% | 92.9% | 0.0% | 100.0% | 19.82 ms |
| Hybrid | 82.5% | 97.5% | 65.0% | 5.56% | 85.7% | 2.5% | 100.0% | 10.47 ms |

### Held-Out Test Set Results (115 Unseen Items)

| Approach | Top-1 Acc | Top-3 Acc | Exact Answer | Wrong Answer | Correct Rejection | False Rejection | Ambiguous | Mean / p95 Latency |
|---|---|---|---|---|---|---|---|---|
| A. TF-IDF | 82.67% | 94.67% | 52.0% | 3.81% | 56.67% | 9.33% | 80.0% | 6.52 / 11.28 ms |
| B. Semantic (`all-MiniLM-L6-v2`) | 94.67% | 100.0% | 89.33% | 2.86% | 83.33% | 0.0% | 60.0% | 18.69 / 19.71 ms |
| **C. Hybrid (Selected)** | **98.67%** | **100.0%** | **89.33%** | **0.95%** | **86.67%** | **1.33%** | **100.0%** | **13.59 / 22.17 ms** |

- **Hybrid Test Failures (5 / 115):**
  1. `[paraphrase]` *"swapping one word for another inside text without mutating it"* → expected `strings_006`, got `not_found`
  2. `[uncovered]` *"how do Python metaclasses customize class creation"* → expected `reject`, got `clarify`
  3. `[uncovered]` *"how do Python descriptors `__get__` and `__set__` work"* → expected `reject`, got `answer:sets_001`
  4. `[uncovered]` *"what is the Global Interpreter Lock (GIL) in CPython"* → expected `reject`, got `clarify`
  5. `[uncovered]` *"how to call C libraries from Python with ctypes"* → expected `reject`, got `clarify`
- **All 15 `off_topic` test questions** were rejected at **100%**.

---

## 7. Backend API & Frontend Chat Interface (Loops 6 & 7)

### Backend (`backend/app/`)
- **`main.py`:** `FastAPI` app with lifespan loading of KB, `MatchingEngine`, and `ChatbotService`; CORS configured for Vite dev/preview origins (`localhost:5173`, `127.0.0.1:5173`, `localhost:4173`, `127.0.0.1:4173`).
- **`routes.py` & `schemas.py`:**
  - `GET /api/health` → `HealthResponse` (`status`, `kb_count`, `active_approach`, `semantic_ready`, `python_version`).
  - `POST /api/chat` → `ChatRequest` (`question` max 500 chars, `last_topic_id`, `approach`, `log_unanswered`) → `ChatResponse`.
  - `GET /api/topics?q=...` → `list[TopicSummary]` searchable topic index.
  - `GET /api/topics/{topic_id}` → `TopicDetail` (or 404).

### Frontend (`frontend/src/`)
- **Visual Design (`index.css`, `ChatPage.tsx`):** Calm study-companion palette—deep navy text (`#111c33`) on warm off-white (`#faf8f5`), Python blue (`#2b6cb0`) accents, soft yellow (`#fef3c7`) topic pills, and full dark mode (`#0f172a` / `#162033` / `#4c9be8`) persisted in `localStorage`.
- **Components:**
  - `api/client.ts`: Typed fetch client with `/api` Vite proxy (`vite.config.ts`).
  - `components/CodeBlock.tsx`: Python syntax highlighting (`prism-react-renderer` using `github` / `nightOwl` themes), `Copy` → `Copied` button, and amber badge when `raises_error` is true.
  - `components/MessageBubble.tsx`: Safe JSX text rendering (splits inline `` `code` `` spans without `dangerouslySetInnerHTML`, preventing XSS), topic/level/version pills, clickable `suggestions` and `related` topics, `"Explain more"` / `"Show example"` follow-up buttons, and external official Python Docs links.
  - `components/TopicSidebar.tsx`: Searchable, level-filterable (`all` / `beginner` / `intermediate` / `advanced`) sidebar grouped by topic, collapsing into a slide-over drawer on mobile.
  - `pages/ChatPage.tsx`: Starter questions, real-request typing indicator, `Enter` to send / `Shift+Enter` for newline, 500-char live counter, `Log missed Qs` opt-in checkbox, `Clear` history button (`localStorage`), and `Backend offline` alert banner with `Retry`.

---

## 8. Verification, Browser QA & Tooling (Loop 8 + Ops)

- **Backend Test Suite (`pytest -v`):** **167 / 167 passed** in 9.25s across:
  - `tests/test_kb.py` (160 tests: schema/link validation + live execution of all 159 KB code snippets)
  - `tests/test_preprocess.py` (3 tests: syntax token preservation, Python keywords retained, abbreviation expansion & safe typo correction)
  - `tests/test_api.py` (2 tests: `/api/health`, `/api/topics`, `/api/topics/{id}`, `/api/chat` scenarios)
  - `tests/test_chatbot.py` (2 tests: thresholds, follow-ups, opt-in logging, hybrid syntax/paraphrase/typo/XSS safety)
- **Frontend Production Build (`npm run build`):** `tsc -b && vite build` succeeded cleanly (`dist/` generated).
- **Automated Playwright + Headless Chrome E2E QA (`http://127.0.0.1:5173/`):** **14 / 14 checks passed with 0 console errors and 0 page errors** after fixing three issues surfaced during browser testing:
  1. Added inline SVG favicon in `frontend/index.html` to eliminate `/favicon.ico` 404 console error.
  2. Replaced `background: 'transparent'` with `backgroundColor: 'transparent'` in `CodeBlock.tsx` to eliminate React's conflicting style property warning during dark-mode toggles.
  3. Shortened mobile textarea placeholder in `ChatPage.tsx` so it fits cleanly on a single line at `390×844`.
- **Captured Screenshots:** `docs/screenshots/desktop_light_chat.png`, `docs/screenshots/desktop_dark_clarify.png`, `docs/screenshots/mobile_chat.png`.
- **Automation & Documentation:** Added executable `run.sh` (launches backend + frontend together with `SIGINT`/`SIGTERM` cleanup, verified with `bash -n` and live 10s start/stop test), `.gitignore`, `backend/requirements.txt`, and `README.md`.
