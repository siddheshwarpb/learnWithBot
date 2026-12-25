# learnWithBot (formerly PYPAL)
## Conversational Python Study Companion
### NLP Retrieval + Traceback Diagnosis + Optional Grounded Local LLM over a Curated Python Knowledge Base

**Tagline: Ask in plain words. Learn Python clearly.**

---

# YOUR ROLE

Operate as a senior team: NLP/ML Engineer, Python Backend Engineer, React Engineer, UI/UX Designer, Python Instructor and QA Engineer.

You are working inside Google Antigravity as an autonomous development agent. Research, build, test, debug and deliver the complete application.

This is an academic project. It must stay simple to explain, but it must genuinely work.

**Critical priorities, in order:**

1. Correct answers from a verified knowledge base.
2. Understanding of differently worded questions.
3. Honest handling of questions it cannot answer.
4. A clean, pleasant chat interface.
5. Maintainable code and clear documentation.

**First step:** copy this file to `docs/PROJECT_BRIEF.md`. The project's own `README.md` will later replace it.

---

# PROBLEM STATEMENT

Develop a simple personal chatbot that answers questions related to Python programming. A user enters a question in natural language and receives an appropriate answer from a predefined Python knowledge base.

---

# LOOP 0: DEFINE THE PRODUCT

| Scenario | Example | Required behaviour |
|---|---|---|
| Known question | "What is a list?" | Return the answer with a code example |
| Paraphrase | "how do i store many items in order" | Find the same topic |
| Typo | "wat is dictonary" | Still match when reasonably clear |
| Ambiguous | "how to sort" | Offer 2–3 likely topics to choose from |
| Python, not covered | A topic missing from the knowledge base | Say it is not covered and suggest close topics |
| Off-topic | "Who won the match?" | Politely say it only answers Python questions |
| Greeting or thanks | "hi" | Short friendly reply |
| Empty or very long input | | Clear validation message |

The chatbot must never invent an answer. Every technical answer comes from the knowledge base. Do not call external LLM APIs.

---

# LOOP 1: BUILD THE KNOWLEDGE BASE

Create `data/knowledge_base.json` with at least 150 entries covering:

- Basics: variables, data types, operators, input and output
- Control flow and loops
- Strings, lists, tuples, sets, dictionaries
- Functions, arguments, scope, lambda
- Comprehensions, iterators, generators, decorators
- Object-oriented programming
- Exceptions, files, modules, packages, virtual environments
- Common errors and how to fix them

Entry format:

```json
{
  "id": "lists_001",
  "topic": "Lists",
  "level": "beginner",
  "question": "What is a list in Python?",
  "variations": ["define list", "how do python lists work"],
  "answer": "A list is an ordered, changeable collection of items.",
  "code": "fruits = ['apple', 'mango']\nfruits.append('banana')\nprint(fruits)",
  "related": ["tuples_001"],
  "source_url": "https://docs.python.org/3/tutorial/datastructures.html"
}
```

Rules:

- Write answers in your own simple words and verify them against the official Python documentation.
- Give each entry 3–5 varied phrasings.
- State the Python 3 version the answers target.
- Run every code example automatically in a test. Examples that raise errors on purpose must be marked.
- Validate unique IDs, required fields and working related links.

---

# LOOP 2: TEXT PREPROCESSING

- Lowercase ordinary words and tidy spacing and punctuation.
- Correct light typos against the knowledge-base vocabulary.
- Expand common terms: "dict" to "dictionary", "func" to "function".
- **Protect Python syntax:** keep `==`, `=`, `*args`, `**kwargs`, `__init__`, `[]`, `{}`.
- **Do not remove meaningful words** such as `is`, `in`, `not`, `for`, `while`, `and`, `or`. A standard stop-word list would delete them.
- Apply the same preprocessing to the knowledge base and to user questions.

---

# LOOP 3: MATCHING ENGINE

Build and compare:

| Approach | Method |
|---|---|
| A. Baseline | TF-IDF (word and character n-grams) with cosine similarity |
| B. Semantic | Sentence embeddings (for example `all-MiniLM-L6-v2`) with cosine similarity |
| C. Hybrid | Weighted combination of A and B |

Precompute knowledge-base vectors. Run on CPU. Choose the approach that performs best on validation questions, and keep the simpler one if the gain is negligible.

---

# LOOP 4: CONFIDENCE AND FALLBACK

- Use the best score and its gap over the second-best score.
- Three outcomes: **answer**, **clarify** (show suggestions) or **not found**.
- Tune thresholds on validation data; do not hardcode guesses.
- Do not present a similarity score as the probability that an answer is correct.
- Log unanswered questions locally, only if the user enables it, to improve the knowledge base.

Support simple follow-ups such as "show an example" or "explain more" using the last matched topic.

---

# LOOP 5: EVALUATION

Create validation and test questions that are **not** copied from the stored variations. Include paraphrases, typos, ambiguous, uncovered and off-topic questions, with at least 100 in the test set.

Report Top-1 accuracy, Top-3 accuracy, wrong-answer rate, correct-rejection rate, false-rejection rate and response time. Compare all approaches and list the failed questions. Never invent results.

---

# LOOP 6: DESIGN AND CHAT INTERFACE

**Stack:** React, Vite, TypeScript, Tailwind CSS.

**Style:** calm, readable study companion. Deep navy text on warm off-white, Python blue as the main accent, soft yellow highlights, plus a dark mode. Sans-serif for text and monospace for code. Avoid purple gradients, glassmorphism and dashboard clutter.

Include:

- Chat window with user and bot messages
- Input box: Enter sends, Shift+Enter adds a line
- Syntax-highlighted code blocks with a copy button
- Suggested starter questions and clickable related topics
- Topic browser and search
- Typing indicator that reflects the real request
- Clear chat, with history kept only in the browser
- Friendly error state when the backend is offline
- Keyboard access and mobile-friendly layout

---

# LOOP 7: BACKEND

**Stack:** Python 3.11+, FastAPI, Pydantic, scikit-learn, sentence-transformers.

```text
backend/
  app/
    main.py
    routes.py
    schemas.py
    services/{preprocess.py,matcher.py,chatbot.py}
  data/knowledge_base.json
  data/eval/{validation.json,test.json}
  scripts/{build_index.py,evaluate.py}
  tests/
  requirements.txt
frontend/src/{components,pages,api}/
docs/
```

| Endpoint | Purpose |
|---|---|
| `POST /api/chat` | Question in; status, answer, code, related topics out |
| `GET /api/topics` | Topic list |
| `GET /api/topics/{id}` | One entry |
| `GET /api/health` | Health check |

Load the model and index once at startup. Limit input length. Treat user text only as text: never execute it. Render it safely to prevent script injection.

---

# LOOP 8: TESTING AND POLISH

Test preprocessing, matching, thresholds, follow-ups, every endpoint, every code example, empty and very long input, special characters, the offline state and mobile layout. Run the app in a browser and fix visual problems and console errors.

---

# DOCUMENTATION

The final `README.md` must cover the problem statement, objectives, architecture, knowledge base, preprocessing, TF-IDF, embeddings, cosine similarity, thresholds, evaluation results, screenshots, limitations and future work.

Provide `requirements.txt`, `.gitignore` and tested Windows PowerShell commands for setup, building the index, evaluation and running both servers. Note that the embedding model needs a one-time download, after which it runs offline.

---

# ACCEPTANCE CHECKLIST

- [ ] At least 150 verified entries
- [ ] All code examples tested
- [ ] Natural-language, paraphrased and typo questions handled
- [ ] Approaches compared on unseen questions
- [ ] Unknown and off-topic questions rejected
- [ ] Chat interface connected to the real backend
- [ ] No hardcoded responses in the frontend
- [ ] No fabricated metrics
- [ ] Documentation complete
- [ ] End-to-end demo successful

---

# FINAL EXECUTION DIRECTIVE

Inspect the workspace first. Keep a checklist, and after each loop test, fix, record results and continue.

Build in this order: 20 entries, TF-IDF matching, API, chat interface. Once that works end to end, expand the knowledge base, add semantic matching, evaluate and polish.

Do not stop after planning or after a console script.

**Start with LOOP 0 now.**
