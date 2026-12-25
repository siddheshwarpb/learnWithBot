#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
BACKEND_DIR="$ROOT_DIR/backend"
FRONTEND_DIR="$ROOT_DIR/frontend"

if [[ ! -x "$BACKEND_DIR/.venv/bin/python" ]]; then
  echo "Error: Backend virtual environment not found at $BACKEND_DIR/.venv"
  echo "Run setup first:"
  echo "  cd backend && python3 -m venv .venv && .venv/bin/pip install -r requirements.txt"
  exit 1
fi

if [[ ! -d "$FRONTEND_DIR/node_modules" ]]; then
  echo "Frontend dependencies missing; installing..."
  (cd "$FRONTEND_DIR" && npm install)
fi

if [[ ! -f "$BACKEND_DIR/data/index/tfidf_index.pkl" ]]; then
  echo "Precomputed index missing; building index..."
  (cd "$BACKEND_DIR" && PYTHONPATH=. .venv/bin/python scripts/build_index.py)
fi

BACKEND_PID=""
FRONTEND_PID=""

cleanup() {
  echo ""
  echo "Stopping learnWithBot servers..."
  if [[ -n "$FRONTEND_PID" ]] && kill -0 "$FRONTEND_PID" 2>/dev/null; then
    kill "$FRONTEND_PID" 2>/dev/null || true
  fi
  if [[ -n "$BACKEND_PID" ]] && kill -0 "$BACKEND_PID" 2>/dev/null; then
    kill "$BACKEND_PID" 2>/dev/null || true
  fi
  wait 2>/dev/null || true
}

trap cleanup INT TERM EXIT

echo "Starting learnWithBot backend on http://127.0.0.1:8000 ..."
(
  cd "$BACKEND_DIR"
  PYTHONPATH=. exec .venv/bin/uvicorn app.main:app --host 127.0.0.1 --port 8000
) &
BACKEND_PID=$!

echo "Starting learnWithBot frontend on http://127.0.0.1:5173 ..."
(
  cd "$FRONTEND_DIR"
  exec npm run dev -- --host 127.0.0.1 --port 5173
) &
FRONTEND_PID=$!

echo "learnWithBot is running! Open http://127.0.0.1:5173 in your browser. Press Ctrl+C to stop."
wait "$BACKEND_PID" "$FRONTEND_PID"
