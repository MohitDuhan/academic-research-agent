#!/usr/bin/env bash
# Starts the FastAPI backend and the Streamlit frontend in separate terminals.
# Usage: bash start.sh

set -e

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

if [ ! -f ".env" ]; then
  echo "ERROR: .env file not found.  Copy .env.example → .env and add your API keys."
  exit 1
fi

echo "Starting FastAPI backend on http://localhost:8000 ..."
uvicorn backend.main:app --reload --host 0.0.0.0 --port 8000 &
BACKEND_PID=$!

cleanup() {
  kill "$BACKEND_PID" 2>/dev/null || true
}
trap cleanup EXIT

sleep 3   # wait for backend to initialise embedding model

echo "Starting Streamlit frontend on http://localhost:8501 ..."
streamlit run frontend/app.py --server.port 8501
