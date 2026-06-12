# Academic Research Agent

An LLM-assisted research tool that plans queries, searches web and academic sources, builds a local vector index, generates cited answers, and verifies claims against retrieved evidence.

## Features

- Query planning with structured sub-questions
- Parallel search across Tavily, ArXiv, and Semantic Scholar
- Local chunking and embedding with ChromaDB storage
- Citation-backed answer generation
- Claim-level hallucination detection
- Streamlit UI for live interaction
- Benchmark runner for repeatable evaluation

## Requirements

- Python 3.13+
- Anthropic API key
- Tavily API key
- Optional: `API_BASE` if you want the UI and benchmark runner to point to a non-default backend URL

## Setup

```bash
cd ResearchAgent
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env
```

Fill `.env` with your actual keys:

```env
ANTHROPIC_API_KEY=your_key_here
TAVILY_API_KEY=your_key_here
```

If you change the backend URL, set:

```bash
export API_BASE=http://localhost:8000
```

## Run the app

Start the backend:

```bash
uvicorn backend.main:app --reload --host 0.0.0.0 --port 8000
```

Start the UI in another terminal:

```bash
streamlit run frontend/app.py --server.port 8501
```

Or run both together:

```bash
bash start.sh
```

## Test

Run the full test suite:

```bash
pytest -q
```

The integration tests use real API keys if they are available. The unit tests run offline.

## Benchmark

Run the evaluation script:

```bash
python -m evaluation.evaluator --config all --output evaluation/results/benchmark_results.csv
```

## Project structure

- `backend/` - FastAPI app, planner, search executor, fetcher, summarizer, verifier
- `frontend/` - Streamlit UI
- `evaluation/` - benchmark runner and benchmark questions
- `tests/` - unit and integration tests

## Notes

- Keep secrets in `.env`, not in source control.
- Generated artifacts such as `data/`, `.pytest_cache/`, and evaluation outputs are ignored by Git.
- The app includes offline fallbacks so it can still run in restricted environments.
- `start.sh` can be run from any directory because it switches to the project folder first.
