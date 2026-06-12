"""
Benchmark evaluation script.

Runs all 50 benchmark questions through three system configurations and
records metrics for Chapter 4 analysis.

Configurations:
  1 — Baseline       : LLM only (no retrieval, no verification)
  2 — Single-source  : Tavily web search + retrieval, no verification
  3 — Full system    : Tavily + ArXiv + Semantic Scholar + hallucination verification

Usage:
    python -m evaluation.evaluator --config all --output results/run_01.csv
    python -m evaluation.evaluator --config 3 --domain AI --output results/ai_only.csv
"""

import argparse
import csv
import json
import logging
import os
import sys
import time
from pathlib import Path

import requests

logging.basicConfig(level=logging.INFO, format="%(asctime)s  %(levelname)-8s  %(message)s")
logger = logging.getLogger(__name__)

API_BASE = os.getenv("API_BASE", "http://localhost:8000")
BENCHMARK_PATH = Path(__file__).parent / "benchmark_questions.json"
RESULTS_DIR = Path(__file__).parent / "results"


# ──────────────────────────────────────────────────────────────────────────────
# Configuration presets
# ──────────────────────────────────────────────────────────────────────────────

CONFIGS = {
    1: {
        "name": "Baseline (LLM-only)",
        "max_sources": 0,
        "include_academic": False,
        "enable_verification": False,
    },
    2: {
        "name": "Single-source RAG (Tavily, no verify)",
        "max_sources": 5,
        "include_academic": False,
        "enable_verification": False,
    },
    3: {
        "name": "Full System (multi-source + verification)",
        "max_sources": 5,
        "include_academic": True,
        "enable_verification": True,
    },
}


# ──────────────────────────────────────────────────────────────────────────────
# API helpers
# ──────────────────────────────────────────────────────────────────────────────

def check_api_health() -> bool:
    try:
        r = requests.get(f"{API_BASE}/health", timeout=5)
        return r.status_code == 200
    except Exception:
        return False


def run_single(question: str, config: dict) -> dict:
    """Calls the research API with the given configuration and returns raw metrics."""
    payload = {
        "query": question,
        "max_sources": config["max_sources"],
        "include_academic": config["include_academic"],
        "enable_verification": config["enable_verification"],
    }
    try:
        t0 = time.perf_counter()
        resp = requests.post(f"{API_BASE}/research", json=payload, timeout=180)
        resp.raise_for_status()
        data = resp.json()
        latency = round(time.perf_counter() - t0, 2)

        claims = data.get("verified_claims", [])
        n_claims = len(claims)
        n_supported = sum(1 for c in claims if c["verdict"] == "supported")
        n_partial   = sum(1 for c in claims if c["verdict"] == "partially_supported")
        n_unverified = sum(1 for c in claims if c["verdict"] == "unverified")

        return {
            "status": "ok",
            "sources_used": data.get("sources_used", 0),
            "latency_s": latency,
            "hallucination_rate": data.get("hallucination_rate", 0),
            "support_rate": data.get("support_rate", 0),
            "n_claims": n_claims,
            "n_supported": n_supported,
            "n_partially_supported": n_partial,
            "n_unverified": n_unverified,
            "answer_length": len(data.get("answer", "")),
            "citations_count": len(data.get("citations", [])),
        }
    except Exception as exc:
        return {"status": f"error: {exc}", "latency_s": 0}


# ──────────────────────────────────────────────────────────────────────────────
# Main evaluation loop
# ──────────────────────────────────────────────────────────────────────────────

def load_questions(domain_filter: str | None = None) -> list[dict]:
    data = json.loads(BENCHMARK_PATH.read_text())
    questions = []
    for domain_id, domain_data in data["domains"].items():
        if domain_filter and domain_data["id"] != domain_filter.upper():
            continue
        for q in domain_data["questions"]:
            questions.append({
                "domain": domain_id,
                "domain_id": domain_data["id"],
                "id": q["id"],
                "text": q["text"],
            })
    return questions


def evaluate(config_ids: list[int], domain_filter: str | None, output_path: Path) -> None:
    if not check_api_health():
        logger.error(
            "Cannot reach API at %s.  Start the server first: "
            "uvicorn backend.main:app --reload",
            API_BASE,
        )
        sys.exit(1)

    questions = load_questions(domain_filter)
    logger.info(
        "Evaluating %d questions × %d configs = %d total API calls",
        len(questions), len(config_ids), len(questions) * len(config_ids),
    )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "question_id", "domain", "config_id", "config_name",
        "status", "sources_used", "latency_s",
        "hallucination_rate", "support_rate",
        "n_claims", "n_supported", "n_partially_supported", "n_unverified",
        "answer_length", "citations_count", "question_text",
    ]

    with output_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()

        for q in questions:
            for cid in config_ids:
                config = CONFIGS[cid]
                logger.info(
                    "[%s] Config %d — %s", q["id"], cid, q["text"][:60]
                )
                metrics = run_single(q["text"], config)
                row = {
                    "question_id":   q["id"],
                    "domain":        q["domain"],
                    "config_id":     cid,
                    "config_name":   config["name"],
                    "question_text": q["text"],
                    **metrics,
                }
                writer.writerow(row)
                f.flush()
                time.sleep(1)  # Polite delay between requests

    logger.info("Results saved to %s", output_path)


# ──────────────────────────────────────────────────────────────────────────────
# CLI
# ──────────────────────────────────────────────────────────────────────────────

def main() -> None:
    parser = argparse.ArgumentParser(description="Benchmark evaluation for Research Agent")
    parser.add_argument(
        "--config",
        default="all",
        help="Comma-separated config IDs (1,2,3) or 'all'",
    )
    parser.add_argument(
        "--domain",
        default=None,
        help="Domain filter: AI, NET, DB, SE, CS (default: all)",
    )
    parser.add_argument(
        "--output",
        default=str(RESULTS_DIR / "benchmark_results.csv"),
        help="Output CSV file path",
    )
    args = parser.parse_args()

    if args.config == "all":
        config_ids = [1, 2, 3]
    else:
        config_ids = [int(x) for x in args.config.split(",")]

    evaluate(config_ids, args.domain, Path(args.output))


if __name__ == "__main__":
    main()
