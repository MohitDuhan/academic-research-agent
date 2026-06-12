"""
Streamlit web interface for the Academic Research Agent.

Layout:
  Left sidebar  — settings (source count, toggles)
  Main column   — query input, metrics strip, answer, tabbed panels
  Tabs          — Claim Verification | Citations | Query Plan
"""

import time
import os

import requests
import streamlit as st

API_BASE = os.getenv("API_BASE", "http://localhost:8000")

# ──────────────────────────────────────────────────────────────────────────────
# Page config
# ──────────────────────────────────────────────────────────────────────────────

st.set_page_config(
    page_title="Academic Research Agent",
    page_icon="🔬",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
<style>
/* Verdict cards */
.card-supported   {background:#d4edda;border-left:4px solid #28a745;
                   padding:10px 14px;margin:6px 0;border-radius:6px;}
.card-partial     {background:#fff3cd;border-left:4px solid #ffc107;
                   padding:10px 14px;margin:6px 0;border-radius:6px;}
.card-unverified  {background:#f8d7da;border-left:4px solid #dc3545;
                   padding:10px 14px;margin:6px 0;border-radius:6px;}
/* Metric strip */
.metric-row       {display:flex;gap:16px;margin-bottom:12px;}
.metric-box       {flex:1;background:#f1f3f5;border-radius:8px;
                   padding:14px;text-align:center;}
.metric-box .val  {font-size:1.8rem;font-weight:700;color:#1a1a2e;}
.metric-box .lbl  {font-size:0.78rem;color:#666;margin-top:2px;}
</style>
""",
    unsafe_allow_html=True,
)


# ──────────────────────────────────────────────────────────────────────────────
# Helper functions
# ──────────────────────────────────────────────────────────────────────────────

def call_api(
    query: str, max_sources: int, include_academic: bool, enable_verification: bool
) -> tuple[dict | None, str | None]:
    try:
        resp = requests.post(
            f"{API_BASE}/research",
            json={
                "query": query,
                "max_sources": max_sources,
                "include_academic": include_academic,
                "enable_verification": enable_verification,
            },
            timeout=180,
        )
        resp.raise_for_status()
        return resp.json(), None
    except requests.exceptions.ConnectionError:
        return None, (
            "Cannot reach the backend server.  "
            "Run `uvicorn backend.main:app --reload` in the project directory."
        )
    except requests.exceptions.Timeout:
        return None, "Request timed out (>3 min).  Try a shorter or more specific query."
    except Exception as exc:
        return None, f"API error: {exc}"


_BADGE = {
    "supported": "✅ SUPPORTED",
    "partially_supported": "⚠️ PARTIALLY SUPPORTED",
    "unverified": "❌ UNVERIFIED",
}
_CSS_CLASS = {
    "supported": "card-supported",
    "partially_supported": "card-partial",
    "unverified": "card-unverified",
}


def render_verification(claims: list[dict]) -> None:
    if not claims:
        st.info("Verification was disabled or the answer contained no verifiable claims.")
        return

    supported   = [c for c in claims if c["verdict"] == "supported"]
    partial     = [c for c in claims if c["verdict"] == "partially_supported"]
    unverified  = [c for c in claims if c["verdict"] == "unverified"]

    c1, c2, c3 = st.columns(3)
    c1.metric("Supported",            len(supported))
    c2.metric("Partially Supported",  len(partial))
    c3.metric("Unverified (hallucinated)", len(unverified))

    st.markdown("---")

    for item in claims:
        verdict = item["verdict"]
        confidence = int(item.get("confidence", 0) * 100)
        claim_text = item["claim"]["text"]
        reasoning  = item.get("reasoning", "")
        excerpt    = item.get("supporting_chunk") or ""
        css = _CSS_CLASS[verdict]
        badge = _BADGE[verdict]

        excerpt_html = (
            f'<blockquote style="font-size:0.82rem;color:#555;margin:4px 0 0 0;">'
            f'"{excerpt}"</blockquote>'
            if excerpt
            else ""
        )

        st.markdown(
            f'<div class="{css}">'
            f"<strong>{badge}</strong>&nbsp;&nbsp;"
            f'<span style="font-size:0.82rem;color:#555;">confidence: {confidence}%</span><br/>'
            f'<span style="font-size:0.95rem;">{claim_text}</span><br/>'
            f'<small style="color:#666;">{reasoning}</small>'
            f"{excerpt_html}"
            f"</div>",
            unsafe_allow_html=True,
        )


def render_citations(citations: list[dict]) -> None:
    if not citations:
        st.info("No citations available.")
        return
    for cite in citations:
        source_badge = {
            "arxiv": "📄 ArXiv",
            "semantic_scholar": "🎓 Semantic Scholar",
            "web": "🌐 Web",
        }.get(cite.get("source_type", "web"), "🌐 Web")

        st.markdown(
            f"**[{cite['index']}]** {source_badge}  \n"
            f"{cite['apa_text']}  \n"
            f"[Open →]({cite['url']})"
        )
        st.markdown("")


def render_query_plan(plan: dict) -> None:
    st.markdown(f"**Refined Query:** {plan.get('main_query', '')}")
    st.markdown(f"**Search Strategy:** `{plan.get('search_strategy', '')}`")
    st.markdown("**Sub-queries executed:**")
    for sq in plan.get("sub_queries", []):
        st.markdown(f"- {sq}")
    kw = plan.get("domain_keywords", [])
    if kw:
        st.markdown("**Domain keywords:** " + " · ".join(f"`{k}`" for k in kw))


# ──────────────────────────────────────────────────────────────────────────────
# Sidebar
# ──────────────────────────────────────────────────────────────────────────────

with st.sidebar:
    st.title("⚙️ Settings")
    st.markdown("---")

    max_sources = st.slider(
        "Max sources per search engine", min_value=1, max_value=10, value=5
    )
    include_academic = st.toggle(
        "Include academic databases (ArXiv + Semantic Scholar)", value=True
    )
    enable_verification = st.toggle("Enable hallucination detection", value=True)

    st.markdown("---")
    st.markdown("**How it works**")
    st.markdown(
        """
1. Your query is **decomposed** into focused sub-questions.
2. **Three engines** are searched in parallel: Tavily (web), ArXiv, Semantic Scholar.
3. Retrieved text is **chunked and embedded** into a local vector store.
4. An LLM **synthesises** a cited answer from the top-k chunks.
5. Every factual claim is **individually verified** against source chunks.
        """
    )
    st.markdown("---")
    st.caption("Backend: FastAPI · LLM: Claude · DB: ChromaDB")


# ──────────────────────────────────────────────────────────────────────────────
# Main panel
# ──────────────────────────────────────────────────────────────────────────────

st.title("🔬 Academic Research Agent")
st.markdown(
    "*Multi-source LLM research with hallucination detection and APA citation generation*"
)
st.markdown("---")

query = st.text_area(
    "Enter your research question:",
    placeholder=(
        "e.g. What are the key mechanisms by which retrieval-augmented generation "
        "reduces hallucination in large language models?"
    ),
    height=110,
)

col_btn, col_clear = st.columns([4, 1])
search_clicked = col_btn.button("🔍 Research", type="primary", use_container_width=True)
clear_clicked  = col_clear.button("🗑️ Clear", use_container_width=True)

if clear_clicked:
    st.rerun()

if search_clicked:
    if not query.strip():
        st.warning("Please enter a research question before searching.")
    else:
        with st.spinner("Researching… this typically takes 30–90 seconds."):
            t_start = time.time()
            data, error = call_api(
                query.strip(), max_sources, include_academic, enable_verification
            )

        if error:
            st.error(error)

        elif data:
            # ── Metrics strip ──────────────────────────────────────────────
            st.markdown("### 📊 Summary Metrics")
            m1, m2, m3, m4 = st.columns(4)
            m1.metric("Sources consulted",      data["sources_used"])
            m2.metric("Processing time",        f"{data['processing_time_seconds']}s")
            m3.metric("Claim support rate",     f"{int(data['support_rate'] * 100)}%")
            m4.metric("Hallucination rate",     f"{int(data['hallucination_rate'] * 100)}%")

            st.markdown("---")

            # ── Answer ────────────────────────────────────────────────────
            st.markdown("### 📝 Research Answer")
            st.markdown(data["answer"])

            st.markdown("---")

            # ── Tabs ─────────────────────────────────────────────────────
            tab_verify, tab_cite, tab_plan = st.tabs(
                ["🔍 Claim Verification", "📚 Citations", "🗺️ Query Plan"]
            )

            with tab_verify:
                render_verification(data.get("verified_claims", []))

            with tab_cite:
                render_citations(data.get("citations", []))

            with tab_plan:
                render_query_plan(data.get("query_plan", {}))
