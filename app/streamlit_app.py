"""
Streamlit App — Production RAG System (Phase 2)
================================================
Premium dark-mode interface for the Phase 2 RAG pipeline.
Adds hybrid retrieval controls, reranker debug panel, timing breakdown,
and faithfulness verdict display.

Run with:
    streamlit run app/streamlit_app.py
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

# Make src importable regardless of CWD
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import streamlit as st

# ── Page config (must be the very first st call) ──────────────────────────────
st.set_page_config(
    page_title="RAG System",
    page_icon="🔍",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Custom CSS — premium dark glassmorphism theme ─────────────────────────────
st.markdown(
    """
<style>
    /* ── Google Font ── */
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&display=swap');

    /* ── Root & Body ── */
    html, body, [class*="css"] {
        font-family: 'Inter', sans-serif;
    }
    .stApp {
        background: linear-gradient(135deg, #0d0d1a 0%, #0a0a1e 40%, #0d1a2e 100%);
        min-height: 100vh;
    }

    /* ── Hide default Streamlit chrome ── */
    #MainMenu, footer, header { visibility: hidden; }

    /* ── Sidebar ── */
    section[data-testid="stSidebar"] {
        background: rgba(255, 255, 255, 0.03);
        border-right: 1px solid rgba(255, 255, 255, 0.06);
        backdrop-filter: blur(12px);
    }
    section[data-testid="stSidebar"] .stMarkdown h1,
    section[data-testid="stSidebar"] .stMarkdown h2,
    section[data-testid="stSidebar"] .stMarkdown h3 {
        color: #a78bfa;
    }

    /* ── Main content area ── */
    .block-container {
        padding-top: 2rem;
        padding-bottom: 2rem;
        max-width: 920px;
        margin: 0 auto;
    }

    /* ── Text colours ── */
    h1, h2, h3, h4 { color: #e2e8f0; }
    p, li, label { color: #cbd5e1; }

    /* ── Input ── */
    .stTextArea textarea,
    .stTextInput input {
        background: rgba(255, 255, 255, 0.05) !important;
        border: 1px solid rgba(139, 92, 246, 0.35) !important;
        border-radius: 12px !important;
        color: #e2e8f0 !important;
        font-size: 15px !important;
        transition: border-color 0.2s ease;
    }
    .stTextArea textarea:focus,
    .stTextInput input:focus {
        border-color: rgba(139, 92, 246, 0.8) !important;
        box-shadow: 0 0 0 3px rgba(139, 92, 246, 0.15) !important;
    }

    /* ── Primary button ── */
    .stButton > button[kind="primary"] {
        background: linear-gradient(135deg, #7c3aed, #4f46e5) !important;
        color: white !important;
        border: none !important;
        border-radius: 12px !important;
        font-weight: 600 !important;
        font-size: 15px !important;
        padding: 0.6rem 2rem !important;
        transition: transform 0.15s ease, box-shadow 0.15s ease !important;
        box-shadow: 0 4px 20px rgba(124, 58, 237, 0.35) !important;
    }
    .stButton > button[kind="primary"]:hover {
        transform: translateY(-2px) !important;
        box-shadow: 0 8px 30px rgba(124, 58, 237, 0.5) !important;
    }

    /* ── Secondary button ── */
    .stButton > button:not([kind="primary"]) {
        background: rgba(255, 255, 255, 0.06) !important;
        color: #a78bfa !important;
        border: 1px solid rgba(167, 139, 250, 0.3) !important;
        border-radius: 10px !important;
        transition: all 0.15s ease !important;
    }
    .stButton > button:not([kind="primary"]):hover {
        background: rgba(167, 139, 250, 0.12) !important;
        border-color: rgba(167, 139, 250, 0.6) !important;
    }

    /* ── Answer card ── */
    .answer-card {
        background: rgba(255, 255, 255, 0.04);
        border: 1px solid rgba(139, 92, 246, 0.25);
        border-radius: 16px;
        padding: 1.5rem 2rem;
        margin: 1rem 0;
        backdrop-filter: blur(10px);
        box-shadow: 0 4px 30px rgba(0, 0, 0, 0.3);
        animation: fadeIn 0.4s ease;
    }

    /* ── Refusal card ── */
    .refusal-card {
        background: rgba(245, 158, 11, 0.06);
        border: 1px solid rgba(245, 158, 11, 0.3);
        border-radius: 16px;
        padding: 1.5rem 2rem;
        margin: 1rem 0;
        animation: fadeIn 0.4s ease;
    }

    /* ── Citation badge ── */
    .citation-badge {
        display: inline-block;
        background: rgba(99, 102, 241, 0.15);
        border: 1px solid rgba(99, 102, 241, 0.35);
        border-radius: 6px;
        padding: 3px 9px;
        font-size: 12px;
        font-family: 'Inter', monospace;
        color: #a5b4fc;
        margin: 2px;
    }

    /* ── Method badge ── */
    .method-badge-hybrid {
        display: inline-block;
        background: rgba(16, 185, 129, 0.12);
        border: 1px solid rgba(16, 185, 129, 0.3);
        border-radius: 4px;
        padding: 1px 7px;
        font-size: 11px;
        color: #34d399;
        margin-left: 6px;
    }
    .method-badge-bm25 {
        display: inline-block;
        background: rgba(245, 158, 11, 0.12);
        border: 1px solid rgba(245, 158, 11, 0.3);
        border-radius: 4px;
        padding: 1px 7px;
        font-size: 11px;
        color: #fbbf24;
        margin-left: 6px;
    }
    .method-badge-dense {
        display: inline-block;
        background: rgba(99, 102, 241, 0.12);
        border: 1px solid rgba(99, 102, 241, 0.3);
        border-radius: 4px;
        padding: 1px 7px;
        font-size: 11px;
        color: #818cf8;
        margin-left: 6px;
    }

    /* ── Chunk debug card ── */
    .chunk-card {
        background: rgba(255, 255, 255, 0.025);
        border: 1px solid rgba(255, 255, 255, 0.07);
        border-radius: 12px;
        padding: 1rem 1.2rem;
        margin: 0.5rem 0;
        font-size: 13px;
        color: #94a3b8;
        transition: border-color 0.2s ease;
    }
    .chunk-card:hover {
        border-color: rgba(139, 92, 246, 0.35);
    }

    /* ── Score bar ── */
    .score-bar-bg {
        background: rgba(255, 255, 255, 0.06);
        border-radius: 4px;
        height: 5px;
        width: 100%;
        margin-top: 3px;
    }
    .score-bar-fill {
        background: linear-gradient(90deg, #7c3aed, #06b6d4);
        border-radius: 4px;
        height: 5px;
    }
    .score-bar-rerank {
        background: linear-gradient(90deg, #10b981, #06b6d4);
        border-radius: 4px;
        height: 5px;
    }

    /* ── Stats pill ── */
    .stat-pill {
        display: inline-block;
        background: rgba(255, 255, 255, 0.05);
        border: 1px solid rgba(255, 255, 255, 0.08);
        border-radius: 20px;
        padding: 4px 14px;
        font-size: 12px;
        color: #94a3b8;
        margin: 2px;
    }

    /* ── Timing pill ── */
    .timing-pill {
        display: inline-block;
        background: rgba(124, 58, 237, 0.08);
        border: 1px solid rgba(124, 58, 237, 0.2);
        border-radius: 20px;
        padding: 3px 12px;
        font-size: 11px;
        color: #a78bfa;
        margin: 2px;
    }

    /* ── Phase badge ── */
    .phase-badge {
        display: inline-block;
        background: linear-gradient(135deg, rgba(124,58,237,0.2), rgba(79,70,229,0.2));
        border: 1px solid rgba(124, 58, 237, 0.35);
        border-radius: 20px;
        padding: 2px 12px;
        font-size: 11px;
        color: #c4b5fd;
        font-weight: 600;
        letter-spacing: 0.05em;
    }

    /* ── Divider ── */
    hr { border-color: rgba(255, 255, 255, 0.06) !important; }

    /* ── Expander ── */
    .streamlit-expanderHeader {
        background: rgba(255, 255, 255, 0.03) !important;
        border-radius: 10px !important;
        color: #94a3b8 !important;
        font-size: 13px !important;
    }

    /* ── Animations ── */
    @keyframes fadeIn {
        from { opacity: 0; transform: translateY(8px); }
        to   { opacity: 1; transform: translateY(0);   }
    }
    @keyframes pulse {
        0%, 100% { opacity: 1; }
        50%       { opacity: 0.5; }
    }
    .thinking-dot {
        display: inline-block;
        animation: pulse 1.2s ease-in-out infinite;
        color: #7c3aed;
        font-size: 24px;
    }

    /* ── Slider ── */
    .stSlider > div > div > div > div {
        background: #7c3aed !important;
    }

    /* ── Selectbox ── */
    .stSelectbox > div > div {
        background: rgba(255, 255, 255, 0.05) !important;
        border: 1px solid rgba(139, 92, 246, 0.35) !important;
        border-radius: 10px !important;
        color: #e2e8f0 !important;
    }

    /* ── Toggle ── */
    .stCheckbox > label {
        color: #94a3b8 !important;
        font-size: 13px !important;
    }
</style>
""",
    unsafe_allow_html=True,
)

# ─────────────────────────────────────────────────────────────────────────────
# Session state helpers
# ─────────────────────────────────────────────────────────────────────────────

def _init_session() -> None:
    defaults = {
        "pipeline": None,
        "pipeline_ready": False,
        "history": [],          # list of AnswerResult
        "error": None,
    }
    for k, v in defaults.items():
        if k not in st.session_state:
            st.session_state[k] = v


def _get_pipeline():
    """Return a cached RAGPipeline (initialised once per session)."""
    if st.session_state.pipeline is None:
        from src.pipeline import RAGPipeline
        st.session_state.pipeline = RAGPipeline()
        st.session_state.pipeline_ready = True
    return st.session_state.pipeline


# ─────────────────────────────────────────────────────────────────────────────
# Helpers
# ─────────────────────────────────────────────────────────────────────────────

def _method_badge(method: str) -> str:
    css_class = {
        "hybrid": "method-badge-hybrid",
        "bm25":   "method-badge-bm25",
        "dense":  "method-badge-dense",
    }.get(method, "method-badge-dense")
    return f"<span class='{css_class}'>{method}</span>"


def _score_bar(pct: int, rerank: bool = False) -> str:
    cls = "score-bar-rerank" if rerank else "score-bar-fill"
    return (
        f"<div class='score-bar-bg'>"
        f"<div class='{cls}' style='width:{pct}%;'></div>"
        f"</div>"
    )


# ─────────────────────────────────────────────────────────────────────────────
# Sidebar
# ─────────────────────────────────────────────────────────────────────────────

def _render_sidebar() -> dict:
    """Render the sidebar and return UI config dict."""
    with st.sidebar:
        # Logo / title
        st.markdown(
            """
            <div style='text-align:center; padding: 1rem 0 1.5rem 0;'>
                <div style='font-size: 2.5rem; margin-bottom: 0.4rem;'>🔍</div>
                <div style='font-size: 1.15rem; font-weight: 700;
                            background: linear-gradient(135deg, #a78bfa, #60a5fa);
                            -webkit-background-clip: text;
                            -webkit-text-fill-color: transparent;'>
                    RAG System
                </div>
                <div style='margin-top: 0.4rem;'>
                    <span class='phase-badge'>Production RAG System</span>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        st.divider()

        # ── Collection stats ──────────────────────────────────────────────────
        st.markdown("### 📊 Collection Stats")
        try:
            pipeline = _get_pipeline()
            stats = pipeline.collection_stats()
            st.markdown(
                f"""
                <div style='margin-bottom: 0.8rem;'>
                    <span class='stat-pill'>📄 {stats['total_chunks']} chunks</span>
                    <span class='stat-pill'>🧠 {stats['embed_model'].split('/')[-1]}</span>
                </div>
                """,
                unsafe_allow_html=True,
            )
        except Exception as e:
            st.warning(f"Could not load stats: {e}")

        st.divider()

        # ── Retrieval settings ────────────────────────────────────────────────
        st.markdown("### ⚙️ Retrieval Settings")

        retrieval_mode = st.selectbox(
            "Retrieval mode",
            options=["hybrid", "dense"],
            index=0,
            help="Hybrid = BM25 + dense vector search fused with RRF.  Dense = vector only.",
            key="retrieval_mode_select",
        )

        top_k = st.slider(
            "Final chunks (after reranking)",
            min_value=1,
            max_value=10,
            value=5,
            step=1,
            help="Number of chunks kept after the cross-encoder re-ranks candidates.",
        )

        candidate_k = st.slider(
            "Candidate pool (before reranking)",
            min_value=5,
            max_value=40,
            value=20,
            step=5,
            help="How many candidates each retriever fetches before re-ranking.",
        )

        st.markdown("**🔁 Re-ranking**")
        enable_rerank = st.checkbox("Enable cross-encoder reranker", value=True)

        refusal_threshold = st.slider(
            "Refusal threshold",
            min_value=0.0,
            max_value=1.0,
            value=0.0,
            step=0.05,
            format="%.2f",
            help=(
                "If the top reranked score is below this value, "
                "the LLM is not called and a refusal is returned.  "
                "0 = disabled."
            ),
        )

        st.divider()

        # ── Optional enhancements ─────────────────────────────────────────────
        st.markdown("### 🧪 Optional Enhancements")
        enable_query_rewrite = st.checkbox(
            "Query rewriting (LLM)",
            value=False,
            help="Expand/clarify the query via LLM before retrieval.  Adds ~1s latency.",
        )
        enable_faithfulness = st.checkbox(
            "Faithfulness check (LLM judge)",
            value=False,
            help="Run a second-pass LLM judge to verify the answer.  Doubles LLM cost.",
        )

        st.divider()

        # ── Document ingestion ────────────────────────────────────────────────
        st.markdown("### 📁 Ingest Documents")
        ingest_dir = st.text_input(
            "Documents directory",
            value="docs/raw",
            help="Relative or absolute path to your document folder.",
        )
        col1, col2 = st.columns(2)
        with col1:
            clear_existing = st.checkbox("Clear existing", value=False)
        with col2:
            ingest_btn = st.button("Ingest", use_container_width=True)

        if ingest_btn:
            with st.spinner("Ingesting documents …"):
                try:
                    pipeline = _get_pipeline()
                    result = pipeline.ingest(ingest_dir, clear_existing=clear_existing)
                    st.success(
                        f"✅ {result['documents']} docs → {result['chunks']} chunks "
                        f"({result['elapsed_s']:.1f}s)"
                    )
                    st.rerun()
                except Exception as e:
                    st.error(f"Ingestion failed: {e}")

        st.divider()

        # ── History ───────────────────────────────────────────────────────────
        if st.session_state.history:
            st.markdown("### 🕘 Recent Questions")
            for i, past in enumerate(reversed(st.session_state.history[-5:])):
                label = f"Q: {past.question[:50]}…" if len(past.question) > 50 else f"Q: {past.question}"
                with st.expander(label):
                    st.markdown(f"<small style='color:#64748b'>{past.text[:200]}…</small>", unsafe_allow_html=True)

    return {
        "top_k": top_k,
        "candidate_k": candidate_k,
        "retrieval_mode": retrieval_mode,
        "enable_rerank": enable_rerank,
        "refusal_threshold": refusal_threshold,
        "enable_query_rewrite": enable_query_rewrite,
        "enable_faithfulness": enable_faithfulness,
    }


# ─────────────────────────────────────────────────────────────────────────────
# Answer rendering
# ─────────────────────────────────────────────────────────────────────────────

def _render_answer(answer) -> None:
    """Render the answer card with citations, debug panel, and timings."""
    import re

    if answer.refused:
        st.markdown(
            f"""
            <div class='refusal-card'>
                <div style='font-size: 1.1rem; color: #fbbf24; margin-bottom: 0.5rem;'>
                    ⚠ Insufficient Information
                </div>
                <div style='color: #fde68a; line-height: 1.7;'>{answer.text}</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    else:
        styled_text = re.sub(
            r"\[([0-9a-fA-F\-]{6,36})\]",
            r"<span class='citation-badge'>[\1]</span>",
            answer.text,
        )
        st.markdown(
            f"""
            <div class='answer-card'>
                <div style='font-size: 0.75rem; color: #6366f1; text-transform: uppercase;
                            letter-spacing: 0.1em; margin-bottom: 0.8rem; font-weight: 600;'>
                    ✦ Answer
                </div>
                <div style='color: #e2e8f0; line-height: 1.8; font-size: 15px;'>
                    {styled_text}
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    # ── Timings ───────────────────────────────────────────────────────────────
    if answer.timings:
        t = answer.timings
        parts = []
        if t.get("retrieve_s"):
            parts.append(f"⏱ retrieve {t['retrieve_s']:.2f}s")
        if t.get("generate_s"):
            parts.append(f"⚡ generate {t['generate_s']:.2f}s")
        if t.get("faithfulness_s") and t["faithfulness_s"] > 0:
            parts.append(f"🔍 faithfulness {t['faithfulness_s']:.2f}s")
        if t.get("total_s"):
            parts.append(f"🕐 total {t['total_s']:.2f}s")
        pills = "".join(f"<span class='timing-pill'>{p}</span>" for p in parts)
        st.markdown(
            f"<div style='margin: 0.5rem 0;'>{pills}</div>",
            unsafe_allow_html=True,
        )

    # ── Faithfulness verdict ──────────────────────────────────────────────────
    if answer.faithfulness and not answer.faithfulness.skipped:
        verdict_color = "#34d399" if answer.faithfulness.is_faithful else "#f87171"
        verdict_icon  = "✓" if answer.faithfulness.is_faithful else "✗"
        verdict_text  = "Faithful" if answer.faithfulness.is_faithful else "Unfaithful"
        st.markdown(
            f"""
            <div style='margin: 0.5rem 0; padding: 0.5rem 1rem;
                        background: rgba(255,255,255,0.03);
                        border: 1px solid rgba(255,255,255,0.06);
                        border-radius: 10px;
                        font-size: 12px; color: #64748b;'>
                🔍 Faithfulness Judge:
                <span style='color:{verdict_color}; font-weight:600;'>
                    {verdict_icon} {verdict_text}
                </span>
                {' — ' + answer.faithfulness.explanation if answer.faithfulness.explanation else ''}
            </div>
            """,
            unsafe_allow_html=True,
        )

    # ── Citations ─────────────────────────────────────────────────────────────
    if answer.citations:
        st.markdown(
            "<div style='font-size:0.8rem; color:#64748b; text-transform:uppercase; "
            "letter-spacing:0.1em; margin: 1rem 0 0.5rem 0; font-weight:600;'>Sources</div>",
            unsafe_allow_html=True,
        )
        for cite in answer.citations:
            page_str    = f" · p.{cite.page}" if cite.page else ""
            section_str = f" · {cite.section}" if cite.section else ""
            score_pct   = int(cite.score * 100)
            st.markdown(
                f"""
                <div style='display:flex; align-items:center; gap:0.8rem;
                            padding: 0.5rem 0; border-bottom: 1px solid rgba(255,255,255,0.04);'>
                    <span class='citation-badge'>{cite.short_id}</span>
                    <div style='flex:1;'>
                        <div style='color:#e2e8f0; font-size:13px; font-weight:500;'>
                            {cite.source}{page_str}{section_str}
                        </div>
                        {_score_bar(score_pct)}
                    </div>
                    <div style='color:#6366f1; font-size:12px; font-weight:600;'>
                        {score_pct}%
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )

    # ── Debug panel (Phase 2 expanded) ────────────────────────────────────────
    if answer.all_chunks:
        label = f"🔎 Debug — {len(answer.all_chunks)} chunks (hybrid + rerank)"
        with st.expander(label, expanded=False):
            # Legend
            st.markdown(
                """
                <div style='font-size:11px; color:#475569; margin-bottom:0.8rem;'>
                    <span class='method-badge-hybrid'>hybrid</span> found by both
                    &nbsp;
                    <span class='method-badge-dense'>dense</span> vector only
                    &nbsp;
                    <span class='method-badge-bm25'>bm25</span> keyword only
                </div>
                """,
                unsafe_allow_html=True,
            )

            for i, chunk in enumerate(answer.all_chunks):
                dense_pct  = int(chunk.score * 100)
                bm25_pct   = int(getattr(chunk, "bm25_score", 0.0) * 100)
                rerank_pct = int((getattr(chunk, "rerank_score", None) or 0.0) * 100)
                method     = getattr(chunk, "retrieval_method", "dense")
                page_info    = f" · p.{chunk.page}" if chunk.page else ""
                section_info = f" · {chunk.section}" if chunk.section else ""

                rerank_row = ""
                if getattr(chunk, "rerank_score", None) is not None:
                    rerank_row = (
                        f"<div style='display:flex; align-items:center; gap:0.5rem; margin-top:2px;'>"
                        f"<span style='color:#10b981; font-size:11px; width:72px;'>rerank</span>"
                        f"<div style='flex:1;'>{_score_bar(rerank_pct, rerank=True)}</div>"
                        f"<span style='color:#10b981; font-size:11px; font-weight:600; width:34px; text-align:right;'>"
                        f"{rerank_pct}%</span>"
                        f"</div>"
                    )

                st.markdown(
                    f"""
                    <div class='chunk-card'>
                        <div style='display:flex; justify-content:space-between;
                                    align-items:center; margin-bottom:0.5rem;'>
                            <div>
                                <span class='citation-badge'>{chunk.chunk_id[:8]}</span>
                                <span style='color:#7c3aed; font-size:12px; margin-left:8px;'>#{i+1}</span>
                                {_method_badge(method)}
                                <span style='color:#64748b; font-size:12px; margin-left:6px;'>
                                    {chunk.source}{page_info}{section_info}
                                </span>
                            </div>
                        </div>
                        <div style='display:flex; align-items:center; gap:0.5rem; margin-bottom:2px;'>
                            <span style='color:#818cf8; font-size:11px; width:72px;'>dense</span>
                            <div style='flex:1;'>{_score_bar(dense_pct)}</div>
                            <span style='color:#818cf8; font-size:11px; font-weight:600; width:34px; text-align:right;'>
                            {dense_pct}%</span>
                        </div>
                        <div style='display:flex; align-items:center; gap:0.5rem; margin-bottom:2px;'>
                            <span style='color:#fbbf24; font-size:11px; width:72px;'>bm25</span>
                            <div style='flex:1;'>{_score_bar(bm25_pct)}</div>
                            <span style='color:#fbbf24; font-size:11px; font-weight:600; width:34px; text-align:right;'>
                            {bm25_pct}%</span>
                        </div>
                        {rerank_row}
                        <div style='color:#94a3b8; font-size:13px; line-height:1.6;
                                    white-space:pre-wrap; margin-top:0.6rem;'>
                            {chunk.text[:600]}{'…' if len(chunk.text) > 600 else ''}
                        </div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

    # ── Metadata footer ───────────────────────────────────────────────────────
    st.markdown(
        f"<div style='text-align:right; font-size:11px; color:#475569; margin-top:1rem;'>"
        f"Model: {answer.model} ({answer.provider}) · "
        f"Chunks: {len(answer.all_chunks)} · Citations: {len(answer.citations)}"
        f"</div>",
        unsafe_allow_html=True,
    )


# ─────────────────────────────────────────────────────────────────────────────
# Main
# ─────────────────────────────────────────────────────────────────────────────

def _apply_ui_settings(config: dict) -> None:
    """Push sidebar UI selections into settings at runtime."""
    from src.config import settings
    settings.retrieval_mode = config["retrieval_mode"]
    settings.hybrid_top_k   = config["candidate_k"]
    settings.rerank_top_n   = config["top_k"]
    settings.refusal_threshold = config["refusal_threshold"]
    settings.enable_query_rewrite = config["enable_query_rewrite"]
    settings.faithfulness_check   = config["enable_faithfulness"]


def main() -> None:
    _init_session()
    config = _render_sidebar()

    # Apply UI settings to the live settings object
    _apply_ui_settings(config)

    # ── Header ────────────────────────────────────────────────────────────────
    st.markdown(
        """
        <div style='margin-bottom: 0.5rem;'>
            <h1 style='font-size: 2rem; font-weight: 700; margin: 0;
                       background: linear-gradient(135deg, #a78bfa 0%, #60a5fa 100%);
                       -webkit-background-clip: text; -webkit-text-fill-color: transparent;'>
                Ask My Documents
            </h1>
            <p style='color: #475569; font-size: 14px; margin-top: 0.3rem;'>
                Hybrid BM25 + Dense Retrieval · Cross-encoder Reranking · Grounded Answers
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )
    st.divider()

    # ── Question input ────────────────────────────────────────────────────────
    with st.form("query_form", clear_on_submit=False):
        question = st.text_area(
            "Your question",
            placeholder="e.g. What is the LBW rule in cricket?",
            height=80,
            label_visibility="collapsed",
        )
        submitted = st.form_submit_button(
            "Ask →",
            type="primary",
            use_container_width=False,
        )

    # ── Query execution ───────────────────────────────────────────────────────
    if submitted and question.strip():
        st.markdown(
            "<div style='text-align:center; padding: 1rem;'>"
            "<span class='thinking-dot'>●</span>"
            "<span class='thinking-dot' style='animation-delay:0.2s; margin: 0 6px;'>●</span>"
            "<span class='thinking-dot' style='animation-delay:0.4s;'>●</span>"
            "<div style='color:#475569; font-size:13px; margin-top:0.5rem;'>"
            "Retrieving context (hybrid + rerank) and generating answer …"
            "</div>"
            "</div>",
            unsafe_allow_html=True,
        )

        try:
            pipeline = _get_pipeline()
            with st.spinner(""):
                answer = pipeline.query(question.strip(), top_k=config["top_k"])
            st.session_state.history.append(answer)
            st.rerun()
        except Exception as e:
            st.error(f"❌ Query failed: {e}")
            st.exception(e)

    # ── Display most recent answer ────────────────────────────────────────────
    if st.session_state.history:
        latest = st.session_state.history[-1]
        _render_answer(latest)
    elif not submitted:
        st.markdown(
            """
            <div style='text-align:center; padding: 3rem 2rem; color: #334155;'>
                <div style='font-size: 3rem; margin-bottom: 1rem; opacity: 0.6;'>📄</div>
                <div style='font-size: 1rem; font-weight: 500; color: #475569;'>
                    No documents queried yet
                </div>
                <div style='font-size: 0.85rem; margin-top: 0.5rem; color: #334155;'>
                    Drop files into <code>docs/raw/</code> and click <strong>Ingest</strong> in the sidebar,
                    then ask your first question.
                </div>
                <div style='margin-top: 1rem; font-size: 0.8rem; color: #1e293b;'>
                    Phase 2: Hybrid BM25 + Dense · Cross-encoder Reranking · Refusal Gating
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )


if __name__ == "__main__":
    main()
