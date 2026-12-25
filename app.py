"""Vaidh — Local Legal AI Workspace (Upgraded UI/UX & Interactive Visuals)."""
from __future__ import annotations

import html
import json
import math
import pickle
from pathlib import Path
from typing import Any

import altair as alt
import pandas as pd
import streamlit as st
import torch

from vaidh.config import (
    PACK_ROOT,
    TASK1_DIR,
    TASK2_DIR,
    TASK3_DIR,
    TASK4_DIR,
    TASK5_DIR,
)
from vaidh.isolation import (
    AccessDeniedError,
    VaidhOperationError,
    check_access,
    matter_has_private_meeting,
)
from vaidh.task1_ingest import extract_pdf_page, resolve_version_notice
from vaidh.task2_search import (
    LegalSearchEngine,
    derive_question_from_petition,
    expand_with_graph,
    generate_cited_answer,
)
from vaidh.task3_reranker import build_pair_features, load_frozen_reranker
from vaidh.task4_evidence import compare_client_a_accounts
from vaidh.task5_dependability import run_invoice_scope_check

# ---------------------------------------------------------------------------
# Page config & refined legal-tech theme CSS
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="Vaidh — Legal AI Workspace",
    page_icon="⚖️",
    layout="wide",
    initial_sidebar_state="expanded",
)

ROLE_COLORS: dict[str, tuple[str, str]] = {
    "FACT": ("#e0f2fe", "#075985"),
    "LEGAL_REFERENCE": ("#ede9fe", "#5b21b6"),
    "LEGAL_INTERPRETATION": ("#f3e8ff", "#6b21a8"),
    "DOCUMENT_STATUS": ("#fef3c7", "#92400e"),
    "ACTION_ITEM": ("#dcfce7", "#166534"),
    "DECISION": ("#dbeafe", "#1e40af"),
    "RECOMMENDATION": ("#ffedd5", "#9a3412"),
    "OPEN_QUESTION": ("#fce7f3", "#9d174d"),
    "RISK": ("#fee2e2", "#991b1b"),
    "SCHEDULED_EVENT": ("#ccfbf1", "#115e59"),
    "DEADLINE": ("#fecaca", "#7f1d1d"),
    "OTHER": ("#f1f5f9", "#475569"),
}

ENTITY_COLORS: dict[str, tuple[str, str]] = {
    "AMOUNT": ("#dcfce7", "#166534"),
    "DATE": ("#dbeafe", "#1e40af"),
    "LAW_REF": ("#ede9fe", "#5b21b6"),
    "INVOICE_REF": ("#fef3c7", "#92400e"),
    "ORG_PARTY": ("#fce7f3", "#9d174d"),
}

st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&family=Playfair+Display:wght@600;700&display=swap');

    html, body, [class*="css"] {
        font-family: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif;
    }

    /* Main canvas */
    .stApp {
        background: linear-gradient(180deg, #f8fafc 0%, #f1f5f9 100%);
    }

    /* Sidebar dark navy legal theme */
    section[data-testid="stSidebar"] {
        background: linear-gradient(180deg, #0f172a 0%, #1e293b 100%);
        color: #f8fafc;
        border-right: 1px solid #334155;
    }
    section[data-testid="stSidebar"] * {
        color: #e2e8f0 !important;
    }
    section[data-testid="stSidebar"] .stSelectbox div[data-baseweb="select"] > div {
        background-color: #1e293b !important;
        border-color: #475569 !important;
        color: #f8fafc !important;
    }
    section[data-testid="stSidebar"] [data-testid="stMetricValue"] {
        color: #fbbf24 !important;
        font-weight: 700 !important;
    }
    section[data-testid="stSidebar"] [data-testid="stMetricLabel"] {
        color: #94a3b8 !important;
    }

    /* Hero banner */
    .vaidh-hero {
        background: linear-gradient(135deg, #0f172a 0%, #1e3a5f 65%, #334155 100%);
        padding: 1.4rem 1.8rem;
        border-radius: 14px;
        color: #ffffff;
        margin-bottom: 1.1rem;
        box-shadow: 0 10px 25px -5px rgba(15, 23, 42, 0.22);
        border: 1px solid rgba(251, 191, 36, 0.25);
        display: flex;
        justify-content: space-between;
        align-items: center;
        flex-wrap: wrap;
        gap: 1rem;
    }
    .vaidh-hero h1 {
        font-family: 'Playfair Display', Georgia, serif;
        font-size: 1.9rem;
        font-weight: 700;
        margin: 0;
        color: #ffffff;
        letter-spacing: -0.01em;
    }
    .vaidh-hero p {
        margin: 0.3rem 0 0 0;
        color: #cbd5e1;
        font-size: 0.92rem;
    }
    .hero-badges {
        display: flex;
        gap: 0.5rem;
        flex-wrap: wrap;
    }
    .hero-badge {
        background: rgba(255, 255, 255, 0.12);
        border: 1px solid rgba(255, 255, 255, 0.2);
        color: #f8fafc;
        padding: 0.32rem 0.72rem;
        border-radius: 999px;
        font-size: 0.78rem;
        font-weight: 600;
    }
    .hero-badge-gold {
        background: rgba(251, 191, 36, 0.18);
        border: 1px solid rgba(251, 191, 36, 0.55);
        color: #fde68a;
    }

    /* Metric cards */
    div[data-testid="stMetric"] {
        background: #ffffff;
        border: 1px solid #e2e8f0;
        border-radius: 12px;
        padding: 0.85rem 1rem;
        box-shadow: 0 2px 6px rgba(15, 23, 42, 0.04);
    }
    div[data-testid="stMetric"] [data-testid="stMetricLabel"] {
        color: #64748b;
        font-weight: 600;
        font-size: 0.78rem;
        text-transform: uppercase;
        letter-spacing: 0.04em;
    }
    div[data-testid="stMetric"] [data-testid="stMetricValue"] {
        color: #0f172a;
        font-weight: 700;
    }

    /* Modern pill tabs */
    button[data-baseweb="tab"] {
        font-weight: 600 !important;
        font-size: 0.88rem !important;
        border-radius: 8px 8px 0 0 !important;
        padding: 0.55rem 1rem !important;
        color: #475569 !important;
    }
    button[data-baseweb="tab"][aria-selected="true"] {
        color: #0f172a !important;
        border-bottom-color: #b45309 !important;
        background: #ffffff !important;
    }

    /* Reusable card & pill classes */
    .v-card {
        background: #ffffff;
        border: 1px solid #e2e8f0;
        border-radius: 12px;
        padding: 1rem 1.2rem;
        margin-bottom: 0.8rem;
        box-shadow: 0 2px 8px rgba(15, 23, 42, 0.04);
    }
    .v-card-navy {
        background: #f8fafc;
        border-left: 4px solid #1e3a5f;
        border-top: 1px solid #e2e8f0;
        border-right: 1px solid #e2e8f0;
        border-bottom: 1px solid #e2e8f0;
        border-radius: 10px;
        padding: 0.9rem 1.1rem;
        margin-bottom: 0.75rem;
    }
    .v-pill {
        display: inline-block;
        padding: 0.16rem 0.55rem;
        border-radius: 999px;
        font-size: 0.73rem;
        font-weight: 600;
        letter-spacing: 0.02em;
        margin-right: 0.35rem;
    }
    .v-highlight-box {
        background: #ffffff;
        border: 1px solid #cbd5e1;
        border-radius: 10px;
        padding: 0.95rem 1.1rem;
        font-size: 0.88rem;
        line-height: 1.65;
        max-height: 360px;
        overflow-y: auto;
        white-space: pre-wrap;
        color: #1e293b;
    }
    .v-status-ok {
        background: #ecfdf5;
        border: 1px solid #6ee7b7;
        color: #065f46;
        padding: 0.65rem 0.95rem;
        border-radius: 10px;
        font-weight: 500;
    }
    .v-status-warn {
        background: #fffbeb;
        border: 1px solid #fcd34d;
        color: #92400e;
        padding: 0.65rem 0.95rem;
        border-radius: 10px;
        font-weight: 500;
    }
    .v-status-lock {
        background: #fef2f2;
        border: 1px solid #fca5a5;
        color: #991b1b;
        padding: 0.95rem 1.1rem;
        border-radius: 10px;
        font-weight: 500;
    }
    .v-section-title {
        font-family: 'Playfair Display', Georgia, serif;
        font-size: 1.35rem;
        color: #0f172a;
        margin: 0.3rem 0 0.6rem 0;
        font-weight: 700;
    }
    .v-sub {
        color: #64748b;
        font-size: 0.86rem;
        margin-bottom: 0.8rem;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


def _load_json(path: Path) -> dict[str, Any] | list[Any] | None:
    if not path.exists():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


@st.cache_resource(show_spinner="Loading full-corpus search indexes...")
def get_search_engine() -> LegalSearchEngine:
    return LegalSearchEngine(load_dense_model=True)


@st.cache_resource(show_spinner=False)
def get_knowledge_graph():
    gp = TASK2_DIR / "knowledge_graph.pkl"
    if not gp.exists():
        return None
    with gp.open("rb") as f:
        return pickle.load(f)


@st.cache_resource(show_spinner=False)
def get_reranker_model(cfg_name: str):
    ckpt = TASK3_DIR / f"reranker_{cfg_name}.pt"
    if not ckpt.exists():
        return None
    return load_frozen_reranker(cfg_name)


def _role_pill(role: str) -> str:
    bg, fg = ROLE_COLORS.get(role, ("#f1f5f9", "#475569"))
    return f'<span class="v-pill" style="background:{bg};color:{fg};border:1px solid {fg}33;">{html.escape(role)}</span>'


def _render_highlighted_entities(text: str, entities: list[dict[str, Any]]) -> str:
    """Return HTML with color-coded inline entity highlights preserving source offsets."""
    if not entities:
        return f'<div class="v-highlight-box">{html.escape(text)}</div>'
    parts: list[str] = []
    cursor = 0
    for e in sorted(entities, key=lambda x: x["offset_start"]):
        s, en = int(e["offset_start"]), int(e["offset_end"])
        if s < cursor or en > len(text):
            continue
        if s > cursor:
            parts.append(html.escape(text[cursor:s]))
        bg, fg = ENTITY_COLORS.get(e["label"], ("#f1f5f9", "#334155"))
        span_txt = html.escape(text[s:en])
        title = html.escape(f"{e['label']} [{s}:{en}]")
        parts.append(
            f'<mark title="{title}" style="background:{bg};color:{fg};padding:1px 4px;'
            f'border-radius:4px;border:1px solid {fg}44;font-weight:600;">{span_txt}'
            f'<sup style="font-size:0.62em;margin-left:2px;opacity:0.85;">{e["label"]}</sup></mark>'
        )
        cursor = en
    if cursor < len(text):
        parts.append(html.escape(text[cursor:]))
    return f'<div class="v-highlight-box">{"".join(parts)}</div>'


def _render_graph_svg(graph) -> str:
    """Render the mini legal knowledge graph as a crisp inline SVG diagram."""
    if graph is None or graph.number_of_nodes() == 0:
        return "<p>Knowledge graph not available.</p>"
    w, h = 760, 340
    statutes = [n for n, d in graph.nodes(data=True) if d.get("node_type") == "statutory_extract"]
    sections = [n for n, d in graph.nodes(data=True) if d.get("node_type") == "law_section"]
    judgments = [n for n, d in graph.nodes(data=True) if d.get("node_type") not in ("statutory_extract", "law_section")]

    pos: dict[str, tuple[float, float]] = {}

    def _layout_col(nodes: list[str], x: float):
        if not nodes:
            return
        step = (h - 70) / max(len(nodes), 1)
        for i, n in enumerate(nodes):
            pos[n] = (x, 42 + i * step + step * 0.4)

    _layout_col(judgments, 125)
    _layout_col(sections, 380)
    _layout_col(statutes, 635)

    lines = []
    for u, v, d in graph.edges(data=True):
        if u not in pos or v not in pos:
            continue
        x1, y1 = pos[u]
        x2, y2 = pos[v]
        color = "#b45309" if d.get("relation") == "defined_in" else "#64748b"
        dash = "" if d.get("relation") == "defined_in" else 'stroke-dasharray="4,3"'
        lines.append(
            f'<line x1="{x1:.1f}" y1="{y1:.1f}" x2="{x2:.1f}" y2="{y2:.1f}" '
            f'stroke="{color}" stroke-width="1.6" {dash} opacity="0.68" />'
        )

    circles = []
    for n, (x, y) in pos.items():
        ntype = graph.nodes[n].get("node_type", "judgment")
        if ntype == "statutory_extract":
            fill, stroke, short = "#fef3c7", "#b45309", n.replace("-extract", "")
            rw = 148
        elif ntype == "law_section":
            fill, stroke, short = "#ede9fe", "#5b21b6", n.replace("law:", "Sec ").replace("sec_", "")
            rw = 96
        else:
            fill, stroke, short = "#e0f2fe", "#0369a1", n
            rw = 142
        circles.append(
            f'<g>'
            f'<rect x="{x - rw/2:.1f}" y="{y - 12:.1f}" width="{rw}" height="24" rx="12" '
            f'fill="{fill}" stroke="{stroke}" stroke-width="1.5" />'
            f'<text x="{x:.1f}" y="{y + 4:.1f}" text-anchor="middle" font-size="10.5" '
            f'font-weight="600" fill="#0f172a" font-family="Inter, sans-serif">{html.escape(short[:22])}</text>'
            f'</g>'
        )

    legend = (
        f'<text x="125" y="18" text-anchor="middle" font-size="11" font-weight="700" fill="#0369a1">JUDGMENTS ({len(judgments)})</text>'
        f'<text x="380" y="18" text-anchor="middle" font-size="11" font-weight="700" fill="#5b21b6">LAW SECTIONS ({len(sections)})</text>'
        f'<text x="635" y="18" text-anchor="middle" font-size="11" font-weight="700" fill="#b45309">STATUTES ({len(statutes)})</text>'
    )
    return (
        f'<div class="v-card" style="overflow-x:auto;padding:0.75rem;">'
        f'<svg viewBox="0 0 {w} {h}" width="100%" style="max-height:340px;">{legend}{"".join(lines)}{"".join(circles)}</svg>'
        f'<div style="font-size:0.78rem;color:#64748b;margin-top:0.35rem;text-align:center;">'
        f'Dashed line: <i>mentions_section</i> &nbsp;•&nbsp; Solid gold line: <i>defined_in</i> &nbsp;•&nbsp; Every edge stores exact supporting passage text.</div>'
        f'</div>'
    )


# ---------------------------------------------------------------------------
# Sidebar: Matter isolation & version selector
# ---------------------------------------------------------------------------
st.sidebar.markdown(
    """
    <div style="padding:0.4rem 0 0.8rem 0;">
        <div style="font-family:'Playfair Display',serif;font-size:1.45rem;font-weight:700;color:#fbbf24 !important;">⚖️ Vaidh</div>
        <div style="font-size:0.78rem;color:#94a3b8 !important;">Applied AI Legal Workspace • IIT Kanpur</div>
    </div>
    """,
    unsafe_allow_html=True,
)

active_matter = st.sidebar.selectbox(
    "Active Client Matter",
    options=["matter-a", "matter-b"],
    format_func=lambda m: "Client A (matter-a)" if m == "matter-a" else "Client B (matter-b)",
    help="Strict folder isolation: switching clients hides all other client files, transcripts, minutes, and caches.",
)

active_response_version = st.sidebar.radio(
    "Client A Active Reply Version",
    options=["v1", "v2"],
    index=0,
    format_func=lambda v: "v1 — Original (28 Mar 2026)" if v == "v1" else "v2 — Corrected (30 Mar 2026)",
    disabled=(active_matter != "matter-a"),
)

cov = _load_json(TASK2_DIR / "index_coverage.json")
if cov:
    st.sidebar.divider()
    st.sidebar.markdown("**Shared Legal Library**")
    st.sidebar.metric("Indexed Records", f"{cov['indexed_records']} / {cov['raw_corpus_records']}")
    st.sidebar.metric("Indexed Words", f"{cov['indexed_words']:,}")
    st.sidebar.caption(f"Chunks: {cov['total_chunks']:,} • Model: `all-MiniLM-L6-v2`")

st.sidebar.divider()
if active_matter == "matter-a":
    st.sidebar.success("🔒 Active scope: `matter-a` + Public Law")
else:
    st.sidebar.info("🔒 Active scope: `matter-b` + Public Law\n\nClient A data & `A-CEDAR-741` blocked.")
st.sidebar.caption("Party assertions are not court findings. All outputs link to source text.")

# ---------------------------------------------------------------------------
# Hero Header
# ---------------------------------------------------------------------------
matter_label = "Client A (matter-a)" if active_matter == "matter-a" else "Client B (matter-b)"
st.markdown(
    f"""
    <div class="vaidh-hero">
        <div>
            <h1>Vaidh — Legal AI Research & Evidence Workspace</h1>
            <p>Local document OCR, hybrid legal search with GraphRAG, trained passage reranking, claim verification, and contextual meeting minutes.</p>
        </div>
        <div class="hero-badges">
            <span class="hero-badge hero-badge-gold">Active: {matter_label}</span>
            <span class="hero-badge">244 Records • 1M Words</span>
            <span class="hero-badge">CPU-Local • Zero Paid APIs</span>
        </div>
    </div>
    """,
    unsafe_allow_html=True,
)

tab1, tab2, tab3, tab4, tab5 = st.tabs([
    "📄 1. Documents & OCR",
    "🔎 2. Search & GraphRAG",
    "🎯 3. Passage Reranker",
    "⚖️ 4. Evidence & Meetings",
    "🛡️ 5. Dependability & Speed",
])

# ===========================================================================
# TAB 1 — Documents, OCR, NER, Dedup & Versioning
# ===========================================================================
with tab1:
    st.markdown('<div class="v-section-title">Task 1 • Turn Files into Usable Text</div>', unsafe_allow_html=True)
    st.markdown('<div class="v-sub">Native PDF extraction with EasyOCR fallback, inline entity highlighting, SHA-256 duplicate detection, immutable versioning, and full 1M-word corpus chunking.</div>', unsafe_allow_html=True)

    t1 = _load_json(TASK1_DIR / "task1_results.json")
    if not t1:
        st.warning("Task 1 artifacts not found yet. Run `python scripts/run_all.py` first.")
    else:
        ner_ev = t1.get("ner_evaluation") or {}
        cs = t1.get("chunk_summary") or {}
        k1, k2, k3, k4 = st.columns(4)
        k1.metric("Corpus Chunks", f"{cs.get('total_chunks', 0):,}", f"{cs.get('corpus_records', 0)} records / 1M words")
        k2.metric("EN Scan CER", f"{t1['ocr_evaluation'][0]['cer_exact']:.4f}", "Negation & numbers OK")
        k3.metric("HI Scan CER (ws-norm)", f"{t1['ocr_evaluation'][1]['cer_ws_norm']:.4f}", "नहीं 4/4 preserved")
        k4.metric("NER F1 (petition.pdf)", f"{ner_ev.get('f1', 0):.2%}", f"Sample: {ner_ev.get('sample_size', 0)} entities")

        col_l, col_r = st.columns([1.4, 1])
        with col_l:
            st.markdown("#### OCR Character Error Rate (Lower is Better)")
            ocr_chart_rows = []
            for e in t1["ocr_evaluation"]:
                label = "English Scan" if e["language"] == "en" else "Hindi Scan"
                ocr_chart_rows.append({"Document": label, "Metric": "Exact CER", "CER": e["cer_exact"]})
                ocr_chart_rows.append({"Document": label, "Metric": "WS-Norm CER", "CER": e["cer_ws_norm"]})
            ocr_chart = (
                alt.Chart(pd.DataFrame(ocr_chart_rows))
                .mark_bar(cornerRadiusTopLeft=6, cornerRadiusTopRight=6)
                .encode(
                    x=alt.X("Document:N", title=None, axis=alt.Axis(labelAngle=0)),
                    xOffset="Metric:N",
                    y=alt.Y("CER:Q", title="CER (fraction)"),
                    color=alt.Color("Metric:N", scale=alt.Scale(range=["#1e3a5f", "#d97706"])),
                    tooltip=["Document", "Metric", alt.Tooltip("CER:Q", format=".4f")],
                )
                .properties(height=210)
            )
            st.altair_chart(ocr_chart, width="stretch")

        with col_r:
            st.markdown("#### Hindi Duplicate PDF Check (SHA-256)")
            dup = t1["registry"]["duplicate_check"]
            st.markdown(
                f"""
                <div class="v-status-ok">
                    <b>Decision:</b> <code>{dup['decision']}</code><br/>
                    <b>Same bytes:</b> <code>{dup['same_bytes']}</code><br/>
                    <b>Original:</b> <code>{dup['original_path']}</code><br/>
                    <b>Alias:</b> <code>{dup['alias_path']}</code><br/>
                    <b>SHA-256:</b> <code>{dup['original_sha256'][:24]}…</code>
                </div>
                """,
                unsafe_allow_html=True,
            )
            st.markdown(
                """
                <div class="v-status-warn" style="margin-top:0.65rem;font-size:0.83rem;">
                    <b>Real PDF Trap Caught:</b> Native PyMuPDF text on <code>statute_contract_source_hi.pdf</code> p.2 shows Devanagari glyph-order corruption (e.g., <code>नहीं → िहीं</code>). Always verify extracted text against the rendered page image below.
                </div>
                """,
                unsafe_allow_html=True,
            )

        st.divider()
        st.markdown("#### Inspect PDF Page, Visual Preview & Inline Highlighted Entities")
        visible_docs = list(t1["public_pdf_pages"]) + [
            d for d in t1["client_pdfs"] if d.get("matter_id") == active_matter
        ]
        doc_labels = [
            f"[{'PUBLIC' if d.get('scope') == 'public_corpus' else active_matter.upper()}] "
            f"{d['source_file']} (p.{d['page']}, {d.get('version_id', 'v1')})"
            for d in visible_docs
        ]
        chosen_idx = st.selectbox("Select document page to inspect", range(len(visible_docs)), format_func=lambda i: doc_labels[i])
        doc_rec = visible_docs[chosen_idx]

        if doc_rec.get("document_id") == "matter-a-response":
            notice = resolve_version_notice("matter-a-response", doc_rec.get("version_id", "v1"), active_version_id=active_response_version)
            if notice["is_superseded"]:
                st.markdown(f'<div class="v-status-warn">🔗 <b>Old Source Link:</b> {notice["notice"]}</div>', unsafe_allow_html=True)
            else:
                st.markdown(f'<div class="v-status-ok">🔗 {notice["notice"]}</div>', unsafe_allow_html=True)

        c_img, c_txt = st.columns(2)
        with c_img:
            st.markdown("**Visible PDF Page**")
            prev = doc_rec.get("preview_image")
            if prev and (PACK_ROOT / prev).exists():
                st.image(str(PACK_ROOT / prev), width="stretch")
            else:
                st.caption("Preview image not available.")
        with c_txt:
            st.markdown(f"**Extracted Text + Highlighted Entities** (`{doc_rec['method_used']}`)")
            st.markdown(_render_highlighted_entities(doc_rec["text"], doc_rec.get("entities", [])), unsafe_allow_html=True)
            st.caption(f"Words: `{doc_rec['word_count']}` • Native check: `{doc_rec['native_check']}` • Negation cues preserved: `{doc_rec['negation_tokens']}`")

        ents = doc_rec.get("entities", [])
        if ents:
            with st.expander(f"View Source-Linked Entity Table ({len(ents)} entities)"):
                st.dataframe(
                    pd.DataFrame([
                        {
                            "Label": e["label"],
                            "Text": e["text"],
                            "Offsets": f"[{e['offset_start']}:{e['offset_end']}]",
                            "Source": f"{e['source_file']} p.{e['page']}",
                        }
                        for e in ents
                    ]),
                    width="stretch",
                    hide_index=True,
                )

# ===========================================================================
# TAB 2 — Legal Library Search & Mini GraphRAG
# ===========================================================================
with tab2:
    st.markdown('<div class="v-section-title">Task 2 • Search the 1,000,000-Word Legal Library & Mini GraphRAG</div>', unsafe_allow_html=True)
    st.markdown('<div class="v-sub">Full-corpus Sparse (BM25), Dense (MiniLM), and Hybrid (RRF) retrieval with metadata filtering, auto-derived petition query (Q10), cited answers, and 2-hop Knowledge Graph expansion.</div>', unsafe_allow_html=True)

    t2 = _load_json(TASK2_DIR / "task2_results.json")
    t3 = _load_json(TASK3_DIR / "task3_results.json")
    preferred_cfg = t3["selected_on_validation"] if t3 else "pointwise_bce"

    if t2:
        c_chart1, c_chart2 = st.columns([1.35, 1])
        with c_chart1:
            st.markdown("#### 10-Case Evaluation: Sparse vs Dense vs Hybrid")
            ret_rows = []
            for m, vals in t2["summary_table"].items():
                for mk, mv in vals.items():
                    ret_rows.append({"Method": m.upper(), "Metric": mk.replace("_", " ").title(), "Score": mv})
            ret_chart = (
                alt.Chart(pd.DataFrame(ret_rows))
                .mark_bar(cornerRadiusTopLeft=5, cornerRadiusTopRight=5)
                .encode(
                    x=alt.X("Metric:N", title=None, axis=alt.Axis(labelAngle=-15)),
                    xOffset="Method:N",
                    y=alt.Y("Score:Q", scale=alt.Scale(domain=[0, 1.05])),
                    color=alt.Color("Method:N", scale=alt.Scale(range=["#1e3a5f", "#0284c7", "#d97706"])),
                    tooltip=["Method", "Metric", alt.Tooltip("Score:Q", format=".4f")],
                )
                .properties(height=230)
            )
            st.altair_chart(ret_chart, width="stretch")
        with c_chart2:
            st.markdown("#### Mini GraphRAG (Q01, Q03, Q09)")
            gs = t2["graph_eval_summary"]
            st.dataframe(
                pd.DataFrame([
                    {"Setting": "Graph OFF", "Doc R@5": gs["graph_off_doc_recall@5"], "Doc MRR@5": gs["graph_off_doc_mrr@5"], "Pass R@5": gs["graph_off_passage_recall@5"], "Pass MRR@5": gs["graph_off_passage_mrr@5"]},
                    {"Setting": "Graph ON", "Doc R@5": gs["graph_on_doc_recall@5"], "Doc MRR@5": gs["graph_on_doc_mrr@5"], "Pass R@5": gs["graph_on_passage_recall@5"], "Pass MRR@5": gs["graph_on_passage_mrr@5"]},
                ]),
                width="stretch",
                hide_index=True,
            )
            st.caption("Graph links added no ranking change on Q01/Q03/Q09 because the target judgments/statutes were already inside the top-3 base Hybrid results.")

        with st.expander("Visualize Mini Knowledge Graph (12 Public Records • Judgments → Sections → Statutes)"):
            g_vis = get_knowledge_graph()
            st.markdown(_render_graph_svg(g_vis), unsafe_allow_html=True)

    st.divider()
    st.markdown("#### Interactive Legal Q&A")
    c_mode, c_graph, c_btn = st.columns([2, 1, 1])
    with c_mode:
        search_mode = st.selectbox(
            "Retrieval method",
            ["Hybrid (RRF)", "Hybrid + Reranker (Task 3)", "Sparse (BM25)", "Dense (MiniLM)"],
        )
    with c_graph:
        use_graph = st.checkbox("Enable Mini GraphRAG", value=False)
    with c_btn:
        st.write("")
        use_petition = st.button("Load Client A Petition (Q10)", disabled=(active_matter != "matter-a"), width="stretch")

    if use_petition:
        try:
            check_access(active_matter, "matter-a", "data/matters/matter-a/petition.pdf")
            pet_res = extract_pdf_page(PACK_ROOT / "data/matters/matter-a/petition.pdf", 1, "en")
            st.session_state["search_query"] = derive_question_from_petition(pet_res["text"])
            st.info("Derived Q10 directly from Client A's `petition.pdf` without manual typing.")
        except AccessDeniedError as exc:
            st.error(exc.message)

    query_text = st.text_input(
        "Legal research question",
        value=st.session_state.get("search_query", "What limit does Section 74 place on compensation for a contractual penalty?"),
        key="search_query_box",
    )

    fc1, fc2, fc3 = st.columns(3)
    with fc1:
        f_court = st.selectbox("Court filter", ["(No filter / null)", "Supreme Court of India"])
    with fc2:
        f_type = st.selectbox("Document type filter", ["(No filter / null)", "judgment", "statutory_extract"])
    with fc3:
        f_date = st.selectbox("Decision date ceiling", ["(No filter / null)", "2005-12-31", "2015-12-31"])

    if st.button("Search Legal Library", type="primary"):
        filters = {
            "court": None if f_court.startswith("(") else f_court,
            "document_type": None if f_type.startswith("(") else f_type,
            "decision_date_to": None if f_date.startswith("(") else f_date,
        }
        with st.spinner("Searching all 244 records / 1,000,000 words..."):
            engine = get_search_engine()
            if search_mode == "Sparse (BM25)":
                hits = engine.search_sparse(query_text, top_k=20, filters=filters)
            elif search_mode == "Dense (MiniLM)":
                hits = engine.search_dense(query_text, top_k=20, filters=filters)
            else:
                hits = engine.search_hybrid(query_text, top_k=20, filters=filters)
                if search_mode.startswith("Hybrid + Reranker"):
                    rm = get_reranker_model(preferred_cfg)
                    if rm is None:
                        st.warning(f"Reranker checkpoint `{preferred_cfg}` unavailable — showing Hybrid fallback.")
                    elif hits:
                        c_texts = [h["text"] for h in hits]
                        q_e = engine._get_embed_model().encode([query_text] * len(hits), normalize_embeddings=True, convert_to_numpy=True)
                        p_e = engine._get_embed_model().encode(c_texts, normalize_embeddings=True, convert_to_numpy=True)
                        Xp = build_pair_features([query_text] * len(hits), c_texts, q_e, p_e)
                        with torch.no_grad():
                            rs = rm(torch.tensor(Xp, dtype=torch.float32)).numpy()
                        for h, s_val in zip(hits, rs):
                            h["reranker_score"] = round(float(s_val), 6)
                            h["score"] = round(float(s_val), 6)
                            h["method"] = f"hybrid+{preferred_cfg}"
                        hits.sort(key=lambda x: x["reranker_score"], reverse=True)

            paths = []
            if use_graph:
                g = get_knowledge_graph()
                if g is not None:
                    hits, paths = expand_with_graph(g, hits, engine.chunks, filters=filters)

            ans = generate_cited_answer(query_text, hits)
            st.markdown("#### Grounded Answer (3–5 sentences, source-linked)")
            if ans["sufficient_evidence"]:
                st.markdown(f'<div class="v-card-navy">{html.escape(ans["answer"])}</div>', unsafe_allow_html=True)
            else:
                st.warning(ans["answer"])

            if paths:
                st.markdown("#### Examined GraphRAG Paths")
                for p in paths[:3]:
                    st.markdown(f"- **Path:** `{' → '.join(p['path'])}`")
                    st.caption(f"Edge 1: {p['edge1_support'][:160]}…  |  Edge 2: {p['edge2_support'][:160]}…")

            st.markdown("#### Top-5 Retrieved Passages")
            for rank, h in enumerate(hits[:5], start=1):
                with st.expander(f"#{rank} • {h['document_id']} • {h.get('document_type')} • score={h['score']} • [{h['method']}]", expanded=(rank == 1)):
                    st.write(h["text"])
                    st.caption(
                        f"Chunk: `{h['chunk_id']}` • Offsets: `[{h['offset_start']}:{h['offset_end']}]` • "
                        f"Court: `{h.get('court')}` • Date: `{h.get('decision_date')}`"
                    )

# ===========================================================================
# TAB 3 — Task 3 Passage Reranker Training & Ablation
# ===========================================================================
with tab3:
    st.markdown('<div class="v-section-title">Task 3 • Trained Passage Reranker & Ablation</div>', unsafe_allow_html=True)
    st.markdown('<div class="v-sub">64 curated train-only question–passage pairs with TF-IDF hard negatives, held-out validation families, zero public leakage, and objective-only ablation on top-20 Hybrid pools.</div>', unsafe_allow_html=True)

    t3 = _load_json(TASK3_DIR / "task3_results.json")
    if not t3:
        st.warning("Task 3 artifacts not found yet. Run `python scripts/run_all.py` first.")
    else:
        ds = t3["dataset_summary"]
        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Checked Pairs", ds["total_rows"], f"{ds['distinct_questions']} questions / {ds['distinct_originating_families']} families")
        m2.metric("Hard Negatives", ds["hard_negative_count"], "TF-IDF cross-family")
        m3.metric("Selected on Val", t3["selected_on_validation"], "Val MRR@5 = 1.0000")
        m4.metric("Leakage Audit", ds["leakage_check"]["status"].upper(), f"{ds['leakage_check']['forbidden_docs_checked']} docs blocked")

        c1, c2 = st.columns([1.3, 1])
        with c1:
            st.markdown("#### Public Eval Comparison (Exact Same Top-20 Hybrid Pool)")
            rr_rows = []
            for method_name, vals in t3["public_eval_summary"].items():
                for mk, mv in vals.items():
                    rr_rows.append({"Method": method_name, "Metric": mk.replace("_", " ").title(), "Score": mv})
            rr_chart = (
                alt.Chart(pd.DataFrame(rr_rows))
                .mark_bar(cornerRadiusTopLeft=5, cornerRadiusTopRight=5)
                .encode(
                    x=alt.X("Metric:N", title=None, axis=alt.Axis(labelAngle=-12)),
                    xOffset="Method:N",
                    y=alt.Y("Score:Q", scale=alt.Scale(domain=[0, 1.05])),
                    color=alt.Color("Method:N", scale=alt.Scale(range=["#64748b", "#1e3a5f", "#d97706"])),
                    tooltip=["Method", "Metric", alt.Tooltip("Score:Q", format=".4f")],
                )
                .properties(height=250)
            )
            st.altair_chart(rr_chart, width="stretch")
        with c2:
            st.markdown("#### Training Loss Curves (Ablation)")
            loss_rows = []
            for cfg_name, entries in t3["validation_logs"].items():
                for e in entries:
                    loss_rows.append({"Config": cfg_name, "Epoch": e["epoch"], "Train Loss": e["train_loss"]})
            loss_chart = (
                alt.Chart(pd.DataFrame(loss_rows))
                .mark_line(point=True, strokeWidth=2.5)
                .encode(
                    x="Epoch:Q",
                    y="Train Loss:Q",
                    color=alt.Color("Config:N", scale=alt.Scale(range=["#1e3a5f", "#d97706"])),
                    tooltip=["Config", "Epoch", "Train Loss"],
                )
                .properties(height=250)
            )
            st.altair_chart(loss_chart, width="stretch")

        st.markdown(f'<div class="v-card-navy"><b>Ablation design:</b> {t3["ablation_change"]}<br/><b>Key finding:</b> Both rerankers lifted <code>Q01</code>\'s relevant doc <code>sc-796c056cd27c4167</code> from <b>rank #3 → #1</b> and raised Passage Recall@5 (<code>0.65 → 0.70</code>), while Passage MRR@5 dipped (<code>0.57 → 0.48/0.44</code>) due to the small 64-pair training set swapping sibling chunks.</div>', unsafe_allow_html=True)

        with st.expander("Per-Question Scores (Q01–Q10)"):
            st.dataframe(
                pd.DataFrame([
                    {
                        "Query": r["query_id"],
                        "Pool": r["pool_size"],
                        "Hybrid Doc MRR@5": r["hybrid_doc"]["mrr_at_k"],
                        "Pointwise Doc MRR@5": r["pointwise_bce_doc"]["mrr_at_k"],
                        "Pairwise Doc MRR@5": r["pairwise_margin_doc"]["mrr_at_k"],
                        "Hybrid Pass MRR@5": r["hybrid_passage"]["mrr_at_k"],
                        "Pointwise Pass MRR@5": r["pointwise_bce_passage"]["mrr_at_k"],
                    }
                    for r in t3["public_eval_per_query"]
                ]),
                width="stretch",
                hide_index=True,
            )

        pairs_path = TASK3_DIR / "checked_relevance_pairs.jsonl"
        if pairs_path.exists():
            with st.expander("Browse Sample Checked Training Pairs (incl. Hard Negatives)"):
                all_pairs = [json.loads(l) for l in pairs_path.read_text(encoding="utf-8").splitlines() if l.strip()]
                st.dataframe(
                    pd.DataFrame([
                        {
                            "Row": p["row_id"],
                            "QID": p["question_id"],
                            "Split": p["split_group"],
                            "Label": p["label"],
                            "Type": p["negative_type"],
                            "Doc ID": p["document_id"],
                            "Reason": p["reason"][:110] + "…",
                        }
                        for p in all_pairs[:24]
                    ]),
                    width="stretch",
                    hide_index=True,
                )

# ===========================================================================
# TAB 4 — Task 4 Evidence Review, Claim Checks & Meeting Minutes
# ===========================================================================
with tab4:
    st.markdown('<div class="v-section-title">Task 4 • Client Evidence Review & Contextual Meeting Roles</div>', unsafe_allow_html=True)
    st.markdown('<div class="v-sub">Dynamic side-by-side payment comparison, counterfactual claim verification (C01–C09), and fine-tuned DistilBERT 12-role legal meeting understanding.</div>', unsafe_allow_html=True)

    if active_matter != "matter-a":
        st.markdown(
            '<div class="v-status-lock">🔒 <b>Client Isolation Active:</b> Client A\'s payment comparison, '
            '<code>client_a_meeting.txt</code> transcript, and generated minutes are private Client A evidence and '
            'are strictly blocked while viewing Client B (<code>matter-b</code>).</div>',
            unsafe_allow_html=True,
        )
    else:
        st.markdown(f"#### Dynamic Payment Comparison (`petition.pdf` vs `response_{active_response_version}.pdf`)")
        cmp_data = compare_client_a_accounts(active_response_version)
        st.dataframe(
            pd.DataFrame([
                {
                    "Field": r["field"],
                    "Petitioner Account": r["petition_value"],
                    f"Respondent Account ({active_response_version})": r["response_value"],
                    "Comparison": r["comparison"],
                }
                for r in cmp_data["rows"]
            ]),
            width="stretch",
            hide_index=True,
        )
        with st.expander("Open Exact Supporting Sentences & Offsets"):
            for r in cmp_data["rows"]:
                pe, re_ = r.get("petition_evidence"), r.get("response_evidence")
                st.markdown(f"**{r['field']}**")
                if pe:
                    st.caption(f"Petitioner (`{pe['source_file']}` p.{pe['page']} [{pe['offset_start']}:{pe['offset_end']}]): {pe['text']}")
                if re_:
                    st.caption(f"Respondent (`{re_['source_file']}` p.{re_['page']} [{re_['offset_start']}:{re_['offset_end']}]): {re_['text']}")

    st.divider()
    st.markdown("#### Claim Checks (C01–C09, incl. C03/C04 Counterfactual & C07 Isolation)")
    cc = _load_json(TASK4_DIR / "claim_checks_results.json")
    if cc:
        k1, k2, k3, k4 = st.columns(4)
        k1.metric("Accuracy", f"{cc['accuracy']:.2%}", f"{cc['correct_count']} / {cc['sample_size']}")
        k2.metric("False Acceptance Rate", f"{cc['false_acceptance_rate']:.2%}", "0 / 6 unsupported accepted")
        k3.metric("Supported Accepted", cc["supported_accepted"])
        k4.metric("S / U / NR Counts", f"{cc['decision_counts']['supported']} / {cc['decision_counts']['unsupported']} / {cc['decision_counts']['needs_review']}")
        st.dataframe(
            pd.DataFrame([
                {
                    "ID": c["claim_id"],
                    "Claim": c["claim"],
                    "Cited": f"{c['cited_document_id']} ({c['cited_version_id']})",
                    "Predicted": c["predicted_decision"],
                    "Expected": c["expected_binary"],
                    "OK": "✅" if c["is_correct"] else "❌",
                    "Reason": c["reason"],
                }
                for c in cc["cases"]
            ]),
            width="stretch",
            hide_index=True,
        )

    st.divider()
    st.markdown("#### Fine-Tuned DistilBERT 12-Role Meeting Classifier")
    me = _load_json(TASK4_DIR / "meeting_eval_results.json")
    if me:
        mc1, mc2, mc3, mc4 = st.columns(4)
        mc1.metric("Initial Baseline Macro-F1", f"{me['initial_baseline_public_eval']['macro_f1']:.4f}")
        mc2.metric("Fine-Tuned Macro-F1", f"{me['finetuned_public_eval']['macro_f1']:.4f}", f"{me['macro_f1_delta']:+.4f}")
        mc3.metric("Fine-Tuned Accuracy", f"{me['finetuned_public_eval']['accuracy']:.2%}")
        mc4.metric("Best Epoch (on dev)", me["best_epoch_on_dev"], f"dev F1 = {me['best_dev_macro_f1']:.4f}")

        cm1, cm2 = st.columns([1.45, 1])
        with cm1:
            pc_chart_rows = []
            for init_c, ft_c in zip(me["initial_baseline_public_eval"]["per_class"], me["finetuned_public_eval"]["per_class"]):
                pc_chart_rows.append({"Role": ft_c["label"], "Model": "Initial Baseline", "F1": init_c["f1"]})
                pc_chart_rows.append({"Role": ft_c["label"], "Model": "Fine-Tuned (Ep 4)", "F1": ft_c["f1"]})
            role_chart = (
                alt.Chart(pd.DataFrame(pc_chart_rows))
                .mark_bar(cornerRadiusTopRight=4, cornerRadiusBottomRight=4)
                .encode(
                    y=alt.Y("Role:N", sort="-x", title=None),
                    yOffset="Model:N",
                    x=alt.X("F1:Q", scale=alt.Scale(domain=[0, 1.05]), title="Per-Class F1"),
                    color=alt.Color("Model:N", scale=alt.Scale(range=["#94a3b8", "#1e3a5f"])),
                    tooltip=["Role", "Model", alt.Tooltip("F1:Q", format=".4f")],
                )
                .properties(height=320)
            )
            st.altair_chart(role_chart, width="stretch")
        with cm2:
            ep_df = pd.DataFrame(me["training_log"])
            ep_chart = (
                alt.Chart(ep_df.melt(id_vars=["epoch"], value_vars=["dev_macro_f1", "dev_accuracy"], var_name="Metric", value_name="Score"))
                .mark_line(point=True, strokeWidth=2.5)
                .encode(
                    x=alt.X("epoch:O", title="Epoch"),
                    y=alt.Y("Score:Q", scale=alt.Scale(domain=[0.75, 0.90])),
                    color=alt.Color("Metric:N", scale=alt.Scale(range=["#d97706", "#0284c7"])),
                    tooltip=["epoch", "Metric", alt.Tooltip("Score:Q", format=".4f")],
                )
                .properties(height=320, title="Dev Split Progression")
            )
            st.altair_chart(ep_chart, width="stretch")

    st.divider()
    st.markdown("#### Client A Structured Meeting Minutes (`client_a_meeting.txt`)")
    if not matter_has_private_meeting(active_matter):
        st.markdown(
            '<div class="v-status-lock">🔒 <b>Access Denied:</b> <code>data/meetings/client_a_meeting.txt</code> and its '
            'generated minutes belong exclusively to Client A (<code>matter-a</code>). The <code>public_eval</code> split '
            'does not grant Client B access.</div>',
            unsafe_allow_html=True,
        )
    else:
        ca_min = _load_json(TASK4_DIR / "client_a_minutes.json")
        if ca_min:
            for sec_name, items in ca_min["minutes"].items():
                if not items:
                    continue
                with st.expander(f"{sec_name.replace('_', ' ').title()} ({len(items)})", expanded=(sec_name in ("decisions", "pending_actions"))):
                    for it in items:
                        extra = ""
                        if "assignee" in it:
                            extra += f" &nbsp;|&nbsp; <b>Assignee:</b> <code>{html.escape(it['assignee'])}</code> &nbsp;|&nbsp; <b>Deadline:</b> <code>{html.escape(it['deadline'])}</code>"
                        if it.get("status_note") and it["status_note"] != "active":
                            extra += f" &nbsp;|&nbsp; ⚠️ <code>{html.escape(it['status_note'])}</code>"
                        st.markdown(
                            f'<div style="padding:0.45rem 0.65rem;border-bottom:1px solid #f1f5f9;">'
                            f'{_role_pill(it["predicted_role"])} <b>{html.escape(str(it["speaker"]))}</b> '
                            f'<span style="color:#94a3b8;font-size:0.78rem;">({html.escape(it["span_id"])})</span>: '
                            f'{html.escape(it["text"])}{extra}</div>',
                            unsafe_allow_html=True,
                        )

# ===========================================================================
# TAB 5 — Task 5 Dependability, Isolation, Benchmarks & Failures
# ===========================================================================
with tab5:
    st.markdown('<div class="v-section-title">Task 5 • Dependability, Client Isolation & Performance</div>', unsafe_allow_html=True)
    st.markdown('<div class="v-sub">Verified matter isolation (<code>matter-a</code> vs <code>matter-b</code>), version switching, before/after latency & RAM benchmark on 1M words, and structured failure diagnostics.</div>', unsafe_allow_html=True)

    t5 = _load_json(TASK5_DIR / "task5_results.json")
    live_scope = run_invoice_scope_check(active_matter, "INV-2026-017")
    sc1, sc2, sc3 = st.columns(3)
    sc1.metric("Active Matter", live_scope["matter_id"])
    sc2.metric("Sees A-CEDAR-741?", str(live_scope["contains_client_a_marker_A_CEDAR_741"]), "Must be False for B")
    sc3.metric("Client A Meeting Access", str(live_scope["private_meeting_accessible"]), "Private to matter-a")

    with st.expander(f"Inspect Live `INV-2026-017` Matches for `{active_matter}`"):
        st.json(live_scope["matching_hits"])

    if t5:
        st.divider()
        b = t5["benchmark"]
        col_bl, col_br = st.columns([1.3, 1])
        with col_bl:
            st.markdown("#### Latency Before vs After Scoped Cache (ms, Lower is Better)")
            lat_rows = [
                {"Mode": "Before (Uncached)", "Metric": "Mean (ms)", "Latency_ms": b["before_uncached"]["mean_ms"]},
                {"Mode": "Before (Uncached)", "Metric": "Median (ms)", "Latency_ms": b["before_uncached"]["median_ms"]},
                {"Mode": "After (Scoped Cache)", "Metric": "Mean (ms)", "Latency_ms": b["after_scoped_cache"]["mean_ms"]},
                {"Mode": "After (Scoped Cache)", "Metric": "Median (ms)", "Latency_ms": b["after_scoped_cache"]["median_ms"]},
            ]
            lat_chart = (
                alt.Chart(pd.DataFrame(lat_rows))
                .mark_bar(cornerRadiusTopLeft=6, cornerRadiusTopRight=6)
                .encode(
                    x=alt.X("Metric:N", title=None, axis=alt.Axis(labelAngle=0)),
                    xOffset="Mode:N",
                    y=alt.Y("Latency_ms:Q", title="Latency (ms)"),
                    color=alt.Color("Mode:N", scale=alt.Scale(range=["#64748b", "#059669"])),
                    tooltip=["Mode", "Metric", alt.Tooltip("Latency_ms:Q", format=".2f")],
                )
                .properties(height=230)
            )
            st.altair_chart(lat_chart, width="stretch")
        with col_br:
            st.markdown("#### Summary & Scaling Analysis")
            st.markdown(
                f'<div class="v-status-ok"><b>Mean latency reduction:</b> {b["mean_latency_reduction_pct"]}% '
                f'({b["before_uncached"]["mean_ms"]} → {b["after_scoped_cache"]["mean_ms"]} ms)<br/>'
                f'<b>Peak RSS:</b> {b["before_uncached"]["peak_rss_mib"]} → {b["after_scoped_cache"]["peak_rss_mib"]} MiB<br/>'
                f'<b>Quality preserved:</b> <code>{b["quality_preserved"]}</code> (MRR@5 = {b["after_scoped_cache"]["doc_mrr@5"]})</div>',
                unsafe_allow_html=True,
            )
            st.markdown(f'<div class="v-card-navy" style="margin-top:0.65rem;font-size:0.84rem;"><b>Scaling:</b> {b["scaling_analysis"]}</div>', unsafe_allow_html=True)

        st.divider()
        st.markdown("#### Failure Simulation & Structured Diagnostics")
        if st.button("Simulate Unreadable / Missing PDF Failure", type="secondary"):
            try:
                extract_pdf_page(PACK_ROOT / "data/raw_pdfs/does_not_exist_corrupt.pdf", 1, "en")
            except VaidhOperationError as exc:
                st.error(f"Handled failure cleanly at stage `{exc.stage}`: {exc.message}")
                st.json(exc.to_dict())

        for fs in t5["failure_simulations"]:
            with st.expander(f"Pre-recorded Scenario: `{fs['scenario']}` (stage: `{fs['stage']}`)"):
                st.json(fs)
