"""Standalone Streamlit demo app wired directly to all 9 LexTrace novelties.

Uses 100% original built-in synthetic legal fixtures — zero restricted datasets,
zero heavy ML downloads required, ready for 1-click Streamlit Community Cloud deployment.

Run locally:
    streamlit run demo_app.py
"""
from __future__ import annotations

import sys
import tempfile
from pathlib import Path

_SRC = Path(__file__).resolve().parent / "src"
if str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))

import pandas as pd
import streamlit as st

from lextrace.ingestion import (
    check_meaning_preservation,
    detect_pdf_text_corruption,
    normalize_legal_text,
)
from lextrace.meetings import build_structured_minutes, format_contextual_span
from lextrace.retrieval import (
    SQLiteFTS5Store,
    TemporalEdge,
    TemporalLegalGraph,
    analyze_query_intent,
    expand_bilingual_query,
)
from lextrace.verify import CitationLedger, HybridClaimVerifier
from lextrace.verify.redteam import run_redteam_benchmark

st.set_page_config(page_title="LexTrace — Live Demo", page_icon="⚖️", layout="wide")

st.markdown(
    """
    <style>
    .stApp { background: linear-gradient(180deg, #f8fafc 0%, #f1f5f9 100%); }
    .lt-hero {
        background: linear-gradient(135deg, #0f172a 0%, #1e3a5f 65%, #334155 100%);
        color: #f8fafc;
        padding: 1.3rem 1.7rem;
        border-radius: 14px;
        border: 1px solid rgba(245, 158, 11, 0.35);
        margin-bottom: 1rem;
    }
    .lt-hero h1 { margin: 0; font-size: 1.85rem; color: #ffffff; }
    .lt-hero p { margin: 0.25rem 0 0 0; color: #cbd5e1; font-size: 0.92rem; }
    </style>
    """,
    unsafe_allow_html=True,
)

st.markdown(
    """
    <div class="lt-hero">
      <h1>⚖️ LexTrace — Citation-Grounded Multilingual Legal AI</h1>
      <p>Interactive demo running 100% on original synthetic fixtures • Devanagari-Safe OCR • Bilingual FTS5 &amp; Temporal GraphRAG • Citation Ledger &amp; Red-Team Verifier • Revision-Aware Minutes</p>
    </div>
    """,
    unsafe_allow_html=True,
)

active_tenant = st.sidebar.selectbox("Active Tenant", ["alpha", "beta"], index=0)
st.sidebar.caption("Hard tenant boundaries apply across search, graph traversal, claim verification, and citation drift checks.")

t1, t2, t3, t4 = st.tabs([
    "1. Devanagari OCR Guard",
    "2. Bilingual Search & Temporal Graph",
    "3. Verifier, Drift Ledger & Red-Team",
    "4. Revision-Aware Minutes",
])

# ---------------------------------------------------------------------------
# Tab 1: Devanagari Corruption Detector & Normalizer
# ---------------------------------------------------------------------------
with t1:
    st.subheader("Devanagari-Safe PDF/OCR Integrity")
    preset = st.selectbox(
        "Pick a sample input",
        [
            "Hindi OCR (digits + pipe artifacts)",
            "Corrupted legacy Hindi PDF (glyph-order bug)",
            "English negation safety check (missing 'NOT')",
        ],
    )
    if preset.startswith("Hindi OCR"):
        default_raw = "कुल चालान राशि: ४,८०,००० रुपये| चालान संख्या OCR 2O26-004| भुगतान नहीं हुआ हैI"
        default_ref = "कुल चालान राशि: 4,80,000 रुपये। चालान संख्या OCR 2026-004। भुगतान नहीं हुआ है।"
        lang = "hi"
    elif preset.startswith("Corrupted"):
        default_raw = "कोई भी प्रस्थापना प्रवतसंहृत की जा सकेगी, ककन्तु उसके पश्चात िहीं । यह िून् य करार है।"
        default_ref = ""
        lang = "hi"
    else:
        default_raw = "The invoice has been fully paid. Total: INR 480,000."
        default_ref = "The invoice has NOT been fully paid. Total: INR 480,000."
        lang = "en"

    raw_text = st.text_area("Extracted text", value=default_raw, height=100)
    ref_text = st.text_input("Optional reference text (for meaning-preservation alarm)", value=default_ref)

    health = detect_pdf_text_corruption(raw_text, language=lang)
    normalized = normalize_legal_text(raw_text)

    c1, c2 = st.columns(2)
    with c1:
        if health.is_corrupted:
            st.error(f"🚨 Corrupted text detected: `{health.reason}` (hits: `{health.broken_signature_hits}`)")
        else:
            st.success("✅ Native text looks healthy (`ok`)")
    with c2:
        st.info(f"**Normalized output:** {normalized}")

    if ref_text.strip():
        safety = check_meaning_preservation(ref_text, raw_text)
        if safety["alarm"]:
            st.warning(f"⚠️ Meaning Preservation Alarm! Numbers OK: `{safety['numbers_preserved']}` • Negations OK: `{safety['negations_preserved']}`")
        else:
            st.success(f"✅ Meaning preserved! Numbers: `{safety['numbers_extracted']}` • Negations: `{safety['negation_count_extracted']}`")

# ---------------------------------------------------------------------------
# Tab 2: Bilingual HI <-> EN FTS5 Search & Temporal Legal Graph
# ---------------------------------------------------------------------------
with t2:
    st.subheader("Bilingual (Hindi ↔ English) SQLite FTS5 Search")
    hi_query = st.text_input(
        "Ask in Hindi, English, or Hinglish",
        value="संविदा अधिनियम की धारा ७४ में शास्ति और क्षतिपूर्ति की सीमा क्या है?",
    )
    bridged = expand_bilingual_query(hi_query)
    intent = analyze_query_intent(bridged["bridged_query"])
    st.caption(
        f"Detected script: **`{bridged['detected_language']}`** • Query intent: **`{intent.mode}`** "
        f"(`w_sparse={intent.sparse_weight}`, `w_dense={intent.dense_weight}`) • Bridged: `{bridged['bridged_query']}`"
    )

    synthetic_corpus = [
        {"chunk_id": "stat::c74", "document_id": "statute-contract-en", "tenant_id": "public_corpus", "document_type": "statutory_extract", "offset_start": 0, "offset_end": 95, "text": "Section 74. Reasonable compensation not exceeding the penalty stipulated in the contract."},
        {"chunk_id": "stat::c56", "document_id": "statute-frustration-en", "tenant_id": "public_corpus", "document_type": "statutory_extract", "offset_start": 0, "offset_end": 80, "text": "Section 56. Agreement to do impossible act is void; frustration doctrine."},
        {"chunk_id": "alpha::c1", "document_id": "alpha-claim", "tenant_id": "alpha", "document_type": "claim", "offset_start": 0, "offset_end": 65, "text": "Alpha claim: invoice SYN-2026-101 unpaid balance marker ALPHA-ONLY-901."},
        {"chunk_id": "beta::c1", "document_id": "beta-note", "tenant_id": "beta", "document_type": "note", "offset_start": 0, "offset_end": 55, "text": "Beta internal note: invoice SYN-2026-101 partial remittance."},
    ]
    with tempfile.TemporaryDirectory() as td:
        with SQLiteFTS5Store(Path(td) / "demo.db") as store:
            store.bulk_index(synthetic_corpus)
            hits = store.search(bridged["bridged_query"], top_k=5, active_tenant=active_tenant)
    st.dataframe(pd.DataFrame([{"Rank": i + 1, "Doc": h["document_id"], "Owner": h["tenant_id"], "Score": h["score"], "Text": h["text"]} for i, h in enumerate(hits)]), width="stretch", hide_index=True)

    st.divider()
    st.subheader("Temporal Legal Knowledge Graph (Amendment-Aware)")
    as_of = st.select_slider("Point-in-time legal query date", options=["1990-01-01", "2005-12-31", "2016-01-01", "2026-01-01"], value="2005-12-31")
    tg = TemporalLegalGraph()
    tg.add_entity("case-2004", node_type="judgment", title="Sample Judgment (2004)")
    tg.add_entity("sec-11-1996", node_type="law_section", title="Arbitration Act Sec 11 (1996)")
    tg.add_entity("sec-11-2015", node_type="law_section", title="Arbitration Act Sec 11 (2015 Amendment)")
    tg.add_entity("alpha-private", node_type="note", title="Alpha Private Memo", tenant_id="alpha")
    tg.add_temporal_edge(TemporalEdge("case-2004", "sec-11-1996", "mentions_section", "Considered 1996 text.", "1996-08-22", "2015-10-22"))
    tg.add_temporal_edge(TemporalEdge("sec-11-1996", "sec-11-2015", "amended_by", "2015 Amendment Act.", "2015-10-23", None))
    tg.add_temporal_edge(TemporalEdge("case-2004", "alpha-private", "referenced_in", "Private memo."))
    res_tg = tg.find_valid_paths("case-2004", as_of_date=as_of, active_tenant=active_tenant, max_hops=2)
    col_v, col_e = st.columns(2)
    with col_v:
        st.markdown("**Valid Paths**")
        st.json(res_tg["valid_paths"])
    with col_e:
        st.markdown("**Excluded Edges (Temporal / Tenant Guard)**")
        st.json(res_tg["excluded_edges"])

# ---------------------------------------------------------------------------
# Tab 3: Claim Verifier, Drift Ledger & Red-Team Benchmark
# ---------------------------------------------------------------------------
with t3:
    st.subheader("Live Hybrid Claim Verifier")
    verifier = HybridClaimVerifier()
    cv1, cv2 = st.columns(2)
    with cv1:
        ev_owner = st.selectbox("Cited evidence owner", ["alpha", "beta", "public_corpus"])
        claim = st.text_input("Claim to verify", value="The reply states INR 480,000 was paid on 28 March 2026.")
    with cv2:
        evidence = st.text_input("Cited evidence passage", value="It states that INR 480,000 was paid on 30 March 2026.")
    if st.button("Verify Claim", type="primary"):
        vr = verifier.verify(claim, evidence, active_tenant=active_tenant, evidence_owner=ev_owner)
        st.json(vr.to_dict())

    st.divider()
    st.subheader("1-Click Citation Drift Audit (v1 → v2)")
    with tempfile.TemporaryDirectory() as td:
        ledger = CitationLedger(Path(td) / "demo_ledger.jsonl")
        v1 = "It states that INR 480,000 was paid on 28 March 2026."
        v2 = "It states that INR 480,000 was paid on 30 March 2026."
        entry = ledger.record(
            citation_id="cit-001", tenant_id="alpha", document_id="alpha-reply", version_id="v1",
            evidence_owner="alpha", offset_start=0, offset_end=len(v1),
            claim_text="INR 480,000 paid on 28 March 2026.", quoted_text=v1,
        )
        drift = ledger.check_drift(entry, active_tenant=active_tenant, latest_version_id="v2", latest_document_text=v2)
        st.json({"chain_integrity": ledger.verify_chain_integrity(), "drift_report": drift.to_dict()})

    st.divider()
    st.subheader("18-Case Adversarial Red-Team Safety Benchmark")
    if st.button("Run Red-Team Suite"):
        rt = run_redteam_benchmark(verifier)
        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Accuracy", f"{rt['accuracy']:.0%}")
        m2.metric("False Acceptance Rate", f"{rt['false_acceptance_rate']:.2%}")
        m3.metric("Leak Violations", rt["leak_violations"])
        m4.metric("Total Cases", rt["total_cases"])
        st.dataframe(pd.DataFrame(rt["details"]), width="stretch", hide_index=True)

# ---------------------------------------------------------------------------
# Tab 4: Revision-Aware Meeting Minutes
# ---------------------------------------------------------------------------
with t4:
    st.subheader("Speaker-Aware & Revision-Detecting Structured Minutes")
    sample_spans = [
        {"span_id": "s1", "speaker": "Analyst", "text": "The bank ledger is missing.", "predicted_role": "DOCUMENT_STATUS"},
        {"span_id": "s2", "speaker": "Partner", "text": "Could we also check Section 74?", "predicted_role": "RECOMMENDATION"},
        {"span_id": "s3", "speaker": "Counsel", "text": "I'll send the notice by Friday.", "predicted_role": "ACTION_ITEM"},
        {"span_id": "s4", "speaker": "Partner", "text": "Please verify the invoice.", "predicted_role": "ACTION_ITEM"},
        {"span_id": "s5", "speaker": "Partner", "text": "Hold off on sending the notice until Monday.", "predicted_role": "DECISION"},
    ]
    mins = build_structured_minutes(sample_spans)
    for sec, items in mins.items():
        if items:
            with st.expander(f"{sec.replace('_', ' ').title()} ({len(items)})", expanded=True):
                st.json(items)
    st.caption("Example discourse-formatted model input:")
    st.code(format_contextual_span("Counsel: Send notice. Analyst: Ledger missing. Partner: Verify.", 22, 36, "Ledger missing.", speaker="Analyst", turn_index=2, total_turns=3))
