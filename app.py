"""
Maatram Foundation · Admission Document Verification Desk
MH26-01 | Software Track | Maatram Community Theme

Classical Multi-Document Intake, Cross-Document Corroboration & Trustworthiness Analysis.
Zero Generative AI / LLM · OpenCV + Tesseract OCR + Deterministic Rule Engine.
"""

from __future__ import annotations

import csv
import html
import io
import json
import logging
from pathlib import Path
import time
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from PIL import Image
import streamlit as st

# ── Project modules ──────────────────────────────────────────────────────────
from review_queue import ReviewQueueDB
from rules import get_rules
from validators.marksheet import validate_marksheet, MarkSheetValidationReport
from validators.photo import (
    validate_profile_photo,
    PhotoValidationReport,
    compare_aadhaar_and_passport_photos,
)
from validators.tesseract_utils import is_tesseract_available, find_tesseract_binary
from validators.documents.aadhaar import parse_aadhaar, AadhaarData
from validators.documents.ration_card import parse_ration_card, RationCardData
from validators.documents.income_cert import parse_income_certificate, IncomeCertData, MAATRAM_INCOME_CEILING
from validators.documents.applicant_statement import (
    parse_applicant_statement,
    ApplicantStatementData,
)
from validators.documents.certificates import (
    parse_community_certificate,
    parse_transfer_certificate,
    parse_death_certificate,
    parse_disability_certificate,
    CommunityCertData,
    TransferCertData,
    DeathCertData,
    DisabilityCertData,
)
from validators.trust_engine import verify_dossier, DossierVerificationReport, VerificationRow

# ── Logging ───────────────────────────────────────────────────────────────────
logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(name)s: %(message)s")
logger = logging.getLogger("app")

# ── Paths ────────────────────────────────────────────────────────────────────
BASE_DIR = Path(__file__).resolve().parent
SAMPLE_DATA_DIR = BASE_DIR / "sample_data"
DOSSIERS_DIR = SAMPLE_DATA_DIR / "ngo_dossiers"
INDEX_CSV = SAMPLE_DATA_DIR / "ngo_applications.csv"
REPORTS_DIR = BASE_DIR / "reports"
REPORTS_DIR.mkdir(parents=True, exist_ok=True)

# ── Page Config ───────────────────────────────────────────────────────────────
st.set_page_config(
    layout="wide",
    page_title="Maatram Foundation · Admission Verification Desk",
    page_icon="🎓",
    initial_sidebar_state="expanded",
)

# ── Classical Institutional Styling ───────────────────────────────────────────
st.markdown(
    """
    <style>
    /* ── Classical Institutional Theme ──────────────────────────────────────── */
    :root {
      --gov-navy: #0f2744;
      --gov-slate: #334155;
      --gov-border: #cbd5e1;
      --gov-bg: #f8fafc;
      --gov-card-bg: #ffffff;
      --gov-gold: #b45309;
      --gov-green: #15803d;
      --gov-red: #b91c1c;
    }

    html, body, [class*="css"] {
      font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, Helvetica, Arial, sans-serif !important;
      color: #1e293b;
    }

    /* Classical Header */
    .ngo-header {
      background: #0f2744;
      border-bottom: 4px solid #b45309;
      border-radius: 6px;
      padding: 1.2rem 1.8rem;
      margin-bottom: 1.2rem;
      color: #ffffff;
    }
    .ngo-header h1 {
      color: #ffffff !important;
      font-size: 1.7rem !important;
      font-weight: 700 !important;
      letter-spacing: -0.01em !important;
      margin: 0 !important;
      padding: 0 !important;
    }
    .ngo-header p {
      color: #e2e8f0 !important;
      font-size: 0.88rem !important;
      margin: 0.25rem 0 0 !important;
      font-weight: 400;
    }

    /* Prevent columns from overflowing/overlapping when the sidebar is open */
    [data-testid="stColumn"] {
      min-width: 0 !important;
    }
    [data-testid="stHorizontalBlock"] {
      align-items: flex-start;
    }
    [data-testid="stMarkdownContainer"] {
      min-width: 0;
    }

    /* Workflow Step Headers */
    .workflow-banner {
      background: #f1f5f9;
      border: 1px solid #cbd5e1;
      border-left: 4px solid #0f2744;
      border-radius: 4px;
      padding: 0.6rem 1rem;
      font-weight: 600;
      font-size: 0.92rem;
      color: #0f2744;
      margin-bottom: 0.8rem;
      overflow-wrap: anywhere;
    }

    /* KPI Summary Cards */
    .kpi-card {
      background: #ffffff;
      border: 1px solid #cbd5e1;
      border-radius: 6px;
      padding: 0.9rem 1.1rem;
      box-shadow: 0 1px 3px rgba(0,0,0,0.05);
      margin-bottom: 0.5rem;
    }
    .kpi-card .label {
      font-size: 0.74rem;
      color: #64748b;
      font-weight: 600;
      text-transform: uppercase;
      letter-spacing: 0.04em;
    }
    .kpi-card .value {
      font-size: 1.8rem;
      font-weight: 700;
      color: #0f2744;
      line-height: 1.2;
      margin: 0.15rem 0;
    }
    .kpi-card .sub {
      font-size: 0.78rem;
      color: #475569;
    }
    .kpi-green { border-top: 3px solid #15803d; }
    .kpi-amber { border-top: 3px solid #b45309; }
    .kpi-red   { border-top: 3px solid #b91c1c; }

    /* Classical Status Badges */
    .badge-match, .badge-verified, .badge-mismatch, .badge-conflict,
    .badge-uncertain, .badge-missing {
      display: inline-block;
      white-space: nowrap;
      line-height: 1.25;
    }
    .badge-match    { background: #dcfce7; color: #15803d; border: 1px solid #bbf7d0; border-radius: 4px; padding: 2px 8px; font-size: 0.78rem; font-weight: 600; }
    .badge-verified { background: #e0f2fe; color: #0369a1; border: 1px solid #bae6fd; border-radius: 4px; padding: 2px 8px; font-size: 0.78rem; font-weight: 600; }
    .badge-mismatch { background: #fee2e2; color: #b91c1c; border: 1px solid #fecaca; border-radius: 4px; padding: 2px 8px; font-size: 0.78rem; font-weight: 600; }
    .badge-conflict { background: #fef2f2; color: #991b1b; border: 1px solid #f87171; border-radius: 4px; padding: 2px 8px; font-size: 0.78rem; font-weight: 700; }
    .badge-uncertain{ background: #fef3c7; color: #b45309; border: 1px solid #fde68a; border-radius: 4px; padding: 2px 8px; font-size: 0.78rem; font-weight: 600; }
    .badge-missing  { background: #f1f5f9; color: #64748b; border: 1px solid #e2e8f0; border-radius: 4px; padding: 2px 8px; font-size: 0.78rem; font-weight: 600; }

    /* Risk Tier Banners */
    .risk-low {
      background: #f0fdf4; border: 1px solid #86efac; border-left: 5px solid #15803d;
      border-radius: 4px; padding: 0.75rem 1rem; color: #166534; font-weight: 600;
    }
    .risk-med {
      background: #fffbeb; border: 1px solid #fde68a; border-left: 5px solid #b45309;
      border-radius: 4px; padding: 0.75rem 1rem; color: #92400e; font-weight: 600;
    }
    .risk-high {
      background: #fef2f2; border: 1px solid #fca5a5; border-left: 5px solid #b91c1c;
      border-radius: 4px; padding: 0.75rem 1rem; color: #991b1b; font-weight: 600;
    }
    .risk-banner { max-width: 100%; overflow-wrap: anywhere; }
    .risk-banner .risk-score {
      font-size: clamp(1.15rem, 1.7vw, 1.85rem);
      font-weight: 700;
      line-height: 1.2;
      margin: 0.25rem 0;
      overflow-wrap: anywhere;
    }

    /* Verification Data Table */
    .evidence-table-wrap {
      width: 100%;
      max-width: 100%;
      overflow-x: auto;
      margin-bottom: 1rem;
      background: #ffffff;
      color: #1e293b;
      border-radius: 4px;
    }
    .evidence-table {
      width: 100%;
      min-width: 600px;
      table-layout: fixed;
      border-collapse: collapse;
      font-size: 0.82rem;
      background: #ffffff;
      color: #1e293b;
      border: 1px solid #cbd5e1;
      margin-bottom: 0;
    }
    .evidence-table th {
      background: #f8fafc;
      color: #334155;
      font-weight: 600;
      text-align: left;
      padding: 8px 8px;
      border-bottom: 2px solid #cbd5e1;
      border-right: 1px solid #e2e8f0;
      overflow-wrap: anywhere;
      word-break: break-word;
    }
    .evidence-table td {
      background: #ffffff;
      color: #1e293b;
      padding: 8px 8px;
      border-bottom: 1px solid #e2e8f0;
      border-right: 1px solid #e2e8f0;
      vertical-align: top;
      overflow-wrap: anywhere;
      word-break: break-word;
    }
    .evidence-table th:last-child,
    .evidence-table td:last-child {
      text-align: center;
      white-space: nowrap;
      overflow-wrap: normal;
      word-break: normal;
      padding-left: 6px;
      padding-right: 6px;
    }
    .evidence-table tr:hover td { background: #f8fafc; }
    .evidence-proof-snippet {
      font-size: 0.78rem;
      color: #334155;
      overflow-wrap: anywhere;
      word-break: break-word;
    }

    [data-testid="stButton"] button {
      border-radius: 4px !important;
      font-weight: 600 !important;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

# ── Header Banner ─────────────────────────────────────────────────────────────
st.markdown(
    """
    <div class="ngo-header">
      <h1>🎓 Maatram Foundation · Admission Document Verification Desk</h1>
      <p>Higher Education Scholarship Verification · Multi-Document Corroboration & Socioeconomic Hardship Authentication</p>
    </div>
    """,
    unsafe_allow_html=True,
)

# ── Tesseract Banner ──────────────────────────────────────────────────────────
_TESSERACT_OK = is_tesseract_available()
if not _TESSERACT_OK:
    st.error("⚠️ Tesseract OCR engine not found. Please install Tesseract-OCR to enable image text extraction.")

# ── Session State Initializer ─────────────────────────────────────────────────
def _ss(k: str, v: Any = None) -> Any:
    if k not in st.session_state:
        st.session_state[k] = v
    return st.session_state[k]

_ss("dossier_report", None)
_ss("active_applicant_meta", {})
_ss("decision_history", [])

# ── Load NGO Applications Index ───────────────────────────────────────────────
@st.cache_data
def _load_application_index() -> List[Dict[str, str]]:
    if not INDEX_CSV.exists():
        return []
    with open(INDEX_CSV, "r", encoding="utf-8") as f:
        return list(csv.DictReader(f))

apps_list = _load_application_index()

# ── Sidebar: Dossier Selector & Quick Navigation ──────────────────────────────
with st.sidebar:
    st.markdown("### 📋 Applicant Dossiers")
    st.caption("Select a synthetic admission packet or create a new student application.")

    # Compute next sequential roll/application ID and filter out already Approved/Rejected dossiers
    import re as _re
    _max_num = 0
    for _a in apps_list:
        _m = _re.search(r'APP-MTM-(\d+)', _a.get("application_id", ""))
        if _m:
            _max_num = max(_max_num, int(_m.group(1)))
    _decided_ids = set()
    try:
        for _q in ReviewQueueDB().get_items():
            _m = _re.search(r'APP-MTM-(\d+)', _q.application_id or "")
            if _m:
                _max_num = max(_max_num, int(_m.group(1)))
            if _q.status in ("Approved for Scholarship", "Rejected"):
                _decided_ids.add(_q.application_id)
    except Exception:
        pass
    next_app_id = f"APP-MTM-{_max_num + 1:03d}"

    pending_apps = [a for a in apps_list if a["application_id"] not in _decided_ids]
    new_student_label = f"➕ New Student ({next_app_id})"
    app_options = [f"{a['application_id']} · {a['candidate_name']} ({a['scenario'][:28]}...)" for a in pending_apps]
    app_options.append(new_student_label)

    selected_app_label = st.selectbox(
        "Candidate Dossier",
        app_options,
        index=0,
    )

    if selected_app_label == new_student_label:
        st.session_state["active_applicant_meta"] = {
            "application_id": next_app_id,
            "name": "",
            "dob": "",
            "gender": "Female",
            "annual_income": 0,
            "parent_status": "Both Parents Alive",
            "community": "MBC",
            "is_new_student": True,
        }
    elif apps_list and selected_app_label:
        sel_id = selected_app_label.split(" · ")[0]
        sel_rec = next((a for a in apps_list if a["application_id"] == sel_id), None)
        if sel_rec:
            meta_path = BASE_DIR / sel_rec["meta_json_path"]
            if meta_path.exists():
                with open(meta_path, "r", encoding="utf-8") as f:
                    st.session_state["active_applicant_meta"] = json.load(f)

    active_meta = st.session_state.get("active_applicant_meta", {})

    st.markdown("---")
    st.markdown("### 🏛️ Maatram Norms")
    st.markdown(
        """
        - **Income Limit**: ≤ ₹1,20,000 / year
        - **Priority**: AAY Card, Orphans, Single Mother, First-Gen, Disabled
        - **Min Academic Mark**: ≥ 50% in all subjects
        - **Mandatory Docs**: Marksheet, Aadhaar, Income Cert, Ration Card
        """
    )
    st.markdown("---")
    st.caption("Verification Engine: Classical CV + OCR (Zero GenAI)")


# ── TAB STRUCTURE ─────────────────────────────────────────────────────────────
tab_verify, tab_queue, tab_analytics, tab_rules = st.tabs([
    "🔍 Admission Verification (3-Step Desk)",
    "📋 Verification Queue & Audit Trail",
    "📊 Maatram Admission Analytics",
    "⚙️ Verification Rules & Policy",
])


# ═══════════════════════════════════════════════════════════════════════════════
# TAB 1: ADMISSION VERIFICATION (3-STEP DESK)
# ═══════════════════════════════════════════════════════════════════════════════
with tab_verify:
    col1, col2, col3 = st.columns([3, 6.2, 3.2])

    # ──────────────────────────────────────────────────────────────────────────
    # COLUMN 1: WHAT THE VERIFIER SEES FIRST (INTAKE DOSSIER)
    # ──────────────────────────────────────────────────────────────────────────
    with col1:
        st.markdown('<div class="workflow-banner">1 · What the Verifier Sees First (Intake)</div>', unsafe_allow_html=True)

        app_id_default = active_meta.get("application_id", next_app_id)
        if active_meta.get("is_new_student"):
            app_id_val = st.text_input("Application / Roll Reference", value=app_id_default, key=f"app_id_{app_id_default}")
        else:
            app_id_val = app_id_default
            st.markdown(f"**Application Reference:** `{app_id_val}`")

        # Candidate Form Data Inputs (keyed by dossier ID so switching to New Student clears fields)
        comm_opts = ["MBC", "BC", "BCM", "SC", "SCA", "ST", "OC"]
        default_comm = str(active_meta.get("community", "MBC")).upper()
        comm_idx = comm_opts.index(default_comm) if default_comm in comm_opts else 0
        with st.expander("👤 Applicant Information", expanded=True):
            cand_name = st.text_input("Full Name", value=active_meta.get("name", ""), placeholder="Enter student full name", key=f"name_{app_id_default}")
            cand_dob = st.text_input("Date of Birth", value=active_meta.get("dob", ""), placeholder="DD/MM/YYYY or DD-MM-YYYY", key=f"dob_{app_id_default}")
            cand_gender = st.selectbox("Gender", ["Female", "Male", "Transgender"], index=0 if active_meta.get("gender", "Female") == "Female" else 1, key=f"gender_{app_id_default}")
            cand_income = st.number_input("Annual Family Income (₹)", value=int(active_meta.get("annual_income", 0)), step=5000, key=f"income_{app_id_default}")
            cand_parent = st.text_input("Parent Status / Hardship", value=active_meta.get("parent_status", "Both Parents Alive"), key=f"parent_{app_id_default}")
            cand_comm = st.selectbox("Community", comm_opts, index=comm_idx, key=f"comm_{app_id_default}")

        # Upload / Pre-loaded Document Slots
        with st.expander("📁 Uploaded Credentials Dossier", expanded=True):
            st.caption("Upload documents or inspect pre-loaded synthetic credentials:")

            # Academic Mark Sheet
            up_ms = st.file_uploader("1. Mark Sheet (10th / 12th)", type=["png", "jpg", "jpeg", "pdf", "docx", "doc", "txt"], key="up_ms")
            if up_ms is not None:
                file_extension = Path(up_ms.name).suffix.lower()
                if file_extension not in [".png", ".jpg", ".jpeg", ".pdf", ".docx", ".doc", ".txt"]:
                    st.error("Please upload a valid Mark Sheet (png, jpg, jpeg, pdf, docx, doc, txt).")
                    up_ms = None
            pre_ms = active_meta.get("marksheet_file")
            if pre_ms and not up_ms:
                st.caption(f"✓ Attached: `{Path(pre_ms).name}`")

            # Profile Photo
            up_photo = st.file_uploader("2. Passport Photo", type=["png", "jpg", "jpeg"], key="up_photo")
            if up_photo is not None:
                file_extension = Path(up_photo.name).suffix.lower()
                if file_extension not in [".png", ".jpg", ".jpeg"]:
                    st.error("Please upload a valid Passport Photo (png, jpg, jpeg).")
                    up_photo = None
            pre_photo = active_meta.get("photo_file")
            if pre_photo and not up_photo:
                st.caption(f"✓ Attached: `{Path(pre_photo).name}`")

            # Aadhaar Card
            up_aadhaar = st.file_uploader("3. Aadhaar Card (QR / OCR)", type=["png", "jpg", "jpeg", "pdf"], key="up_aadhaar")
            if up_aadhaar is not None:
                file_extension = Path(up_aadhaar.name).suffix.lower()
                if file_extension not in [".png", ".jpg", ".jpeg", ".pdf"]:
                    st.error("Please upload a valid Aadhaar Card (png, jpg, jpeg, pdf).")
                    up_aadhaar = None
            pre_aadhaar = active_meta.get("aadhaar_file")
            if pre_aadhaar and not up_aadhaar:
                st.caption(f"✓ Attached: `{Path(pre_aadhaar).name}`")

            # Income Certificate
            up_income = st.file_uploader("4. Income Certificate (Tahsildar)", type=["png", "jpg", "jpeg", "pdf"], key="up_income")
            if up_income is not None:
                file_extension = Path(up_income.name).suffix.lower()
                if file_extension not in [".png", ".jpg", ".jpeg", ".pdf"]:
                    st.error("Please upload a valid Income Certificate (png, jpg, jpeg, pdf).")
                    up_income = None
            pre_income = active_meta.get("income_file")
            if pre_income and not up_income:
                st.caption(f"✓ Attached: `{Path(pre_income).name}`")

            # Ration Card
            up_ration = st.file_uploader("5. Ration / Smart Card", type=["png", "jpg", "jpeg", "pdf"], key="up_ration")
            if up_ration is not None:
                file_extension = Path(up_ration.name).suffix.lower()
                if file_extension not in [".png", ".jpg", ".jpeg", ".pdf"]:
                    st.error("Please upload a valid Ration / Smart Card (png, jpg, jpeg, pdf).")
                    up_ration = None
            pre_ration = active_meta.get("ration_file")
            if pre_ration and not up_ration:
                st.caption(f"✓ Attached: `{Path(pre_ration).name}`")

            # Community Certificate
            up_comm = st.file_uploader("6. Community Certificate", type=["png", "jpg", "jpeg", "pdf"], key="up_comm")
            if up_comm is not None:
                file_extension = Path(up_comm.name).suffix.lower()
                if file_extension not in [".png", ".jpg", ".jpeg", ".pdf"]:
                    st.error("Please upload a valid Community Certificate (png, jpg, jpeg, pdf).")
                    up_comm = None
            pre_comm = active_meta.get("community_file")
            if pre_comm and not up_comm:
                st.caption(f"✓ Attached: `{Path(pre_comm).name}`")

            # Transfer Certificate (TC)
            up_tc = st.file_uploader("7. Transfer Certificate (TC)", type=["png", "jpg", "jpeg", "pdf"], key="up_tc")
            if up_tc is not None:
                file_extension = Path(up_tc.name).suffix.lower()
                if file_extension not in [".png", ".jpg", ".jpeg", ".pdf"]:
                    st.error("Please upload a valid Transfer Certificate (png, jpg, jpeg, pdf).")
                    up_tc = None
            pre_tc = active_meta.get("tc_file")
            if pre_tc and not up_tc:
                st.caption(f"✓ Attached: `{Path(pre_tc).name}`")

            # Death Certificate (if applicable)
            up_death = st.file_uploader("8. Death Certificate (if orphan/single parent)", type=["png", "jpg", "jpeg", "pdf"], key="up_death")
            if up_death is not None:
                file_extension = Path(up_death.name).suffix.lower()
                if file_extension not in [".png", ".jpg", ".jpeg", ".pdf"]:
                    st.error("Please upload a valid Death Certificate (png, jpg, jpeg, pdf).")
                    up_death = None
            pre_death = active_meta.get("death_file")
            if pre_death and not up_death:
                st.caption(f"✓ Attached: `{Path(pre_death).name}`")

            # Disability Certificate (if applicable)
            up_dis = st.file_uploader("9. Disability Certificate (if specially abled)", type=["png", "jpg", "jpeg", "pdf"], key="up_dis")
            if up_dis is not None:
                file_extension = Path(up_dis.name).suffix.lower()
                if file_extension not in [".png", ".jpg", ".jpeg", ".pdf"]:
                    st.error("Please upload a valid Disability Certificate (png, jpg, jpeg, pdf).")
                    up_dis = None
            pre_dis = active_meta.get("disability_file")
            if pre_dis and not up_dis:
                st.caption(f"✓ Attached: `{Path(pre_dis).name}`")

            # Optional Applicant Statement (Financial & Family Condition)
            up_statement = st.file_uploader(
                "10. Applicant Statement — Financial & Family Condition (Optional: PDF / DOCX / TXT)",
                type=["pdf", "docx", "txt"],
                key="up_statement",
            )
            if up_statement is not None:
                file_extension = Path(up_statement.name).suffix.lower()
                if file_extension not in [".pdf", ".docx", ".txt"]:
                    st.error("Please upload a valid Applicant Statement (pdf, docx, txt).")
                    up_statement = None
            st.caption(
                "Optional: describe family/financial circumstances, hardships, academics and aspirations. "
                "Used only as a positive scholarship signal — it never lowers trust score or causes rejection."
            )

        # Execute Dossier Cross-Verification Button
        btn_verify = st.button("🚀 Verify Admission Dossier", type="primary", use_container_width=True)

        if btn_verify:
            with st.spinner("Executing Classical Cross-Document Corroboration..."):
                t_start = time.perf_counter()

                # Resolve file bytes or paths. Uploaded files always take precedence
                # over pre-loaded sample files; getvalue() avoids consuming the buffer.
                def _get_bytes(up_file, rel_path: Optional[str]) -> Optional[bytes]:
                    if up_file:
                        if hasattr(up_file, "getvalue"):
                            return up_file.getvalue()
                        if hasattr(up_file, "seek"):
                            up_file.seek(0)
                        return up_file.read()
                    if rel_path:
                        p = BASE_DIR / rel_path
                        if p.exists():
                            return p.read_bytes()
                    return None

                ms_b = _get_bytes(up_ms, pre_ms)
                ph_b = _get_bytes(up_photo, pre_photo)
                aad_b = _get_bytes(up_aadhaar, pre_aadhaar)
                inc_b = _get_bytes(up_income, pre_income)
                rat_b = _get_bytes(up_ration, pre_ration)
                comm_b = _get_bytes(up_comm, pre_comm)
                tc_b = _get_bytes(up_tc, pre_tc)
                death_b = _get_bytes(up_death, pre_death)
                dis_b = _get_bytes(up_dis, pre_dis)
                stmt_b = _get_bytes(up_statement, None)

                # Form payload for verification
                form_payload = {
                    "name": cand_name,
                    "dob": cand_dob,
                    "gender": cand_gender,
                    "annual_income": float(cand_income),
                    "parent_status": cand_parent,
                    "community": cand_comm,
                    "has_disability": active_meta.get("has_disability", False),
                    "subject_marks": {},
                }

                # 1. Parse Aadhaar
                aad_data = parse_aadhaar(aad_b) if aad_b else None

                # 2. Parse Income Certificate
                inc_data = parse_income_certificate(inc_b) if inc_b else None

                # 3. Parse Ration Card
                rat_data = parse_ration_card(rat_b) if rat_b else None

                # 4. Parse Community Certificate
                comm_data = parse_community_certificate(comm_b) if comm_b else None

                # 5. Parse Transfer Certificate
                tc_data = parse_transfer_certificate(tc_b) if tc_b else None

                # 6. Parse Death Certificate
                death_data = parse_death_certificate(death_b) if death_b else None

                # 7. Parse Disability Certificate
                dis_data = parse_disability_certificate(dis_b) if dis_b else None

                # 8. Parse Marksheet
                ms_rep = None
                if ms_b and _TESSERACT_OK:
                    try:
                        ms_rep = validate_marksheet(ms_b, form_payload, override_format="tn_board")
                    except Exception as e:
                        logger.warning(f"Marksheet validation exception: {e}")

                # 9. Parse Optional Applicant Statement (Scholarship Context)
                statement_data = None
                if stmt_b:
                    try:
                        statement_data = parse_applicant_statement(stmt_b)
                    except Exception as e:
                        logger.warning(f"Applicant statement parse exception: {e}")

                # 10. Parse Photo & Compare with Aadhaar Photo
                ph_rep = None
                if ph_b:
                    try:
                        ph_rep = validate_profile_photo(ph_b)
                    except Exception as e:
                        logger.warning(f"Photo validation exception: {e}")

                face_cmp = None
                if ph_b and aad_b:
                    try:
                        face_cmp = compare_aadhaar_and_passport_photos(ph_b, aad_b)
                    except Exception as e:
                        logger.warning(f"Face comparison exception: {e}")

                # 10. Execute Cross-Document Corroboration Engine
                dossier_rep = verify_dossier(
                    application_id=app_id_val,
                    form_data=form_payload,
                    ms_report=ms_rep,
                    photo_report=ph_rep,
                    face_comparison=face_cmp,
                    aadhaar_data=aad_data,
                    income_data=inc_data,
                    ration_data=rat_data,
                    community_data=comm_data,
                    tc_data=tc_data,
                    death_data=death_data,
                    disability_data=dis_data,
                    statement_data=statement_data,
                )

                t_elapsed = time.perf_counter() - t_start
                st.session_state["dossier_report"] = dossier_rep
                st.session_state["last_elapsed"] = t_elapsed
                st.success(f"✓ Cross-verification completed in {t_elapsed:.2f}s")

    # ──────────────────────────────────────────────────────────────────────────
    # COLUMN 2: THE CORE FEATURE (CROSS-VERIFICATION & EVIDENCE TABLE)
    # ──────────────────────────────────────────────────────────────────────────
    with col2:
        st.markdown(f'<div class="workflow-banner">2 · The Core Feature (Comparison · {app_id_val})</div>', unsafe_allow_html=True)

        d_report: Optional[DossierVerificationReport] = st.session_state.get("dossier_report")

        if not d_report:
            st.info("👈 Select an applicant dossier or upload credentials, then click **Verify Admission Dossier**.")
        else:
            # Render 5-column Classical Evidence Table matching user's core mockup
            st.markdown(
                f"""
                <div style="margin-bottom: 0.6rem; font-size: 0.90rem; font-weight: 600; color: #0f2744;">
                  Dossier Evidence Cross-Examination Matrix
                </div>
                """,
                unsafe_allow_html=True,
            )

            # Build HTML table without leading indentation so Markdown never treats it as a code block
            badge_map = {
                "Match": "badge-match",
                "Verified": "badge-verified",
                "Mismatch": "badge-mismatch",
                "Conflict": "badge-conflict",
                "Uncertain": "badge-uncertain",
                "Missing": "badge-missing",
            }

            row_chunks: List[str] = []
            for row in d_report.verification_rows:
                f_name = html.escape(row.field_name)
                c_val = html.escape(str(row.claimed_value))
                u_val = html.escape(str(row.uploaded_value))
                snippet = html.escape(str(row.proof_snippet))
                badge_cls = badge_map.get(row.verdict, "badge-uncertain")
                badge_html = f'<span class="{badge_cls}">{html.escape(row.verdict)}</span>'
                row_chunks.append(
                    f'<tr>'
                    f'<td style="font-weight:600;color:#0f2744;">{f_name}</td>'
                    f'<td>{c_val}</td>'
                    f'<td style="color:#334155;">{u_val}</td>'
                    f'<td><span class="evidence-proof-snippet">{snippet}</span></td>'
                    f'<td>{badge_html}</td>'
                    f'</tr>'
                )

            tbl_html = (
                '<div class="evidence-table-wrap">'
                '<table class="evidence-table">'
                '<colgroup>'
                '<col style="width:21%;">'
                '<col style="width:16%;">'
                '<col style="width:19%;">'
                '<col style="width:28%;">'
                '<col style="width:16%;">'
                '</colgroup>'
                '<thead><tr>'
                '<th>Subject / Field</th>'
                '<th>Entered / Claimed</th>'
                '<th>Uploaded Proof</th>'
                '<th>Details</th>'
                '<th>Verdict</th>'
                '</tr></thead>'
                f'<tbody>{"".join(row_chunks)}</tbody>'
                '</table>'
                '</div>'
            )
            st.markdown(tbl_html, unsafe_allow_html=True)

            # Plain-sentence summary for conflicts or hardship context (no code-like boxes)
            if d_report.conflicts_detected:
                st.warning(" ".join(d_report.conflicts_detected))

            if d_report.hardship_factors:
                st.info(" ".join(d_report.hardship_factors))

    # ──────────────────────────────────────────────────────────────────────────
    # COLUMN 3: THE RESULT OR OUTPUT (VERDICT, PHOTO CHECKS & ACTION)
    # ──────────────────────────────────────────────────────────────────────────
    with col3:
        st.markdown(f'<div class="workflow-banner">3 · Result & Verification Output ({app_id_val})</div>', unsafe_allow_html=True)

        if st.session_state.get("flash_decision_msg"):
            flash_kind, flash_txt = st.session_state.pop("flash_decision_msg")
            if flash_kind == "success":
                st.success(flash_txt)
            else:
                st.error(flash_txt)

        if not d_report:
            st.info("Output and risk triage will populate upon executing verification.")
        else:
            # 1. Trustworthiness Score & Risk Tier
            score = d_report.trust_score
            tier = d_report.risk_tier

            tier_css = "risk-low" if tier == "LOW" else ("risk-med" if tier == "MEDIUM" else "risk-high")
            tier_icon = "🟢" if tier == "LOW" else ("🟡" if tier == "MEDIUM" else "🔴")

            st.markdown(
                f'<div class="{tier_css} risk-banner">'
                '<div style="font-size:0.76rem;text-transform:uppercase;letter-spacing:0.05em;">Maatram Trustworthiness Index</div>'
                f'<div class="risk-score">{score}% · {tier_icon} {tier} RISK</div>'
                f'<div style="font-size:0.80rem;">{html.escape(d_report.risk_reason)}</div>'
                '</div>',
                unsafe_allow_html=True,
            )

            # Community Category Separation & Maatram Admission Checklist
            comm_val = d_report.extracted_community or "Not Specified"
            st.markdown(
                f'<div style="margin-top:0.65rem;padding:0.55rem 0.85rem;background:#f8fafc;border:1px solid #cbd5e1;border-radius:4px;font-size:0.86rem;">'
                f'<strong style="color:#0f2744;">Community Category:</strong> '
                f'<span class="badge-verified">{html.escape(comm_val)}</span>'
                f'</div>',
                unsafe_allow_html=True,
            )

            checklist_labels = [
                ("marks_norm", "Academic Marks (≥ 50% Norm)"),
                ("photo_integrity", "Person's Integrity (Aadhaar vs Photo)"),
                ("dob_clearance", "Date of Birth (Aadhaar Check)"),
                ("income_norm", "Income & QR Norm (≤ ₹1,20,000)"),
            ]
            chk_rows = []
            for key, label in checklist_labels:
                passed, detail = d_report.checklist.get(key, (False, "Pending"))
                icon = "✅" if passed else "⚠️"
                color = "#15803d" if passed else "#b45309"
                chk_rows.append(
                    f'<tr>'
                    f'<td style="padding:4px 0;font-weight:600;color:#0f2744;">{icon} {html.escape(label)}</td>'
                    f'<td style="padding:4px 0;text-align:right;color:{color};font-size:0.80rem;">{html.escape(detail)}</td>'
                    f'</tr>'
                )
            st.markdown(
                '<div style="margin-top:0.6rem;padding:0.6rem 0.85rem;background:#ffffff;border:1px solid #cbd5e1;border-radius:4px;">'
                '<div style="font-size:0.82rem;font-weight:700;color:#0f2744;margin-bottom:0.35rem;text-transform:uppercase;">Maatram Admission Checklist</div>'
                f'<table style="width:100%;border-collapse:collapse;font-size:0.82rem;">{"".join(chk_rows)}</table>'
                '</div>',
                unsafe_allow_html=True,
            )

            # Optional Applicant Statement — Positive-Only Scholarship Consideration
            sdata = d_report.statement_data
            sig = d_report.scholarship_signal or "Not Provided"
            sig_meta = {
                "High": (
                    "#ecfdf5", "#86efac", "#166534",
                    "🎓 High chance of scholarship consideration",
                ),
                "Moderate": (
                    "#eff6ff", "#93c5fd", "#1d4ed8",
                    "🎓 Moderate scholarship consideration",
                ),
                "Limited": (
                    "#f8fafc", "#cbd5e1", "#334155",
                    "📝 Limited scholarship keyword evidence",
                ),
                "Context Only": (
                    "#f8fafc", "#cbd5e1", "#334155",
                    "📝 Keywords matched — verification findings pending",
                ),
                "No Keywords Found": (
                    "#f8fafc", "#cbd5e1", "#475569",
                    "📝 No listed scholarship keywords found",
                ),
                "Unreadable": (
                    "#fffbeb", "#fde68a", "#92400e",
                    "⚠️ Statement text could not be extracted",
                ),
                "Not Provided": (
                    "#f8fafc", "#cbd5e1", "#64748b",
                    "Optional applicant statement not provided",
                ),
            }
            sig_bg, sig_border, sig_color, sig_title = sig_meta.get(sig, sig_meta["Not Provided"])
            scholar_parts: List[str] = [
                '<div style="margin-top:0.6rem;padding:0.65rem 0.85rem;'
                f'background:{sig_bg};border:1px solid {sig_border};border-radius:4px;">'
                '<div style="font-size:0.82rem;font-weight:700;color:#0f2744;'
                'text-transform:uppercase;margin-bottom:0.35rem;">'
                '🎓 Scholarship Consideration '
                '<span style="font-weight:500;text-transform:none;color:#64748b;">'
                '(Optional Applicant Statement)</span></div>'
                f'<div style="font-size:0.90rem;font-weight:700;color:{sig_color};'
                f'overflow-wrap:anywhere;">{html.escape(sig_title)}</div>'
            ]

            if sdata and sdata.total_matches > 0:
                scholar_parts.append(
                    '<div style="margin-top:0.4rem;font-size:0.78rem;color:#334155;">'
                    f'<strong>{sdata.total_matches}</strong> keyword(s) matched across '
                    f'<strong>{sdata.categories_matched}</strong> category(ies):</div>'
                )
                for category, labels in sdata.matched_by_category.items():
                    labels_txt = ", ".join(html.escape(lb) for lb in labels)
                    scholar_parts.append(
                        '<div style="margin-top:0.28rem;padding:0.32rem 0.5rem;'
                        'background:rgba(255,255,255,0.72);border:1px solid rgba(148,163,184,0.35);'
                        'border-radius:4px;font-size:0.78rem;color:#1e293b;overflow-wrap:anywhere;">'
                        f'<strong style="color:#0f2744;">{html.escape(category)}:</strong> '
                        f'{labels_txt}</div>'
                    )
            elif sig == "Not Provided":
                scholar_parts.append(
                    '<div style="margin-top:0.35rem;font-size:0.78rem;color:#475569;">'
                    'No optional statement uploaded. This field is not required and does not affect trust score or eligibility.'
                    '</div>'
                )
            elif sig == "Unreadable" or (sdata and sdata.extraction_error):
                scholar_parts.append(
                    '<div style="margin-top:0.35rem;font-size:0.78rem;color:#475569;">'
                    'The statement was uploaded, but readable text could not be extracted. '
                    'No trust penalty, conflict, or rejection is applied.'
                    '</div>'
                )
            else:
                scholar_parts.append(
                    '<div style="margin-top:0.35rem;font-size:0.78rem;color:#475569;">'
                    'Statement analyzed — no listed scholarship keywords found. '
                    'This positive-only field does not lower trust score, create a conflict, or cause rejection.'
                    '</div>'
                )

            if d_report.scholarship_note and sdata and sdata.total_matches > 0:
                scholar_parts.append(
                    '<div style="margin-top:0.45rem;padding-top:0.4rem;border-top:1px solid rgba(148,163,184,0.35);'
                    f'font-size:0.76rem;color:{sig_color};">{html.escape(d_report.scholarship_note)}</div>'
                )
            scholar_parts.append("</div>")
            st.markdown("".join(scholar_parts), unsafe_allow_html=True)

            st.markdown("")

            # 2. Photo Quality Checks Card
            st.markdown(
                """
                <div style="font-size: 0.88rem; font-weight: 700; color: #0f2744; border-bottom: 2px solid #e2e8f0; padding-bottom: 0.3rem; margin-bottom: 0.5rem;">
                  📷 Passport Photo Compliance
                </div>
                """,
                unsafe_allow_html=True,
            )

            ph_rep = d_report.photo_report
            if ph_rep:
                # Preview thumbnail
                if ph_rep.annotated_image is not None:
                    rgb_ann = cv2.cvtColor(ph_rep.annotated_image, cv2.COLOR_BGR2RGB)
                    st.image(rgb_ann, width=180, caption="Facial Centering Overlay")

                # Metrics table
                m = ph_rep.metrics
                p_checks = [
                    ("Resolution", f"{m.get('width', 0)} × {m.get('height', 0)} (min 300×400)", "PASS" if m.get('width', 0) >= 300 else "FAIL"),
                    ("Aspect Ratio", f"{m.get('aspect_ratio', 0):.2f} (approx 3:4)", "PASS" if 0.60 <= m.get('aspect_ratio', 0) <= 0.90 else "REVIEW"),
                    ("Sharpness", f"Laplacian: {int(m.get('sharpness_laplacian', 0))}", "PASS" if m.get('sharpness_laplacian', 0) >= 60 else "FAIL"),
                    ("Face Centered", f"Faces Found: {m.get('face_count', 1)}", "PASS" if m.get('face_count', 0) == 1 else "REVIEW"),
                ]

                ph_html = "<table style='width:100%;font-size:0.80rem;border-collapse:collapse;'>"
                for label, det, status in p_checks:
                    pill_cls = "badge-match" if status == "PASS" else ("badge-uncertain" if status == "REVIEW" else "badge-mismatch")
                    ph_html += f"<tr><td style='padding:3px 0;'><strong>{label}</strong></td><td style='color:#64748b;'>{det}</td><td style='text-align:right;'><span class='{pill_cls}'>{status}</span></td></tr>"
                ph_html += "</table>"
                st.markdown(ph_html, unsafe_allow_html=True)
            else:
                st.caption("No photo analyzed.")

            st.markdown("<hr style='margin: 0.8rem 0; border: none; border-top: 1px solid #cbd5e1;'>", unsafe_allow_html=True)

            # 3. Officer Decision Action Center
            st.markdown(
                """
                <div style="font-size: 0.88rem; font-weight: 700; color: #0f2744; margin-bottom: 0.5rem;">
                  ✍️ Admission Officer Action
                </div>
                """,
                unsafe_allow_html=True,
            )

            officer_name = st.text_input("Verification Officer", value="Admission Desk Officer 1", key="officer_name_input")
            decision_comment = st.text_area("Audit Notes", value="", placeholder="Enter field verification notes or justification...", key="officer_comment_input")

            d_col1, d_col2 = st.columns(2)
            d_col3, d_col4 = st.columns(2)

            db = ReviewQueueDB()

            if d_col1.button("✅ Approve for Scholarship", type="primary", use_container_width=True):
                db.enqueue(
                    application_id=app_id_val,
                    candidate_name=d_report.candidate_name,
                    detected_format="Maatram Admission Dossier",
                    priority="Low",
                    reasons=["Scholarship Approved"],
                    form_data=active_meta,
                )
                db.submit_decision(app_id_val, "Approved for Scholarship", officer_name, decision_comment)
                st.session_state["decision_history"].append((app_id_val, d_report.candidate_name, "Approved for Scholarship", officer_name))
                st.session_state["dossier_report"] = None
                st.session_state["flash_decision_msg"] = ("success", f"✓ {app_id_val} ({d_report.candidate_name}) approved and logged in the Audit Trail.")
                st.rerun()

            if d_col2.button("🏠 Schedule Home Visit", use_container_width=True):
                db.enqueue(
                    application_id=app_id_val,
                    candidate_name=d_report.candidate_name,
                    detected_format="Maatram Admission Dossier",
                    priority="Medium",
                    reasons=["Discrepancy: Requires Home Investigation"],
                    form_data=active_meta,
                )
                db.submit_decision(app_id_val, "Home Investigation Scheduled", officer_name, decision_comment)
                st.warning(f"✓ Field home investigation scheduled for {app_id_val}")
                st.session_state["decision_history"].append((app_id_val, d_report.candidate_name, "Home Investigation Scheduled", officer_name))

            if d_col3.button("🔄 Request Re-upload", use_container_width=True):
                db.enqueue(
                    application_id=app_id_val,
                    candidate_name=d_report.candidate_name,
                    detected_format="Maatram Admission Dossier",
                    priority="Medium",
                    reasons=["Document Clarification Required"],
                    form_data=active_meta,
                )
                db.submit_decision(app_id_val, "Re-upload Requested", officer_name, decision_comment)
                st.info(f"Re-upload notification drafted for {app_id_val}")
                st.session_state["decision_history"].append((app_id_val, d_report.candidate_name, "Re-upload Requested", officer_name))

            if d_col4.button("❌ Reject Application", use_container_width=True):
                db.enqueue(
                    application_id=app_id_val,
                    candidate_name=d_report.candidate_name,
                    detected_format="Maatram Admission Dossier",
                    priority="High",
                    reasons=["Ineligible or Contradictory Evidence"],
                    form_data=active_meta,
                )
                db.submit_decision(app_id_val, "Rejected", officer_name, decision_comment)
                st.session_state["decision_history"].append((app_id_val, d_report.candidate_name, "Rejected", officer_name))
                st.session_state["dossier_report"] = None
                st.session_state["flash_decision_msg"] = ("error", f"Application {app_id_val} ({d_report.candidate_name}) rejected and logged in the Audit Trail.")
                st.rerun()


# ═══════════════════════════════════════════════════════════════════════════════
# TAB 2: VERIFICATION QUEUE & AUDIT TRAIL
# ═══════════════════════════════════════════════════════════════════════════════
with tab_queue:
    st.markdown('<div class="workflow-banner">Verification Queue & Decision Audit Log</div>', unsafe_allow_html=True)

    db = ReviewQueueDB()
    all_items = db.get_items()

    q_col1, q_col2, q_col3 = st.columns(3)
    filter_status = q_col1.selectbox("Filter by Status", ["All", "Pending", "Approved for Scholarship", "Home Investigation Scheduled", "Re-upload Requested", "Rejected"])
    filter_pri = q_col2.selectbox("Filter by Priority", ["All", "High", "Medium", "Low"])
    search_q = q_col3.text_input("Search Candidate / ID", "")

    filtered = all_items
    if filter_status != "All":
        filtered = [it for it in filtered if it.status == filter_status]
    if filter_pri != "All":
        filtered = [it for it in filtered if it.priority == filter_pri]
    if search_q:
        filtered = [it for it in filtered if search_q.lower() in it.candidate_name.lower() or search_q.lower() in it.application_id.lower()]

    st.caption(f"Showing **{len(filtered)}** admission records")

    if filtered:
        rows = []
        for it in filtered:
            rows.append({
                "App ID": it.application_id,
                "Candidate": it.candidate_name,
                "Decision / Status": it.status,
                "Priority": it.priority,
                "Officer": it.reviewer_name or "Pending",
                "Audit Comment": it.decision_comment or "",
                "Timestamp": it.decision_timestamp[:16] if it.decision_timestamp else (it.created_timestamp[:16] if it.created_timestamp else ""),
            })
        st.dataframe(pd.DataFrame(rows), use_container_width=True, height=360)

        # Delete record control (available only in Verification Queue & Audit Trail)
        del_col1, del_col2 = st.columns([3, 1])
        del_options = [f"{it.application_id} · {it.candidate_name} ({it.status})" for it in filtered]
        del_choice = del_col1.selectbox("Select Record to Delete", del_options, key="audit_delete_select")
        if del_col2.button("🗑️ Delete Record", use_container_width=True, key="audit_delete_btn"):
            del_id = del_choice.split(" · ")[0]
            if db.delete_item(del_id):
                st.success(f"Deleted record {del_id} from Verification Queue & Audit Trail.")
                st.rerun()
    else:
        st.info("No records match the current filter criteria.")


# ═══════════════════════════════════════════════════════════════════════════════
# TAB 3: MAATRAM ADMISSION ANALYTICS
# ═══════════════════════════════════════════════════════════════════════════════
with tab_analytics:
    st.markdown('<div class="workflow-banner">Maatram Foundation Admission Analytics & Hardship Distribution</div>', unsafe_allow_html=True)

    # Load all dossiers from CSV
    if apps_list:
        df_apps = pd.DataFrame(apps_list)

        # KPIs
        ak1, ak2, ak3, ak4 = st.columns(4)
        ak1.markdown(
            f"""
            <div class="kpi-card">
              <div class="label">Total Applications</div>
              <div class="value">{len(df_apps)}</div>
              <div class="sub">Intake dossiers</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        below_ceiling = df_apps[pd.to_numeric(df_apps["annual_income"], errors="coerce") <= MAATRAM_INCOME_CEILING]
        ak2.markdown(
            f"""
            <div class="kpi-card kpi-green">
              <div class="label">Economically Eligible</div>
              <div class="value">{len(below_ceiling)}</div>
              <div class="sub">Income ≤ ₹1.2L / year</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        single_parents = df_apps[df_apps["parent_status"].str.contains("Single|Deceased|Orphan", case=False, na=False)]
        ak3.markdown(
            f"""
            <div class="kpi-card kpi-amber">
              <div class="label">Single Parent / Orphan</div>
              <div class="value">{len(single_parents)}</div>
              <div class="sub">High-vulnerability category</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        ak4.markdown(
            f"""
            <div class="kpi-card">
              <div class="label">Verification Engine</div>
              <div class="value">100%</div>
              <div class="sub">Classical CV & OCR Tokenizer</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        st.markdown("")

        c1, c2 = st.columns(2)
        with c1:
            # Income histogram
            fig_inc = px.histogram(
                df_apps,
                x=pd.to_numeric(df_apps["annual_income"]),
                nbins=6,
                title="Annual Family Income Distribution (₹)",
                labels={"x": "Annual Income (₹)", "count": "Applicants"},
                color_discrete_sequence=["#0f2744"],
            )
            fig_inc.add_vline(x=MAATRAM_INCOME_CEILING, line_dash="dash", line_color="#b91c1c", annotation_text="Maatram Limit (₹1.2L)")
            fig_inc.update_layout(height=320, margin=dict(t=40, b=10))
            st.plotly_chart(fig_inc, use_container_width=True)

        with c2:
            # Community breakdown
            comm_counts = df_apps["community"].value_counts().reset_index()
            comm_counts.columns = ["Community", "Count"]
            fig_comm = px.pie(
                comm_counts,
                names="Community",
                values="Count",
                title="Community Representation",
                color_discrete_sequence=["#0f2744", "#15803d", "#b45309", "#0284c7", "#475569"],
            )
            fig_comm.update_layout(height=320, margin=dict(t=40, b=10))
            st.plotly_chart(fig_comm, use_container_width=True)
    else:
        st.info("No admission application dossiers found in index.")


# ═══════════════════════════════════════════════════════════════════════════════
# TAB 4: VERIFICATION RULES & POLICY
# ═══════════════════════════════════════════════════════════════════════════════
with tab_rules:
    st.markdown('<div class="workflow-banner">Maatram Foundation Admission Policy & Verification Thresholds</div>', unsafe_allow_html=True)

    st.markdown(
        """
        ### 📖 Detective Verification Methodology
        
        1. **Zero False Rejections for Genuine Poor Students**:
           - Phone camera photos often suffer from slight angle tilt, shadows, or variations in initial ordering (*e.g., M. Bhavani vs Bhavani M*).
           - The engine employs RapidFuzz token-sorting and multi-pass contrast normalization to corroborate identity without penalizing students for minor mobile upload flaws.
        
        2. **Socioeconomic Hardship Verification Rules**:
           - **Orphan / Single Parent Claim**: Must be backed by an authentic civil Death Certificate. Any contradiction where the deceased parent is simultaneously listed as an active earner on an Income Certificate is flagged as **HIGH RISK**.
           - **Income Ceiling**: Families earning ≤ ₹1,20,000 per year qualify for sponsorship. Priority is granted to Antyodaya Anna Yojana (AAY) and Priority Household (PHH) card holders.
           - **Benchmark Disability**: Requires a minimum 40% disability threshold per District Medical Board norms.

        3. **Verification Desk Hierarchy**:
           - **Approve for Scholarship**: Immediate onboarding for students with 100% verified credentials and proven economic vulnerability.
           - **Schedule Home Investigation**: Reserved for minor discrepancies where an on-ground volunteer visit to the student's home will confirm genuine need.
           - **Request Re-upload**: Document is blurry or missing an essential certificate.
           - **Reject Application**: Severe fraudulent claim or financial ineligibility exceeding scholarship limits.
        """
    )
