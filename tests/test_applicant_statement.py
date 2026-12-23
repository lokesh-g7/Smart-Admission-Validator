"""Tests for the optional applicant statement and risk-tier consistency."""

from pathlib import Path
import zipfile

import fitz
import pytest

from validators.documents.applicant_statement import (
    KEYWORD_RULES,
    parse_applicant_statement,
    match_scholarship_keywords,
    register_keyword_rule,
)
from validators.documents.aadhaar import AadhaarData
from validators.documents.certificates import CommunityCertData
from validators.documents.income_cert import IncomeCertData
from validators.formats.detector import DetectionResult
from validators.marksheet import MarkSheetValidationReport
from validators.photo import FaceComparisonResult, PhotoValidationReport
from validators.trust_engine import verify_dossier


STATEMENT_TEXT = (
    "I am a girl student and an orphan. I lost my father and my mother is a "
    "single parent. I completed 12th standard from a "
    "government school and scored 85% or above. My family has low family income; "
    "my mother is a daily wage worker. I am self-motivated, determined to change "
    "myself, and willing to relocate anywhere in Tamil Nadu. I want to become an "
    "engineer for family upliftment and to improve my family's status."
)


def _clean_dossier_context():
    det = DetectionResult(format_id="tn_board", format_name="TN Board", confidence=0.95)
    ms_pass = MarkSheetValidationReport(
        overall_verdict="PASS",
        detected_format=det,
        extracted_data={
            "name": "Bhavani M",
            "dob": "15/09/2007",
            "subjects": {"Tamil": 82, "English": 78, "Maths": 91, "Science": 88},
        },
    )
    aad = AadhaarData(
        name="Bhavani M",
        dob="15/09/2007",
        aadhaar_number="1234 5678 9012",
        qr_detected=True,
    )
    inc = IncomeCertData(
        annual_income=60000.0,
        annual_income_str="Rs. 60,000",
        certificate_number="TN-INC-001",
        qr_detected=True,
    )
    comm = CommunityCertData(community="MBC", certificate_number="TN-COMM-001")
    face = FaceComparisonResult(
        verdict="Match",
        similarity_tier="Mild Similar Look",
        similarity_score=0.41,
        checklist_cleared=True,
        reason="Mild similarity",
    )
    form = {
        "name": "Bhavani M",
        "dob": "15/09/2007",
        "annual_income": 60000.0,
        "community": "MBC",
    }
    return dict(
        form_data=form,
        ms_report=ms_pass,
        aadhaar_data=aad,
        income_data=inc,
        community_data=comm,
        face_comparison=face,
    )


def test_statement_txt_extraction_and_keyword_categories(tmp_path: Path):
    path = tmp_path / "statement.txt"
    path.write_text(STATEMENT_TEXT, encoding="utf-8")

    data = parse_applicant_statement(path)
    assert data.total_matches >= 10
    assert data.categories_matched >= 7
    assert data.evidence_band == "Strong"
    for expected in [
        "Girl Student",
        "Orphan",
        "12th Standard Completed",
        "Government School Student",
        "85%+",
        "Low Family Income",
        "Daily Wage Worker Family",
        "Self-Motivated",
        "Determined to change themselves",
        "Willingness to Relocate",
        "Flexible to relocate anywhere in Tamil Nadu",
        "Career Aspiration",
        "Family Upliftment",
    ]:
        assert expected in data.matched_keywords


def test_statement_extra_keywords_and_variants():
    text = (
        "I am a female student and a first-generation college student from a "
        "government aided school. My father is unemployed and we are economically "
        "backward. I scored 75%+ and I am hardworking, goal oriented, eager to learn, "
        "and participate in NSS volunteering and district level sports."
    )
    matches, by_cat = match_scholarship_keywords(text)
    for expected in [
        "Girl Student",
        "First Generation College Student",
        "Government Aided School Student",
        "Unemployed Parent",
        "Economically Backward",
        "75%+",
        "Hardworking",
        "Goal-Oriented",
        "Learning Potential",
        "Community Service",
        "Extracurricular Excellence",
    ]:
        assert expected in matches
    assert set(by_cat).issuperset(
        {"Gender", "Education", "Financial", "Academics", "Attitude", "Potential", "Other Scholarship Indicators"}
    )


def test_statement_docx_extraction(tmp_path: Path):
    path = tmp_path / "statement.docx"
    xml = (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        '<w:document xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main">'
        "<w:body><w:p><w:r><w:t>"
        + STATEMENT_TEXT
        + "</w:t></w:r></w:p></w:body></w:document>"
    )
    with zipfile.ZipFile(path, "w") as zf:
        zf.writestr("word/document.xml", xml)

    data = parse_applicant_statement(path)
    assert data.evidence_band == "Strong"
    assert "Orphan" in data.matched_keywords
    assert "Father / Mother Deceased" in data.matched_keywords
    assert "Single Parent" in data.matched_keywords
    assert data.total_matches >= 8


def test_statement_pdf_text_layer_extraction():
    doc = fitz.open()
    page = doc.new_page()
    page.insert_textbox(fitz.Rect(40, 50, 555, 760), STATEMENT_TEXT, fontsize=11)
    raw = doc.tobytes()
    doc.close()

    data = parse_applicant_statement(raw)
    assert data.extraction_method == "pdf_text_layer"
    assert data.evidence_band == "Strong"
    assert "Girl Student" in data.matched_keywords
    assert "Low Family Income" in data.matched_keywords


def test_statement_multipage_pdf_reads_every_page():
    doc = fitz.open()
    doc.new_page()
    page2 = doc.new_page()
    page2.insert_textbox(fitz.Rect(40, 50, 555, 760), STATEMENT_TEXT, fontsize=11)
    raw = doc.tobytes()
    doc.close()

    data = parse_applicant_statement(raw)
    assert data.extraction_method == "pdf_text_layer"
    assert "Girl Student" in data.matched_keywords
    assert data.evidence_band == "Strong"


def test_keyword_library_is_extensible():
    before = len(KEYWORD_RULES)
    register_keyword_rule(
        "Other Scholarship Indicators",
        "Custom Scholarship Indicator",
        ["unique custom scholarship phrase"],
    )
    assert len(KEYWORD_RULES) == before + 1
    matches, by_cat = match_scholarship_keywords(
        "My essay includes a unique custom scholarship phrase."
    )
    assert "Custom Scholarship Indicator" in matches
    assert "Other Scholarship Indicators" in by_cat


def test_statement_without_keywords_is_neutral():
    data = parse_applicant_statement(b"This document contains general information only.")
    assert data.total_matches == 0
    assert data.evidence_band == "No Matches"
    assert data.extraction_error == ""


def test_statement_never_changes_trust_or_rejection():
    ctx = _clean_dossier_context()
    baseline = verify_dossier("APP-BASE", **ctx)
    no_keyword = verify_dossier(
        "APP-NOKW",
        statement_data=parse_applicant_statement(b"I like reading books and music."),
        **ctx,
    )
    strong = verify_dossier(
        "APP-STRONG",
        statement_data=parse_applicant_statement(STATEMENT_TEXT.encode()),
        **ctx,
    )

    assert baseline.risk_tier == "LOW"
    assert baseline.trust_score == 100.0
    assert baseline.scholarship_signal == "Not Provided"

    for rep in (no_keyword, strong):
        assert rep.trust_score == baseline.trust_score
        assert rep.risk_tier == baseline.risk_tier
        assert rep.conflicts_detected == baseline.conflicts_detected
        assert rep.recommended_action == baseline.recommended_action

    assert no_keyword.scholarship_signal == "No Keywords Found"
    assert strong.scholarship_signal == "High"
    assert "never causes rejection" in strong.scholarship_note


def test_statement_context_only_when_trust_findings_exist():
    ctx = _clean_dossier_context()
    ctx["form_data"] = dict(ctx["form_data"], name="Different Person")
    strong = verify_dossier(
        "APP-PENDING",
        statement_data=parse_applicant_statement(STATEMENT_TEXT.encode()),
        **ctx,
    )

    assert strong.trust_score == 80.0
    assert strong.risk_tier == "MEDIUM"
    assert strong.scholarship_signal == "Context Only"
    assert "does not override trust findings" in strong.scholarship_note


def test_photo_quality_conflict_reduces_score_and_stays_consistent():
    ctx = _clean_dossier_context()
    photo = PhotoValidationReport(
        overall_verdict="FAIL",
        metrics={"width": 360, "height": 480, "sharpness_laplacian": 100},
    )
    rep = verify_dossier("APP-PHOTO", photo_report=photo, **ctx)

    assert any("Profile photo fails" in c for c in rep.conflicts_detected)
    assert rep.trust_score == 90.0
    assert rep.risk_tier == "LOW"
    assert rep.recommended_action == "Approve for Scholarship Sponsorship"
    # A dossier can never be 100% trustworthy while carrying an unresolved conflict.
    assert not (rep.trust_score == 100.0 and rep.risk_tier == "MEDIUM")


def test_critical_and_identity_conflicts_keep_correct_tiers():
    ctx = _clean_dossier_context()
    ctx["form_data"] = dict(ctx["form_data"], name="Different Person")
    ident = verify_dossier("APP-ID", **ctx)
    assert ident.trust_score == 80.0
    assert ident.risk_tier == "MEDIUM"
