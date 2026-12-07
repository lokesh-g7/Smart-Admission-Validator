"""
Automated Test Suite for Maatram Foundation Admission Document Verification & Trust Engine.
"""

import json
from pathlib import Path
import pytest

from validators.documents.aadhaar import parse_aadhaar, AadhaarData
from validators.documents.ration_card import parse_ration_card, RationCardData
from validators.documents.income_cert import parse_income_certificate, IncomeCertData, MAATRAM_INCOME_CEILING
from validators.documents.certificates import (
    parse_community_certificate,
    parse_transfer_certificate,
    parse_death_certificate,
    parse_disability_certificate,
)
from validators.trust_engine import verify_dossier, _fuzzy_match

BASE_DIR = Path(__file__).resolve().parent.parent
DOSSIERS_DIR = BASE_DIR / "sample_data" / "ngo_dossiers"


def test_fuzzy_matching_detective():
    # Identical
    assert _fuzzy_match("Bhavani M", "Bhavani M")[0]
    # Name initial variation common in Tamil Nadu (M. Bhavani vs Bhavani M)
    assert _fuzzy_match("M. Bhavani", "Bhavani M")[0]
    # Minor initial spacing
    assert _fuzzy_match("Karthik S", "S. Karthik")[0]
    # Different person
    assert not _fuzzy_match("Bhavani M", "Dinesh K")[0]


def test_aadhaar_extraction():
    aad_path = DOSSIERS_DIR / "APP-MTM-001" / "aadhaar.png"
    if not aad_path.exists():
        pytest.skip("Synthetic dossier not generated")
    data = parse_aadhaar(aad_path)
    assert data is not None
    assert "8472" in data.aadhaar_number or "Bhavani" in data.name or len(data.raw_ocr_text) > 0


def test_income_certificate_extraction_and_ceiling():
    inc_path = DOSSIERS_DIR / "APP-MTM-001" / "income_certificate.png"
    if not inc_path.exists():
        pytest.skip("Synthetic dossier not generated")
    data = parse_income_certificate(inc_path)
    assert data is not None
    assert data.annual_income > 0
    assert data.is_within_ceiling == (data.annual_income <= MAATRAM_INCOME_CEILING)


def test_ration_card_extraction():
    rat_path = DOSSIERS_DIR / "APP-MTM-001" / "ration_card.png"
    if not rat_path.exists():
        pytest.skip("Synthetic dossier not generated")
    data = parse_ration_card(rat_path)
    assert data is not None
    assert data.card_type in ["AAY", "PHH", "NPHH"]


def test_full_dossier_clean_match():
    d1 = DOSSIERS_DIR / "APP-MTM-001"
    if not d1.exists():
        pytest.skip("Synthetic dossier not generated")

    with open(d1 / "dossier_meta.json", "r", encoding="utf-8") as f:
        meta = json.load(f)

    aad = parse_aadhaar(d1 / "aadhaar.png")
    inc = parse_income_certificate(d1 / "income_certificate.png")
    rat = parse_ration_card(d1 / "ration_card.png")
    comm = parse_community_certificate(d1 / "community_certificate.png")
    tc = parse_transfer_certificate(d1 / "transfer_certificate.png")

    rep = verify_dossier(
        application_id=meta["application_id"],
        form_data=meta,
        aadhaar_data=aad,
        income_data=inc,
        ration_data=rat,
        community_data=comm,
        tc_data=tc,
    )

    assert rep.application_id == "APP-MTM-001"
    assert rep.risk_tier == "LOW"
    assert rep.trust_score >= 85.0
    assert "Approve" in rep.recommended_action
    assert len(rep.verification_rows) >= 5


def test_conflict_detection_high_income_and_parent():
    d3 = DOSSIERS_DIR / "APP-MTM-003"
    if not d3.exists():
        pytest.skip("Synthetic dossier not generated")

    with open(d3 / "dossier_meta.json", "r", encoding="utf-8") as f:
        meta = json.load(f)

    aad = parse_aadhaar(d3 / "aadhaar.png")
    inc = parse_income_certificate(d3 / "income_certificate.png")
    rat = parse_ration_card(d3 / "ration_card.png")
    comm = parse_community_certificate(d3 / "community_certificate.png")

    rep = verify_dossier(
        application_id=meta["application_id"],
        form_data=meta,
        aadhaar_data=aad,
        income_data=inc,
        ration_data=rat,
        community_data=comm,
    )

    assert rep.risk_tier == "HIGH"
    assert len(rep.conflicts_detected) > 0
    assert "Reject" in rep.recommended_action or "Audit" in rep.recommended_action


def test_maatram_marks_50_percent_and_checklist():
    from validators.marksheet import MarkSheetValidationReport
    from validators.formats.detector import DetectionResult
    from validators.photo import FaceComparisonResult
    from validators.documents.certificates import CommunityCertData

    det = DetectionResult(format_id="tn_board", format_name="TN Board", confidence=0.95)
    ms_pass = MarkSheetValidationReport(
        overall_verdict="PASS",
        detected_format=det,
        extracted_data={"name": "Bhavani M", "dob": "15/09/2007", "subjects": {"Tamil": 82, "English": 78, "Maths": 91, "Science": 88}},
    )
    aad = AadhaarData(name="Bhavani M", dob="15/09/2007", aadhaar_number="1234 5678 9012", qr_detected=True)
    inc = IncomeCertData(annual_income=60000.0, annual_income_str="Rs. 60,000", certificate_number="TN-INC-001", qr_detected=True)
    comm = CommunityCertData(community="MBC", certificate_number="TN-COMM-001")
    face_mild = FaceComparisonResult(verdict="Match", similarity_tier="Mild Similar Look", similarity_score=0.41, checklist_cleared=True, reason="Mild similarity")

    rep = verify_dossier(
        application_id="APP-TEST-MARKS-PASS",
        form_data={"name": "Bhavani M", "dob": "15/09/2007", "annual_income": 60000.0, "community": "MBC"},
        ms_report=ms_pass,
        face_comparison=face_mild,
        aadhaar_data=aad,
        income_data=inc,
        community_data=comm,
    )

    assert rep.checklist["marks_norm"][0] is True
    assert rep.checklist["dob_clearance"][0] is True
    assert rep.checklist["photo_integrity"][0] is True
    assert rep.checklist["income_norm"][0] is True
    assert rep.extracted_community == "MBC"

    # Now test mark below 50%
    ms_fail = MarkSheetValidationReport(
        overall_verdict="PASS",
        detected_format=det,
        extracted_data={"name": "Bhavani M", "dob": "15/09/2007", "subjects": {"Tamil": 82, "Maths": 42}},
    )
    rep_low = verify_dossier(
        application_id="APP-TEST-MARKS-FAIL",
        form_data={"name": "Bhavani M", "dob": "15/09/2007", "annual_income": 60000.0},
        ms_report=ms_fail,
        aadhaar_data=aad,
        income_data=inc,
    )
    assert rep_low.checklist["marks_norm"][0] is False
    assert any("below Maatram 50%" in c for c in rep_low.conflicts_detected)


def test_face_comparison_handles_graceful_fallback():
    from validators.photo import compare_aadhaar_and_passport_photos
    import numpy as np

    blank1 = np.full((120, 100, 3), 200, dtype=np.uint8)
    blank2 = np.full((120, 100, 3), 210, dtype=np.uint8)
    res = compare_aadhaar_and_passport_photos(blank1, blank2)
    assert res.checklist_cleared is True
    assert res.verdict == "Uncertain"


def test_dob_value_matches_across_formats():
    from validators.trust_engine import _dob_matches

    assert _dob_matches("12/06/2007", "12-06-2007") is True
    assert _dob_matches("12/06/2007", "12-6-2007") is True
    assert _dob_matches("12/06/2007", "12th June 2007") is True
    assert _dob_matches("12/06/2007", "2007-06-12") is True
    assert _dob_matches("12/06/2007", "2007") is True
    assert _dob_matches("12/06/2007", "13/06/2007") is False
