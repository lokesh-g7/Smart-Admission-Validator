"""
Regression tests for real uploaded document handling:
- Native PDF text layer extraction (with layout) before OCR fallback
- TN Board HSC table parsing (no false subject matches from header lines)
- Income Certificate extraction from figures/words with '/' or '/annum' suffixes
- Community Certificate extraction from native PDF text
"""

from pathlib import Path
import pytest
import fitz

from validators.document_io import (
    extract_native_text,
    extract_pdf_layout,
    is_native_text_usable,
)
from validators.formats.tn_board import parse_tn_board_marksheet
from validators.documents.income_cert import _parse_income_text
from validators.documents.certificates import parse_community_certificate
from validators.documents.income_cert import parse_income_certificate
from validators.marksheet import validate_marksheet
from validators.tesseract_utils import OCRLine, OCRWord

DOCS_DIR = Path.home() / "OneDrive" / "Documents"
DOWNLOADS_DIR = Path.home() / "Downloads"


def _make_line(text: str, top: int = 0) -> OCRLine:
    words = []
    x = 10
    for token in text.split():
        words.append(OCRWord(token, x, top, max(8, len(token) * 8), 16, 95.0))
        x += max(10, len(token) * 9)
    return OCRLine(
        words=words,
        text=text,
        left=10,
        top=top,
        right=x,
        bottom=top + 16,
        avg_confidence=95.0,
    )


def test_native_pdf_layout_uses_embedded_text_layer():
    doc = fitz.open()
    page = doc.new_page()
    page.insert_text((50, 72), "STATE BOARD OF SCHOOL EXAMINATIONS, TAMILNADU")
    page.insert_text((50, 98), "HIGHER SECONDARY COURSE - SECOND YEAR MARK CERTIFICATE")
    page.insert_text((50, 124), "NAME OF THE CANDIDATE LOKESH G")
    page.insert_text((50, 150), "PERMANENT REGISTER NUMBER 2313746855")
    raw = doc.tobytes()
    doc.close()

    text, lines, words = extract_pdf_layout(raw)
    assert is_native_text_usable(text)
    assert "LOKESH G" in text
    assert any("REGISTER NUMBER" in line.text for line in lines)
    assert len(words) >= 15
    assert "STATE BOARD" in extract_native_text(raw)


def test_signature_only_pdf_text_is_not_usable():
    sig_text = (
        "Signature Not Verified\n"
        "Digitally signed by ANTONY PITCHAI CHRISTU\n"
        "RANI\n"
        "Date: 30/05/2024 06:59:14 IST"
    )
    assert not is_native_text_usable(sig_text)


def test_income_text_extraction_handles_annum_and_indian_words():
    text = (
        "Income Certificate\n"
        "Certificate No: TN-4202405242695 Date: 30-05-2024\n"
        "This is to certify that Selvan Logesh son of Thiru Gopal residing at Door No. 29/15, "
        "Sastri Nagar Main Road of Velacheri Village / Town of Velachery.\n"
        "His/Her family annual income based on details furnished by his/her in the table "
        "below and verification is Rs. 144000/annum "
        "(Rupees One Lakh Fourty Four Thousand Only)."
    )
    info = _parse_income_text(text)
    assert info["annual_income"] == 144000.0
    assert info["annual_income_str"] == "Rs. 144,000"
    assert "One Lakh Fourty Four Thousand" in info["income_in_words"]
    assert info["words_value"] == 144000.0
    assert info["certificate_number"] == "TN-4202405242695"
    assert info["applicant_name"].lower() == "logesh"
    assert info["parent_or_earner_name"].lower() == "gopal"


def test_income_words_only_fallback():
    text = (
        "Certificate No: TN-1234567890\n"
        "Annual income is (Rupees Sixty Five Thousand Only)."
    )
    info = _parse_income_text(text)
    assert info["annual_income"] == 65000.0
    assert info["words_value"] == 65000.0


def test_tn_board_hsc_rows_and_no_false_subject_matches():
    row_texts = [
        "STATE BOARD OF SCHOOL EXAMINATIONS, TAMILNADU",
        "HIGHER SECONDARY COURSE - SECOND YEAR MARK CERTIFICATE",
        "DEPARTMENT OF GOVERNMENT EXAMINATIONS, CHENNAI - 600 006",
        "NAME OF THE CANDIDATE LOKESH G student photo",
        "DATE OF BIRTH 12-06-2007",
        "PERMANENT REGISTER NUMBER 2313746855",
        "THEORY PRACTICAL INTERNAL MARKS OBTAINED",
        "TAMIL 082 010 092 6727203 MAR 2024",
        "ENGLISH 067 010 077 6727203 MAR 2024",
        "PHYSICS 061 020 010 091 6727203 MAR 2024",
        "CHEMISTRY 058 020 010 088 6727203 MAR 2024",
        "COMPUTER SCIENCE 069 020 010 099 6727203 MAR 2024",
        "MATHEMATICS 084 010 094 6727203 MAR 2024",
        "TOTAL MARKS : 0541 ZERO FIVE FOUR ONE",
    ]
    lines = [_make_line(t, top=i * 30) for i, t in enumerate(row_texts)]
    full_text = "\n".join(row_texts)
    words = [w for line in lines for w in line.words]

    res = parse_tn_board_marksheet(full_text, lines, words)
    assert res.is_hsc
    assert res.name == "LOKESH G"
    assert res.dob == "12-06-2007"
    assert res.register_number == "2313746855"
    assert res.total_marks == 541
    assert {k: v.marks for k, v in res.subjects.items()} == {
        "Tamil": 92,
        "English": 77,
        "Physics": 91,
        "Chemistry": 88,
        "Computer Science": 99,
        "Mathematics": 94,
    }
    assert res.sum_calculated == 541
    assert res.is_sum_consistent is True
    assert res.inconsistencies == []


def test_real_uploaded_tn_marksheet_if_present():
    candidates = [
        DOCS_DIR / "XII - Marksheet.pdf",
        DOCS_DIR / "11,12th Marksheet copy .pdf",
    ]
    existing = [p for p in candidates if p.exists()]
    if not existing:
        pytest.skip("Uploaded TN marksheet PDFs not available on this machine")

    form = {
        "name": "LOKESH G",
        "dob": "12-06-2007",
        "subject_marks": {},
        "register_number": "2313746855",
    }
    for path in existing:
        rep = validate_marksheet(path, form, override_format="tn_board")
        assert rep.extracted_data["name"] == "LOKESH G"
        assert rep.extracted_data["register_number"] == "2313746855"
        assert rep.extracted_data["dob"].replace("/", "-") == "12-06-2007"
        assert rep.extracted_data["total_marks"] == 541
        assert rep.extracted_data["subjects"] == {
            "Tamil": 92,
            "English": 77,
            "Physics": 91,
            "Chemistry": 88,
            "Computer Science": 99,
            "Mathematics": 94,
        }
        assert rep.consistency_passed is True
        assert rep.consistency_errors == []


def test_real_uploaded_community_certificate_if_present():
    path = DOCS_DIR / "Community_Certificate_CE9B66686A687D86.pdf"
    if not path.exists():
        pytest.skip("Uploaded community certificate PDF not available on this machine")

    data = parse_community_certificate(path)
    assert data.community == "MBC"
    assert data.certificate_number == "CE9B66686A687D86"
    assert data.candidate_name == "LOKESH G"
    assert data.father_name == "GOPAL"


def test_real_uploaded_income_certificate_if_present():
    candidates = [
        DOCS_DIR / "Income Certificate.png",
        DOCS_DIR / "Lokesh - Income Certificate.pdf",
    ]
    existing = [p for p in candidates if p.exists()]
    if not existing:
        pytest.skip("Uploaded income certificate files not available on this machine")

    for path in existing:
        data = parse_income_certificate(path)
        assert data.annual_income == 144000.0
        assert data.annual_income_str == "Rs. 144,000"
        assert data.income_in_words
        assert data.certificate_number == "TN-4202405242695"
        assert data.is_within_ceiling is False
        assert data.parent_or_earner_name.lower() == "gopal"
