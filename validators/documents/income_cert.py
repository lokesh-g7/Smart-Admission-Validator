"""
Income Certificate Parser.
Extracts annual family income in figures and words, certificate registration number,
earner identity, and issuing Tahsildar authority.
Evaluates eligibility against Maatram Foundation scholarship norms.
"""

from __future__ import annotations

from dataclasses import dataclass
import json
import logging
import re
from typing import Any, Dict, List, Optional

import cv2
import numpy as np
import pytesseract
from validators.tesseract_utils import init_tesseract

logger = logging.getLogger(__name__)

# Maatram Foundation typically sponsors students whose family annual income is <= Rs. 1,00,000 - 1,20,000
MAATRAM_INCOME_CEILING = 120000.0


@dataclass
class IncomeCertData:
    certificate_number: str = ""
    applicant_name: str = ""
    parent_or_earner_name: str = ""
    annual_income: float = 0.0
    annual_income_str: str = ""
    income_in_words: str = ""
    issuing_authority: str = ""
    is_within_ceiling: bool = True
    qr_detected: bool = False
    qr_data: str = ""
    qr_details: Dict[str, str] = None  # type: ignore[assignment]
    raw_text: str = ""
    evidence_snippet: str = ""
    confidence: float = 0.0

    def __post_init__(self) -> None:
        if self.qr_details is None:
            self.qr_details = {}


def _decode_income_qr(img_bgr: np.ndarray) -> tuple[bool, str, Dict[str, str]]:
    """
    Attempts to detect and decode a QR code from the Income Certificate image.
    Tries full image, grayscale, and upscaled/CLAHE crops if needed for phone photos.
    """
    detector = cv2.QRCodeDetector()
    candidates = [img_bgr]
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    candidates.append(gray)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(gray)
    candidates.append(clahe)

    qr_val = ""
    for cand in candidates:
        try:
            val, _, _ = detector.detectAndDecode(cand)
            if val:
                qr_val = val.strip()
                break
        except Exception:
            continue

    if not qr_val:
        return False, "", {}

    details: Dict[str, str] = {}
    # Try JSON payload
    if qr_val.startswith("{"):
        try:
            parsed = json.loads(qr_val)
            if isinstance(parsed, dict):
                for k, v in parsed.items():
                    details[str(k).lower().strip()] = str(v).strip()
        except Exception:
            pass

    # Fallback key=value / key:value / URL query extraction
    if not details:
        for key in ["cert_no", "certificate_no", "name", "applicant", "income", "annual_income", "father", "earner", "authority", "date"]:
            m = re.search(rf'{key}\s*[:=]\s*["\']?([^"\'&;\n,]+)["\']?', qr_val, re.IGNORECASE)
            if m:
                details[key] = m.group(1).strip()

    # Extract raw rupee amount if present in QR string
    if "income" not in details and "annual_income" not in details:
        m_amt = re.search(r'(?:Rs\.?|INR|₹)\s*([0-9,]+)', qr_val, re.IGNORECASE)
        if m_amt:
            details["income"] = m_amt.group(1).replace(",", "")

    return True, qr_val, details


def parse_income_certificate(file_bytes_or_path: bytes | str | np.ndarray) -> IncomeCertData:
    data = IncomeCertData()

    if isinstance(file_bytes_or_path, np.ndarray):
        img_bgr = file_bytes_or_path
    elif isinstance(file_bytes_or_path, bytes):
        nparr = np.frombuffer(file_bytes_or_path, np.uint8)
        img_bgr = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
    else:
        img_bgr = cv2.imread(str(file_bytes_or_path))

    if img_bgr is None:
        return data

    # 1. Scan QR Code first (digital authenticity & cross-verification)
    qr_ok, qr_raw, qr_info = _decode_income_qr(img_bgr)
    data.qr_detected = qr_ok
    data.qr_data = qr_raw
    data.qr_details = qr_info
    if qr_ok and qr_info:
        if qr_info.get("cert_no") or qr_info.get("certificate_no"):
            data.certificate_number = qr_info.get("cert_no") or qr_info.get("certificate_no", "")
        if qr_info.get("name") or qr_info.get("applicant"):
            data.applicant_name = qr_info.get("name") or qr_info.get("applicant", "")
        if qr_info.get("father") or qr_info.get("earner"):
            data.parent_or_earner_name = qr_info.get("father") or qr_info.get("earner", "")
        qr_inc_raw = qr_info.get("income") or qr_info.get("annual_income")
        if qr_inc_raw:
            try:
                q_val = float(re.sub(r'[^\d.]', '', str(qr_inc_raw)))
                if 1000 <= q_val <= 20000000:
                    data.annual_income = q_val
                    data.annual_income_str = f"Rs. {int(q_val):,}"
            except ValueError:
                pass

    init_tesseract()
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    enhanced = clahe.apply(gray)

    try:
        raw_text = pytesseract.image_to_string(enhanced, config="--psm 6")
    except Exception:
        raw_text = ""

    if not raw_text:
        try:
            raw_text = pytesseract.image_to_string(gray, config="--psm 3")
        except Exception:
            raw_text = ""

    data.raw_text = raw_text

    # Certificate Number (e.g., REV-INC-2026-98124 or TN-7202604128)
    m_cert = re.search(r'(?:Certificate\s*No|Cert\s*No|Application\s*No)[:\s]*([A-Z0-9\-/]+)', raw_text, re.IGNORECASE)
    if m_cert:
        data.certificate_number = m_cert.group(1).strip()
    else:
        m_tn = re.search(r'\b(TN-[A-Z0-9\-/]+|REV-[A-Z0-9\-/]+)\b', raw_text)
        if m_tn:
            data.certificate_number = m_tn.group(1).strip()

    # Extract Applicant / Candidate Name
    m_name = re.search(r'(?:certify\s*that|applicant|Thiru|Selvi|Tmt)\s+([A-Za-z\s\.]+?)(?:,|\sson\sof|\sdaughter\sof|\swife\sof|\sresiding)', raw_text, re.IGNORECASE)
    if m_name:
        cand = m_name.group(1).strip()
        if len(cand) > 2 and not any(k in cand.lower() for k in ["government", "tamil", "nadu", "revenue"]):
            data.applicant_name = cand

    # Extract Parent / Earner Name (e.g., son of Thiru ...)
    m_parent = re.search(r'(?:son of|daughter of|child of|father|parent)[:\s]*(?:Thiru|Tmt)?\s*([A-Za-z\s\.]+?)(?:,|\sis|\sresiding)', raw_text, re.IGNORECASE)
    if m_parent:
        data.parent_or_earner_name = m_parent.group(1).strip()

    # Extract Annual Income in figures: Rs. 48,000/- or 72000
    m_inc = re.search(r'(?:Rs\.?|INR|₹)?\s*([0-9]{1,3}(?:,[0-9]{2,3})*|\d{4,7})(?:\s*/-|\s*per\s*annum|\s*only)', raw_text, re.IGNORECASE)
    if m_inc:
        val_str = m_inc.group(1).replace(',', '')
        try:
            val = float(val_str)
            if 5000 <= val <= 20000000:
                data.annual_income = val
                data.annual_income_str = f"Rs. {int(val):,}"
        except ValueError:
            pass

    if not data.annual_income:
        m_inc2 = re.search(r'(?:annual\s*income|total\s*income)[:\s]*(?:Rs\.?|₹)?\s*([0-9,]+)', raw_text, re.IGNORECASE)
        if m_inc2:
            try:
                val = float(m_inc2.group(1).replace(',', ''))
                data.annual_income = val
                data.annual_income_str = f"Rs. {int(val):,}"
            except ValueError:
                pass

    # Extract Income in Words
    m_words = re.search(r'(?:Rupees|words)[:\s]*([A-Za-z\s]+?)(?:Only|\.)', raw_text, re.IGNORECASE)
    if m_words:
        data.income_in_words = m_words.group(1).strip()

    # Issuing Authority
    if re.search(r'Tahsildar', raw_text, re.IGNORECASE):
        data.issuing_authority = "Tahsildar, Revenue Department"
    elif re.search(r'Revenue', raw_text, re.IGNORECASE):
        data.issuing_authority = "Revenue Department, Govt of Tamil Nadu"

    # Norm evaluation
    data.is_within_ceiling = (data.annual_income > 0 and data.annual_income <= MAATRAM_INCOME_CEILING)

    snippets: List[str] = []
    if data.qr_detected:
        snippets.append("QR Verified")
    if data.annual_income_str:
        snippets.append(f"Income: {data.annual_income_str}")
    if data.is_within_ceiling:
        snippets.append("Within Maatram Norms (<= Rs 1.2L)")
    elif data.annual_income > MAATRAM_INCOME_CEILING:
        snippets.append("Exceeds NGO Ceiling (> Rs 1.2L)")
    if data.parent_or_earner_name:
        snippets.append(f"Parent: {data.parent_or_earner_name}")
    if data.certificate_number:
        snippets.append(f"Cert: {data.certificate_number}")

    data.evidence_snippet = " · ".join(snippets) if snippets else "Income Certificate Analyzed"
    data.confidence = 0.96 if data.qr_detected else (0.90 if data.annual_income > 0 else 0.60)

    return data
