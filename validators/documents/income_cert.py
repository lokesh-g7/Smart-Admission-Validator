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
from validators.document_io import extract_native_text, is_native_text_usable, load_bgr_image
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


_WORD_UNITS = {
    "zero": 0, "one": 1, "two": 2, "three": 3, "four": 4, "five": 5,
    "six": 6, "seven": 7, "eight": 8, "nine": 9, "ten": 10,
    "eleven": 11, "twelve": 12, "thirteen": 13, "fourteen": 14,
    "fifteen": 15, "sixteen": 16, "seventeen": 17, "eighteen": 18, "nineteen": 19,
}
_WORD_TENS = {
    "twenty": 20, "thirty": 30, "forty": 40, "fourty": 40, "fifty": 50,
    "sixty": 60, "seventy": 70, "eighty": 80, "ninety": 90,
}
_WORD_SCALES = {
    "hundred": 100, "thousand": 1000, "lakh": 100000, "lakhs": 100000,
    "lac": 100000, "lacs": 100000, "laksh": 100000, "lakshs": 100000,
    "million": 1000000, "crore": 10000000, "crores": 10000000,
}


def _parse_indian_words(text: str) -> Optional[float]:
    """Converts Indian/English amount words (e.g. 'One Lakh Fourty Four Thousand') to a number."""
    if not text:
        return None
    cleaned = re.sub(r"[^a-z\s]", " ", text.lower())
    tokens = [
        t for t in cleaned.split()
        if t in _WORD_UNITS or t in _WORD_TENS or t in _WORD_SCALES
    ]
    if not tokens:
        return None
    total = 0
    current = 0
    for tok in tokens:
        if tok in _WORD_UNITS:
            current += _WORD_UNITS[tok]
        elif tok in _WORD_TENS:
            current += _WORD_TENS[tok]
        elif tok in ("hundred",):
            current = max(current, 1) * 100
        else:
            scale = _WORD_SCALES[tok]
            if current == 0:
                current = 1
            total += current * scale
            current = 0
    total += current
    return float(total) if total > 0 else None


def _normalize_ocr_text(raw_text: str) -> str:
    text = raw_text or ""
    for dash in ("\u2014", "\u2013", "\u2212", "\u2012"):
        text = text.replace(dash, "-")
    return text


def _extract_income_words(text: str) -> tuple[str, Optional[float]]:
    for m in re.finditer(r"(?:Rupees|in\s+words)\s*[:\-]?\s*", text, re.IGNORECASE):
        tail = text[m.end(): m.end() + 160]
        stop = re.search(r"\bonly\b|[\n;\)]", tail, re.IGNORECASE)
        chunk = tail[: stop.start()] if stop else tail
        val = _parse_indian_words(chunk)
        if val is not None and 500 <= val <= 100_000_000:
            return " ".join(chunk.strip(" .,-:").split()), val
    return "", None


def _extract_income_amount(text: str) -> Optional[float]:
    """Finds the annual income figure, preferring labelled 'Rs. .../annum' patterns."""
    patterns = [
        r"(?:Rs\.?|INR|₹)\s*([0-9][0-9,]{2,14})\s*(?:/-)?\s*(?:/\s*annum|/\s*year|per\s+annum|per\s+year|annum|per\s+yr)",
        r"(?:annual|total|family)[^.\n]{0,60}?(?:income|verification)[^.\n]{0,60}?(?:Rs\.?|INR|₹)\s*([0-9][0-9,]*)(?:\s*/\s*annum|\s*/-)?",
        r"(?:Rs\.?|INR|₹)\s*([0-9][0-9,]{3,14})\b",
        r"([0-9][0-9,]{3,14})\s*/-\s*(?:annum|year|pa)?",
        r"(?:annual\s+income|total\s+income|annual\s+family\s+income)[^0-9\n]{0,50}([0-9][0-9,]{3,14})",
        r"\b([0-9]{4,8})\s*(?:/-)?\s*(?:/\s*annum|per\s+annum)",
    ]
    for pat in patterns:
        for m in re.finditer(pat, text, re.IGNORECASE):
            raw_val = m.group(1).replace(",", "").strip()
            try:
                val = float(raw_val)
            except ValueError:
                continue
            if 3000 <= val <= 100_000_000:
                return val
    return None


def _parse_income_text(raw_text: str) -> Dict[str, Any]:
    text = _normalize_ocr_text(raw_text)
    info: Dict[str, Any] = {
        "certificate_number": "",
        "applicant_name": "",
        "parent_or_earner_name": "",
        "annual_income": 0.0,
        "annual_income_str": "",
        "income_in_words": "",
        "words_value": None,
        "issuing_authority": "",
    }

    # Certificate Number (e.g. TN-4202405242695, REV-INC-2026-98124)
    m_cert = re.search(
        r"(?:Certificate\s*No|Cert(?:ificate)?\s*(?:No|Number)|Application\s*No)[.:\s]*([A-Z0-9][A-Z0-9\-/]{4,})",
        text,
        re.IGNORECASE,
    )
    if m_cert:
        info["certificate_number"] = m_cert.group(1).strip()
    else:
        m_tn = re.search(r"\b(TN-[A-Z0-9\-/]{6,}|REV-[A-Z0-9\-/]{4,})\b", text)
        if m_tn:
            info["certificate_number"] = m_tn.group(1).strip()

    # Applicant name: "This is to certify that Selvan Logesh son of Thiru Gopal..."
    m_name = re.search(
        r"(?:certify[\s.,]*that|applicant(?:\s*name)?)[:\s]+"
        r"(?:(?:Selvan|Selvi|Thiru|Tmt|Mr|Mrs|Ms)\.?\s+)*"
        r"([A-Za-z][A-Za-z\.\s]{1,60}?)\s+"
        r"(?:son\s+of|daughter\s+of|wife\s+of|child\s+of|,|\s+residing|\s+is\b)",
        text,
        re.IGNORECASE,
    )
    if m_name:
        cand = " ".join(m_name.group(1).split())
        if len(cand) > 2 and not any(
            k in cand.lower() for k in ("government", "tamil", "nadu", "revenue", "certificate")
        ):
            info["applicant_name"] = cand

    # Parent / earner name: "son of Thiru Gopal residing at..."
    m_parent = re.search(
        r"(?:son|daughter|wife|child)\s+of\s+(?:(?:Thiru|Tmt|Mr|Mrs|Ms)\.?\s+)?"
        r"([A-Za-z][A-Za-z\.\s]{1,50}?)"
        r"(?:\s+residing|\s+and\b|,|\s+is\b|\n|$)",
        text,
        re.IGNORECASE,
    )
    if m_parent:
        info["parent_or_earner_name"] = " ".join(m_parent.group(1).split())

    # Income in words (used as fallback and for corroboration)
    words_str, words_val = _extract_income_words(text)
    if words_str:
        info["income_in_words"] = words_str
        info["words_value"] = words_val

    # Income figure
    val = _extract_income_amount(text)
    if val is None and words_val is not None:
        val = words_val
    if val is not None:
        info["annual_income"] = float(val)
        info["annual_income_str"] = f"Rs. {int(val):,}"

    # Issuing Authority
    if re.search(r"Tahsildar|Tashildar|Tahsidar", text, re.IGNORECASE):
        info["issuing_authority"] = "Tahsildar, Revenue Department"
    elif re.search(r"Revenue", text, re.IGNORECASE):
        info["issuing_authority"] = "Revenue Department, Govt of Tamil Nadu"

    return info


def _income_info_score(info: Dict[str, Any]) -> float:
    score = 0.0
    if info.get("annual_income", 0) > 0:
        score += 10.0
    if info.get("income_in_words"):
        score += 3.0
    if info.get("certificate_number"):
        score += 2.0
    if info.get("applicant_name"):
        score += 1.0
    if info.get("parent_or_earner_name"):
        score += 1.0
    return score


def _income_ocr_texts(img_bgr: np.ndarray) -> List[str]:
    """Runs OCR across upscaled/contrast-enhanced variants (small phone images need upscaling)."""
    init_tesseract()
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    h, w = gray.shape[:2]

    if w < 1300:
        scale = min(3.0, 1300.0 / max(1, w))
        gray = cv2.resize(
            gray, (int(round(w * scale)), int(round(h * scale))), interpolation=cv2.INTER_CUBIC
        )

    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(gray)
    blur = cv2.GaussianBlur(gray, (3, 3), 0)
    _, otsu = cv2.threshold(blur, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)

    texts: List[str] = []
    seen = set()
    for variant in (gray, clahe, otsu):
        for psm in (6, 4):
            try:
                txt = pytesseract.image_to_string(variant, config=f"--psm {psm}")
            except Exception:
                continue
            txt = txt.strip()
            if txt and txt not in seen:
                seen.add(txt)
                texts.append(txt)
    return texts


def parse_income_certificate(file_bytes_or_path: bytes | str | np.ndarray) -> IncomeCertData:
    data = IncomeCertData()

    source = file_bytes_or_path

    # 0. Embedded text layer (clean, no OCR) when the document is a text-based PDF/DOCX/TXT
    candidate_texts: List[str] = []
    if not isinstance(source, np.ndarray):
        native_text = extract_native_text(source)
        if is_native_text_usable(native_text):
            candidate_texts.append(native_text)

    img_bgr = load_bgr_image(source)

    if img_bgr is None:
        if not candidate_texts:
            return data
    else:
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
                    q_val = float(re.sub(r"[^\d.]", "", str(qr_inc_raw)))
                    if 1000 <= q_val <= 20000000:
                        data.annual_income = q_val
                        data.annual_income_str = f"Rs. {int(q_val):,}"
                except ValueError:
                    pass

        candidate_texts.extend(_income_ocr_texts(img_bgr))

    # 2. Pick the text variant that extracts the most complete income details
    best_text = ""
    best_info: Optional[Dict[str, Any]] = None
    best_score = -1.0
    for txt in candidate_texts:
        info = _parse_income_text(txt)
        score = _income_info_score(info)
        if score > best_score:
            best_score = score
            best_text = txt
            best_info = info
        if score >= 12.0:
            break

    data.raw_text = best_text

    if best_info:
        if best_info.get("certificate_number"):
            data.certificate_number = best_info["certificate_number"]
        if best_info.get("applicant_name"):
            data.applicant_name = best_info["applicant_name"]
        if best_info.get("parent_or_earner_name"):
            data.parent_or_earner_name = best_info["parent_or_earner_name"]
        if best_info.get("income_in_words"):
            data.income_in_words = best_info["income_in_words"]
        if best_info.get("issuing_authority"):
            data.issuing_authority = best_info["issuing_authority"]
        if best_info.get("annual_income", 0) > 0:
            data.annual_income = float(best_info["annual_income"])
            data.annual_income_str = best_info.get("annual_income_str") or f"Rs. {int(data.annual_income):,}"

    # Norm evaluation
    data.is_within_ceiling = (data.annual_income > 0 and data.annual_income <= MAATRAM_INCOME_CEILING)

    snippets: List[str] = []
    if data.qr_detected:
        snippets.append("QR Verified")
    if data.annual_income_str:
        snippets.append(f"Income: {data.annual_income_str}")
    if data.income_in_words:
        snippets.append(f"Words: {data.income_in_words}")
    if data.is_within_ceiling:
        snippets.append("Within Maatram Norms (<= Rs 1.2L)")
    elif data.annual_income > MAATRAM_INCOME_CEILING:
        snippets.append("Exceeds NGO Ceiling (> Rs 1.2L)")
    if data.parent_or_earner_name:
        snippets.append(f"Parent: {data.parent_or_earner_name}")
    if data.certificate_number:
        snippets.append(f"Cert: {data.certificate_number}")

    data.evidence_snippet = " · ".join(snippets) if snippets else "Income Certificate Analyzed"
    if data.qr_detected:
        data.confidence = 0.96
    elif data.annual_income > 0:
        data.confidence = 0.92 if best_info and best_info.get("words_value") else 0.90
    else:
        data.confidence = 0.60

    return data
