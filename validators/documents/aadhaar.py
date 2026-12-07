"""
Aadhaar Card Parser with OpenCV QR Code Decoding and OCR Fallback.
Handles both flatbed scans and mobile phone photos of Aadhaar cards.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import io
import logging
import re
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np
from PIL import Image
import pytesseract
from validators.tesseract_utils import init_tesseract

logger = logging.getLogger(__name__)


@dataclass
class AadhaarData:
    aadhaar_number: str = ""
    name: str = ""
    dob: str = ""  # DD/MM/YYYY or YYYY
    gender: str = ""  # Male / Female / Other
    father_or_co: str = ""
    qr_detected: bool = False
    qr_data: str = ""
    raw_ocr_text: str = ""
    confidence: float = 0.0
    evidence_snippet: str = ""


def _preprocess_for_ocr(img: np.ndarray) -> List[np.ndarray]:
    """Generates multiple enhanced versions to handle phone photos, shadows, and angle skew."""
    variants = []
    if img.ndim == 3:
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    else:
        gray = img.copy()

    # Variant 1: Grayscale normalized
    norm = cv2.normalize(gray, None, alpha=0, beta=255, norm_type=cv2.NORM_MINMAX)
    variants.append(norm)

    # Variant 2: CLAHE (Contrast Limited Adaptive Histogram Equalization) - great for camera phone photos
    clahe = cv2.createCLAHE(clipLimit=2.5, tileGridSize=(8, 8))
    enhanced = clahe.apply(norm)
    variants.append(enhanced)

    # Variant 3: Otsu thresholding
    _, thresh = cv2.threshold(enhanced, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    variants.append(thresh)

    return variants


def parse_aadhaar(file_bytes_or_path: bytes | str | np.ndarray) -> AadhaarData:
    """
    Parses an Aadhaar card image. First attempts QR code decoding,
    then combines with multi-pass OCR for complete field extraction.
    """
    data = AadhaarData()

    # Load image into numpy BGR array
    if isinstance(file_bytes_or_path, np.ndarray):
        img_bgr = file_bytes_or_path
    elif isinstance(file_bytes_or_path, bytes):
        nparr = np.frombuffer(file_bytes_or_path, np.uint8)
        img_bgr = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
    else:
        img_bgr = cv2.imread(str(file_bytes_or_path))

    if img_bgr is None:
        logger.warning("Could not decode image for Aadhaar parsing")
        return data

    # 1. Attempt Native OpenCV QR Code Decoding
    try:
        qr_detector = cv2.QRCodeDetector()
        qr_val, points, _ = qr_detector.detectAndDecode(img_bgr)
        if qr_val:
            data.qr_detected = True
            data.qr_data = qr_val
            # Extract standard Aadhaar QR XML/Text attributes if formatted
            # e.g.: name="...", dob="...", gender="...", yob="...", co="..."
            m_name = re.search(r'name=["\']([^"\']+)["\']', qr_val, re.IGNORECASE)
            if m_name:
                data.name = m_name.group(1).strip()

            m_dob = re.search(r'dob=["\']([^"\']+)["\']', qr_val, re.IGNORECASE)
            if m_dob:
                data.dob = m_dob.group(1).strip()

            m_gender = re.search(r'gender=["\']([^"\']+)["\']', qr_val, re.IGNORECASE)
            if m_gender:
                g = m_gender.group(1).strip().upper()
                data.gender = "Male" if g.startswith("M") else ("Female" if g.startswith("F") else g)

            m_co = re.search(r'co=["\']([^"\']+)["\']', qr_val, re.IGNORECASE)
            if m_co:
                data.father_or_co = m_co.group(1).strip()

            m_uid = re.search(r'uid=["\'](\d{12})["\']', qr_val)
            if m_uid:
                raw_uid = m_uid.group(1)
                data.aadhaar_number = f"{raw_uid[:4]} {raw_uid[4:8]} {raw_uid[8:]}"
    except Exception as e:
        logger.debug(f"QR decode attempt failed: {e}")

    init_tesseract()
    # 2. Multi-pass OCR for text reading & field corroboration
    variants = _preprocess_for_ocr(img_bgr)
    best_text = ""
    for var in variants:
        try:
            txt = pytesseract.image_to_string(var, config="--psm 6")
            if len(txt) > len(best_text):
                best_text = txt
        except Exception:
            continue

    if not best_text and len(variants) > 0:
        try:
            best_text = pytesseract.image_to_string(variants[0], config="--psm 3")
        except Exception:
            pass

    data.raw_ocr_text = best_text
    lines = [l.strip() for l in best_text.splitlines() if l.strip()]

    # Extract Aadhaar Number (pattern: 4 digits + space + 4 digits + space + 4 digits)
    if not data.aadhaar_number:
        m_num = re.search(r'\b(\d{4}\s+\d{4}\s+\d{4})\b', best_text)
        if m_num:
            data.aadhaar_number = re.sub(r'\s+', ' ', m_num.group(1))

    # Extract DOB
    if not data.dob:
        m_dob = re.search(r'(?:DOB|Birth|D\.O\.B)[:\s]*([0-3]?\d[/-][0-1]?\d[/-]\d{4})', best_text, re.IGNORECASE)
        if m_dob:
            data.dob = m_dob.group(1).replace('-', '/')
        else:
            m_yob = re.search(r'(?:Year of Birth|YOB)[:\s]*(\d{4})', best_text, re.IGNORECASE)
            if m_yob:
                data.dob = m_yob.group(1)

    # Extract Gender
    if not data.gender:
        if re.search(r'\b(FEMALE|Female)\b', best_text):
            data.gender = "Female"
        elif re.search(r'\b(MALE|Male)\b', best_text):
            data.gender = "Male"
        elif re.search(r'\b(TRANSGENDER)\b', best_text, re.IGNORECASE):
            data.gender = "Transgender"

    # Extract Care-Of / Father
    if not data.father_or_co:
        m_co = re.search(r'(?:C/O|S/O|D/O|W/O)[:\s]+([A-Z\s\.]+)', best_text, re.IGNORECASE)
        if m_co:
            data.father_or_co = m_co.group(1).split('\n')[0].strip()

    # Extract Candidate Name (if not obtained from QR)
    if not data.name:
        _bad_name_words = {"government", "india", "unique", "authority", "uidai", "aadhaar", "information", "address", "enrollment", "enrolment", "pin", "code", "help", "www"}
        for idx, line in enumerate(lines):
            # Name typically appears immediately above DOB / Year of Birth / Male / Female
            if re.search(r'(DOB|D\.O\.B|Birth|Year of Birth|\bMale\b|\bFemale\b)', line, re.IGNORECASE):
                for back in range(1, min(3, idx + 1)):
                    cand = lines[idx - back].strip()
                    # Must be mostly alphabetic (no digits or quotes) and not a government/header line
                    if len(cand) >= 3 and not re.search(r'[\d"\'\|/\\@#$%]', cand):
                        if not any(k in cand.lower() for k in _bad_name_words):
                            data.name = re.sub(r'\s+', ' ', cand)
                            break
                if data.name:
                    break

    # Build snippet evidence for UI verification
    snippets = []
    if data.name:
        snippets.append(f"Name: {data.name}")
    if data.dob:
        snippets.append(f"DOB: {data.dob}")
    if data.gender:
        snippets.append(f"Gender: {data.gender}")
    if data.aadhaar_number:
        snippets.append(f"Aadhaar: {data.aadhaar_number}")
    if data.qr_detected:
        snippets.append("Verified via Scannable QR Code")

    data.evidence_snippet = " · ".join(snippets) if snippets else "Aadhaar Card Scanned"
    data.confidence = 0.95 if data.qr_detected else (0.85 if data.name and data.dob else 0.60)

    return data
