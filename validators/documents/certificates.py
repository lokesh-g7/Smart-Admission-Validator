"""
Parsers for Community Certificate, Transfer Certificate (TC),
Parent Death Certificate, and Disability / Medical Certificate.
"""

from __future__ import annotations

from dataclasses import dataclass
import logging
import re
from typing import Any, Dict, Optional

import cv2
import numpy as np
import pytesseract
from validators.tesseract_utils import init_tesseract

logger = logging.getLogger(__name__)


# ── Community Certificate ──────────────────────────────────────────────────────
@dataclass
class CommunityCertData:
    certificate_number: str = ""
    candidate_name: str = ""
    father_name: str = ""
    community: str = ""  # BC, MBC, BCM, SC, SCA, ST, OC
    sub_caste: str = ""
    raw_text: str = ""
    evidence_snippet: str = ""
    confidence: float = 0.0


def parse_community_certificate(file_bytes_or_path: bytes | str | np.ndarray) -> CommunityCertData:
    init_tesseract()
    data = CommunityCertData()
    if isinstance(file_bytes_or_path, np.ndarray):
        img = file_bytes_or_path
    elif isinstance(file_bytes_or_path, bytes):
        img = cv2.imdecode(np.frombuffer(file_bytes_or_path, np.uint8), cv2.IMREAD_COLOR)
    else:
        img = cv2.imread(str(file_bytes_or_path))

    if img is None:
        return data

    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(gray)
    try:
        raw_text = pytesseract.image_to_string(clahe, config="--psm 6")
    except Exception:
        raw_text = ""

    data.raw_text = raw_text

    # Certificate Number
    m_no = re.search(r'(?:Certificate\s*No|Cert\s*No|No)[:\s]*([A-Z0-9\-/]+)', raw_text, re.IGNORECASE)
    if m_no:
        data.certificate_number = m_no.group(1).strip()

    # Community Category: MBC, BC, BCM, SC, SCA, ST, OC, OBC
    if re.search(r'\b(MBC|Most\s*Backward\s*Class|DNC|Denotified)\b', raw_text, re.IGNORECASE):
        data.community = "MBC"
    elif re.search(r'\b(BCM|Backward\s*Class\s*Muslim)\b', raw_text, re.IGNORECASE):
        data.community = "BCM"
    elif re.search(r'\b(BC|Backward\s*Class)\b', raw_text, re.IGNORECASE):
        data.community = "BC"
    elif re.search(r'\b(OBC|Other\s*Backward\s*Class)\b', raw_text, re.IGNORECASE):
        data.community = "OBC"
    elif re.search(r'\b(SCA|Scheduled\s*Caste\s*Arunthathiyar)\b', raw_text, re.IGNORECASE):
        data.community = "SCA"
    elif re.search(r'\b(SC|Scheduled\s*Caste)\b', raw_text, re.IGNORECASE):
        data.community = "SC"
    elif re.search(r'\b(ST|Scheduled\s*Tribe)\b', raw_text, re.IGNORECASE):
        data.community = "ST"
    elif re.search(r'\b(OC|Open\s*Competition|General)\b', raw_text, re.IGNORECASE):
        data.community = "OC"

    # Candidate Name
    m_name = re.search(r'(?:certify\s*that|Selvan|Selvi|Thiru)\s+([A-Za-z\s\.]+?)(?:,|\sson\sof|\sdaughter\sof)', raw_text, re.IGNORECASE)
    if m_name:
        cand = m_name.group(1).strip()
        if not any(k in cand.lower() for k in ["government", "tamil", "nadu", "revenue"]):
            data.candidate_name = cand

    snippets = []
    if data.community:
        snippets.append(f"Community: {data.community}")
    if data.candidate_name:
        snippets.append(f"Name: {data.candidate_name}")
    if data.certificate_number:
        snippets.append(f"Cert: {data.certificate_number}")

    data.evidence_snippet = " · ".join(snippets) if snippets else "Community Certificate Analyzed"
    data.confidence = 0.85 if data.community else 0.50
    return data


# ── Transfer Certificate (TC) ─────────────────────────────────────────────────
@dataclass
class TransferCertData:
    admission_no: str = ""
    student_name: str = ""
    father_name: str = ""
    dob: str = ""
    school_name: str = ""
    date_of_leaving: str = ""
    conduct: str = "Good"
    issuing_state: str = ""
    is_migrant_tc: bool = False
    raw_text: str = ""
    evidence_snippet: str = ""
    confidence: float = 0.0


def parse_transfer_certificate(file_bytes_or_path: bytes | str | np.ndarray) -> TransferCertData:
    init_tesseract()
    data = TransferCertData()
    if isinstance(file_bytes_or_path, np.ndarray):
        img = file_bytes_or_path
    elif isinstance(file_bytes_or_path, bytes):
        img = cv2.imdecode(np.frombuffer(file_bytes_or_path, np.uint8), cv2.IMREAD_COLOR)
    else:
        img = cv2.imread(str(file_bytes_or_path))

    if img is None:
        return data

    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(gray)
    try:
        raw_text = pytesseract.image_to_string(clahe, config="--psm 6")
    except Exception:
        raw_text = ""

    data.raw_text = raw_text

    # Detect Migrant / Other-State Transfer Certificate
    other_states = [
        "kerala", "karnataka", "andhra pradesh", "telangana", "maharashtra",
        "puducherry", "pondicherry", "delhi", "gujarat", "odisha", "west bengal",
        "uttar pradesh", "bihar", "rajasthan", "madhya pradesh", "assam", "punjab",
    ]
    for st_name in other_states:
        if re.search(rf'\b{st_name}\b', raw_text, re.IGNORECASE):
            data.issuing_state = st_name.title()
            data.is_migrant_tc = True
            break
    if not data.is_migrant_tc and re.search(r'\b(Migrant|Migration|Inter-?State)\b', raw_text, re.IGNORECASE):
        data.is_migrant_tc = True
        data.issuing_state = "Other State"
    if not data.issuing_state and re.search(r'\b(Tamil\s*Nadu|Chennai|Madurai|Coimbatore|Trichy|Salem)\b', raw_text, re.IGNORECASE):
        data.issuing_state = "Tamil Nadu"

    # Student Name
    m_name = re.search(r'(?:Name of the (?:Pupil|Student)|Student Name)[:\s]+([A-Za-z\s\.]+)', raw_text, re.IGNORECASE)
    if m_name:
        data.student_name = m_name.group(1).split('\n')[0].strip()

    # DOB
    m_dob = re.search(r'(?:Date of Birth|DOB)[:\s]+([0-3]?\d[/-][0-1]?\d[/-]\d{4})', raw_text, re.IGNORECASE)
    if m_dob:
        data.dob = m_dob.group(1).replace('-', '/')

    # Admission No
    m_adm = re.search(r'(?:Admission\s*No|T\.C\.\s*No|T\.C\s*Number)[:\s]*([A-Z0-9\-/]+)', raw_text, re.IGNORECASE)
    if m_adm:
        data.admission_no = m_adm.group(1).strip()

    # School Name
    lines = [l.strip() for l in raw_text.splitlines() if l.strip()]
    for line in lines[:5]:
        if any(k in line.lower() for k in ["school", "vidyalaya", "matriculation", "higher secondary", "hr. sec"]):
            data.school_name = line
            break

    snippets = []
    if data.student_name:
        snippets.append(f"Student: {data.student_name}")
    if data.dob:
        snippets.append(f"DOB: {data.dob}")
    if data.school_name:
        snippets.append(f"School: {data.school_name}")
    if data.is_migrant_tc:
        snippets.append(f"Migrant TC ({data.issuing_state})")
    if data.admission_no:
        snippets.append(f"TC #{data.admission_no}")

    data.evidence_snippet = " · ".join(snippets) if snippets else "Transfer Certificate Scanned"
    data.confidence = 0.85 if data.student_name and data.dob else 0.60
    return data


# ── Death Certificate ─────────────────────────────────────────────────────────
@dataclass
class DeathCertData:
    registration_number: str = ""
    deceased_name: str = ""
    date_of_death: str = ""
    relationship: str = "Father"  # Father, Mother, or Guardian
    raw_text: str = ""
    evidence_snippet: str = ""
    confidence: float = 0.0


def parse_death_certificate(file_bytes_or_path: bytes | str | np.ndarray) -> DeathCertData:
    init_tesseract()
    data = DeathCertData()
    if isinstance(file_bytes_or_path, np.ndarray):
        img = file_bytes_or_path
    elif isinstance(file_bytes_or_path, bytes):
        img = cv2.imdecode(np.frombuffer(file_bytes_or_path, np.uint8), cv2.IMREAD_COLOR)
    else:
        img = cv2.imread(str(file_bytes_or_path))

    if img is None:
        return data

    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(gray)
    try:
        raw_text = pytesseract.image_to_string(clahe, config="--psm 6")
    except Exception:
        raw_text = ""

    data.raw_text = raw_text

    # Detect Migrant / Other-State Transfer Certificate
    other_states = [
        "kerala", "karnataka", "andhra pradesh", "telangana", "maharashtra",
        "puducherry", "pondicherry", "delhi", "gujarat", "odisha", "west bengal",
        "uttar pradesh", "bihar", "rajasthan", "madhya pradesh", "assam", "punjab",
    ]
    for st_name in other_states:
        if re.search(rf'\b{st_name}\b', raw_text, re.IGNORECASE):
            data.issuing_state = st_name.title()
            data.is_migrant_tc = True
            break
    if not data.is_migrant_tc and re.search(r'\b(Migrant|Migration|Inter-?State)\b', raw_text, re.IGNORECASE):
        data.is_migrant_tc = True
        data.issuing_state = "Other State"
    if not data.issuing_state and re.search(r'\b(Tamil\s*Nadu|Chennai|Madurai|Coimbatore|Trichy|Salem)\b', raw_text, re.IGNORECASE):
        data.issuing_state = "Tamil Nadu"

    # Deceased person name
    m_name = re.search(r'(?:Name of the Deceased|Deceased Name|Name)[:\s]+(?:Late|Thiru|Tmt)?\s*([A-Za-z\s\.]+)', raw_text, re.IGNORECASE)
    if m_name:
        cand = m_name.group(1).split('\n')[0].strip()
        if not any(k in cand.lower() for k in ["birth", "death", "panchayat", "corporation"]):
            data.deceased_name = cand

    # Date of death
    m_dod = re.search(r'(?:Date of Death|Death Date)[:\s]+([0-3]?\d[/-][0-1]?\d[/-]\d{4})', raw_text, re.IGNORECASE)
    if m_dod:
        data.date_of_death = m_dod.group(1).replace('-', '/')

    # Registration No
    m_reg = re.search(r'(?:Registration\s*No|Reg\s*No)[:\s]+([A-Z0-9\-/]+)', raw_text, re.IGNORECASE)
    if m_reg:
        data.registration_number = m_reg.group(1).strip()

    snippets = []
    if data.deceased_name:
        snippets.append(f"Deceased: {data.deceased_name}")
    if data.date_of_death:
        snippets.append(f"Date of Death: {data.date_of_death}")
    if data.registration_number:
        snippets.append(f"Reg #{data.registration_number}")

    data.evidence_snippet = " · ".join(snippets) if snippets else "Death Certificate Verified"
    data.confidence = 0.90 if data.deceased_name and data.date_of_death else 0.60
    return data


# ── Disability Certificate ────────────────────────────────────────────────────
@dataclass
class DisabilityCertData:
    certificate_number: str = ""
    candidate_name: str = ""
    disability_type: str = ""
    disability_percentage: float = 0.0
    is_eligible_for_reservation: bool = False  # >= 40% per benchmark disability norms
    raw_text: str = ""
    evidence_snippet: str = ""
    confidence: float = 0.0


def parse_disability_certificate(file_bytes_or_path: bytes | str | np.ndarray) -> DisabilityCertData:
    init_tesseract()
    data = DisabilityCertData()
    if isinstance(file_bytes_or_path, np.ndarray):
        img = file_bytes_or_path
    elif isinstance(file_bytes_or_path, bytes):
        img = cv2.imdecode(np.frombuffer(file_bytes_or_path, np.uint8), cv2.IMREAD_COLOR)
    else:
        img = cv2.imread(str(file_bytes_or_path))

    if img is None:
        return data

    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(gray)
    try:
        raw_text = pytesseract.image_to_string(clahe, config="--psm 6")
    except Exception:
        raw_text = ""

    data.raw_text = raw_text

    # Detect Migrant / Other-State Transfer Certificate
    other_states = [
        "kerala", "karnataka", "andhra pradesh", "telangana", "maharashtra",
        "puducherry", "pondicherry", "delhi", "gujarat", "odisha", "west bengal",
        "uttar pradesh", "bihar", "rajasthan", "madhya pradesh", "assam", "punjab",
    ]
    for st_name in other_states:
        if re.search(rf'\b{st_name}\b', raw_text, re.IGNORECASE):
            data.issuing_state = st_name.title()
            data.is_migrant_tc = True
            break
    if not data.is_migrant_tc and re.search(r'\b(Migrant|Migration|Inter-?State)\b', raw_text, re.IGNORECASE):
        data.is_migrant_tc = True
        data.issuing_state = "Other State"
    if not data.issuing_state and re.search(r'\b(Tamil\s*Nadu|Chennai|Madurai|Coimbatore|Trichy|Salem)\b', raw_text, re.IGNORECASE):
        data.issuing_state = "Tamil Nadu"

    # Disability %
    m_pct = re.search(r'(\d{1,3})\s*(?:%|percent)', raw_text, re.IGNORECASE)
    if m_pct:
        try:
            pct = float(m_pct.group(1))
            if 1 <= pct <= 100:
                data.disability_percentage = pct
                data.is_eligible_for_reservation = (pct >= 40.0)
        except ValueError:
            pass

    # Disability Category
    if re.search(r'(Locomotor|Orthopedic|Physical)', raw_text, re.IGNORECASE):
        data.disability_type = "Locomotor Disability"
    elif re.search(r'(Visual|Blindness|Low Vision)', raw_text, re.IGNORECASE):
        data.disability_type = "Visual Impairment"
    elif re.search(r'(Hearing|Deaf|Speech)', raw_text, re.IGNORECASE):
        data.disability_type = "Hearing Impairment"
    else:
        data.disability_type = "Specified Disability"

    snippets = []
    if data.disability_percentage > 0:
        snippets.append(f"{data.disability_type} ({int(data.disability_percentage)}%)")
        if data.is_eligible_for_reservation:
            snippets.append("Meets Special Reservation (>= 40%)")
    if data.certificate_number:
        snippets.append(f"UDID: {data.certificate_number}")

    data.evidence_snippet = " · ".join(snippets) if snippets else "Disability Certificate Analyzed"
    data.confidence = 0.85 if data.disability_percentage > 0 else 0.50
    return data
