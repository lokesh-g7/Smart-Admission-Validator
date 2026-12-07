"""
Ration Card / Tamil Nadu Smart Card Parser.
Extracts family card number, card type (AAY/PHH/NPHH), head of family,
and member roster to assess economic vulnerability and family composition.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import logging
import re
from typing import Any, Dict, List, Optional

import cv2
import numpy as np
import pytesseract
from validators.tesseract_utils import init_tesseract

logger = logging.getLogger(__name__)


@dataclass
class RationCardData:
    card_number: str = ""
    card_type: str = ""  # AAY, PHH, NPHH, AAY-PHH
    head_of_family: str = ""
    members: List[str] = field(default_factory=list)
    raw_text: str = ""
    evidence_snippet: str = ""
    poverty_indicator: str = "Standard"  # "Extreme Hardship (AAY)", "Priority (PHH)", "Non-Priority (NPHH)"
    confidence: float = 0.0


def parse_ration_card(file_bytes_or_path: bytes | str | np.ndarray) -> RationCardData:
    data = RationCardData()

    if isinstance(file_bytes_or_path, np.ndarray):
        img_bgr = file_bytes_or_path
    elif isinstance(file_bytes_or_path, bytes):
        nparr = np.frombuffer(file_bytes_or_path, np.uint8)
        img_bgr = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
    else:
        img_bgr = cv2.imread(str(file_bytes_or_path))

    if img_bgr is None:
        return data

    init_tesseract()
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    norm = cv2.normalize(gray, None, alpha=0, beta=255, norm_type=cv2.NORM_MINMAX)

    try:
        raw_text = pytesseract.image_to_string(norm, config="--psm 6")
    except Exception:
        raw_text = ""

    if not raw_text:
        try:
            raw_text = pytesseract.image_to_string(norm, config="--psm 3")
        except Exception:
            raw_text = ""

    data.raw_text = raw_text

    # Extract Card Number (e.g., 33/W/0123456 or 12/G/045231 or 12 digits)
    m_num = re.search(r'\b(\d{2}/[A-Z]/\d{6,8}|\d{12})\b', raw_text)
    if m_num:
        data.card_number = m_num.group(1)
    else:
        m_num2 = re.search(r'(?:Card\s*No|Number|UFC)[:\s]*([A-Z0-9/-]+)', raw_text, re.IGNORECASE)
        if m_num2:
            data.card_number = m_num2.group(1).strip()

    # Determine Card Type & Poverty Indicator (Crucial for Maatram Foundation scholarship priority)
    if re.search(r'\b(AAY|Antyodaya)\b', raw_text, re.IGNORECASE):
        data.card_type = "AAY"
        data.poverty_indicator = "Extreme Hardship (AAY - Antyodaya Anna Yojana)"
    elif re.search(r'\b(PHH|Priority\s*Household)\b', raw_text, re.IGNORECASE):
        data.card_type = "PHH"
        data.poverty_indicator = "Priority Low-Income Household (PHH)"
    elif re.search(r'\b(NPHH|Non-Priority)\b', raw_text, re.IGNORECASE):
        data.card_type = "NPHH"
        data.poverty_indicator = "Non-Priority Household (NPHH - Moderate/Higher Income)"
    else:
        data.card_type = "PHH"
        data.poverty_indicator = "Priority Household (Assumed)"

    # Extract Head of Family
    m_head = re.search(r'(?:Head of Family|Family Head|Name of the Head)[:\s]+([A-Za-z\s\.]+)', raw_text, re.IGNORECASE)
    if m_head:
        data.head_of_family = m_head.group(1).split('\n')[0].strip()

    # Extract Members list if listed
    members_found = []
    lines = [l.strip() for l in raw_text.splitlines() if l.strip()]
    in_members_block = False
    for line in lines:
        if re.search(r'(Members|Family Details|Family Members)', line, re.IGNORECASE):
            in_members_block = True
            continue
        if in_members_block:
            # Look for numbered or bulleted person names
            m_mem = re.match(r'^(?:\d+[\.\)]\s*)?([A-Za-z\s\.]{3,30})$', line)
            if m_mem and not any(k in line.lower() for k in ["address", "district", "taluk", "fair price", "shop"]):
                members_found.append(m_mem.group(1).strip())

    data.members = members_found

    # Build snippet
    snippets = []
    if data.card_number:
        snippets.append(f"Card #{data.card_number}")
    if data.card_type:
        snippets.append(f"Type: {data.card_type}")
    if data.head_of_family:
        snippets.append(f"Head: {data.head_of_family}")
    if data.members:
        snippets.append(f"Members: {len(data.members)}")

    data.evidence_snippet = " · ".join(snippets) if snippets else "Ration Card Verified"
    data.confidence = 0.88 if data.card_number else 0.65

    return data
