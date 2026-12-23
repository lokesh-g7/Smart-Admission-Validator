"""
Optional Applicant Statement parser.

Applicants may upload a short typed note (PDF / DOCX / TXT) describing their
family background, financial hardship, academic achievement, attitude and
aspirations. This parser extracts readable text and matches an extensible,
positive-only scholarship keyword library.

Important rule: this statement can only add positive context. Missing or low
keyword evidence never creates a conflict and never reduces trustworthiness.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import logging
from pathlib import Path
import re
import unicodedata
from typing import Dict, List, Sequence, Tuple, Union

import cv2
import fitz
import pytesseract

from validators.document_io import (
    extract_text_from_document,
    is_native_text_usable,
    load_bgr_image,
)
from validators.tesseract_utils import init_tesseract

logger = logging.getLogger(__name__)

STATEMENT_CATEGORY_ORDER: Tuple[str, ...] = (
    "Family Status",
    "Gender",
    "Education",
    "Financial",
    "Academics",
    "Attitude",
    "Ambition",
    "Flexibility",
    "Social",
    "Potential",
    "Other Scholarship Indicators",
)


@dataclass
class ApplicantStatementData:
    raw_text: str = ""
    extraction_method: str = ""
    extraction_error: str = ""
    matched_keywords: List[str] = field(default_factory=list)
    matched_by_category: Dict[str, List[str]] = field(default_factory=dict)
    total_matches: int = 0
    categories_matched: int = 0
    evidence_band: str = "Not Provided"  # Strong / Moderate / Limited / No Matches / Unreadable / Not Provided


def _normalize_for_match(text: str) -> str:
    """Normalizes case, Unicode dashes/slashes and repeated whitespace for matching."""
    value = unicodedata.normalize("NFKC", text or "")
    value = value.replace("\u2019", "'").replace("\u2018", "'").replace("`", "'")
    # Treat dashes and slashes as word separators so "self-motivated",
    # "self motivated" and "self/motivated" match the same keyword.
    value = re.sub(r"[\u2010-\u2015\-/]", " ", value)
    value = re.sub(r"\s+", " ", value)
    return value.strip().lower()


def _phrase_patterns(*phrases: str) -> Tuple[str, ...]:
    """Builds word-bounded regex patterns from plain phrases."""
    built: List[str] = []
    for phrase in phrases:
        norm = _normalize_for_match(phrase)
        if not norm:
            continue
        escaped = [re.escape(part) for part in norm.split()]
        body = r"\s+".join(escaped)
        built.append(rf"(?<!\w){body}(?!\w)")
    return tuple(built)


# Each rule = (category, display_label, regex_patterns).
# The list is intentionally easy to extend: add a tuple to any category.
_RAW_KEYWORD_RULES: List[Tuple[str, str, Tuple[str, ...]]] = [
    # ── Family Status ─────────────────────────────────────────────────────────
    (
        "Family Status",
        "Orphan",
        _phrase_patterns("orphan", "orphaned", "fatherless and motherless"),
    ),
    (
        "Family Status",
        "Single Parent",
        _phrase_patterns(
            "single parent",
            "single mother",
            "single father",
            "widowed mother",
            "widowed father",
            "one parent only",
            "raised by a single parent",
            "raised by my mother",
            "raised by my father",
        ),
    ),
    (
        "Family Status",
        "Both Parents Deceased",
        _phrase_patterns(
            "both parents deceased",
            "both parents expired",
            "both parents passed away",
            "both parents are deceased",
            "lost both parents",
            "no parents alive",
            "both mother and father deceased",
        ),
    ),
    (
        "Family Status",
        "Father / Mother Deceased",
        _phrase_patterns(
            "father deceased",
            "mother deceased",
            "father expired",
            "mother expired",
            "father passed away",
            "mother passed away",
            "father is no more",
            "mother is no more",
            "lost my father",
            "lost my mother",
            "lost father",
            "lost mother",
        ),
    ),
    # ── Gender ────────────────────────────────────────────────────────────────
    (
        "Gender",
        "Girl Student",
        _phrase_patterns(
            "girl student",
            "female student",
            "girl child",
            "girl candidate",
            "woman student",
        ),
    ),
    # ── Education ─────────────────────────────────────────────────────────────
    (
        "Education",
        "First Generation Learner",
        _phrase_patterns(
            "first generation learner",
            "first generation student",
            "first generation background",
            "first in family to study",
            "first in my family to study",
        ),
    ),
    (
        "Education",
        "First Generation College Student",
        _phrase_patterns(
            "first generation college student",
            "first generation in college",
            "first in family to attend college",
            "first in my family to attend college",
            "first college goer in family",
            "first college goer in my family",
        ),
    ),
    (
        "Education",
        "First Generation Graduate",
        _phrase_patterns(
            "first generation graduate",
            "first graduate in family",
            "first graduate in my family",
            "first graduate",
            "first degree holder in family",
            "first degree holder in my family",
        ),
    ),
    (
        "Education",
        "12th Standard Completed",
        _phrase_patterns(
            "12th standard completed",
            "12th completed",
            "completed 12th",
            "completed 12th standard",
            "higher secondary completed",
            "completed higher secondary",
            "hsc completed",
            "12th pass",
            "passed 12th",
            "class 12 completed",
        ),
    ),
    (
        "Education",
        "Government School Student",
        _phrase_patterns(
            "government school student",
            "government school",
            "govt school",
            "government higher secondary school",
            "government high school",
            "studied in government school",
            "government school education",
        ),
    ),
    (
        "Education",
        "Government Aided School Student",
        _phrase_patterns(
            "government aided school student",
            "government aided school",
            "govt aided school",
            "aided school student",
            "aided school",
            "government aided higher secondary school",
        ),
    ),
    # ── Financial ─────────────────────────────────────────────────────────────
    (
        "Financial",
        "Economically Backward",
        _phrase_patterns(
            "economically backward",
            "economically weaker",
            "economically weak",
            "economically poor",
            "economically disadvantaged",
            "financially backward",
            "financially weak",
            "weaker section",
            "economically weaker section",
            "ews",
        ),
    ),
    (
        "Financial",
        "Low Family Income",
        _phrase_patterns(
            "low family income",
            "low income family",
            "low income household",
            "low annual income",
            "low family income background",
            "below poverty line",
            "bpl family",
            "bpl card",
            "poor family",
            "very poor family",
            "low socio economic status",
            "low socioeconomic status",
        ),
    ),
    (
        "Financial",
        "Daily Wage Worker Family",
        _phrase_patterns(
            "daily wage worker family",
            "daily wage worker",
            "daily wage earner",
            "daily wage labourer",
            "daily wage laborer",
            "daily wage labour",
            "daily wage labor",
            "daily wages",
            "daily wage job",
            "coolie family",
            "agricultural labour family",
            "agricultural laborer family",
        ),
    ),
    (
        "Financial",
        "Unemployed Parent",
        _phrase_patterns(
            "unemployed parent",
            "unemployed father",
            "unemployed mother",
            "father unemployed",
            "mother unemployed",
            "father is unemployed",
            "mother is unemployed",
            "parent is unemployed",
            "jobless parent",
            "jobless father",
            "jobless mother",
            "father is jobless",
            "mother is jobless",
            "no earning member",
            "no earning member in family",
        ),
    ),
    (
        "Financial",
        "Financial Hardship",
        _phrase_patterns(
            "financial hardship",
            "financial difficulties",
            "financial crisis",
            "hand to mouth",
            "poverty stricken",
            "no stable income",
            "irregular income",
            "cannot afford college fees",
            "unable to pay fees",
            "unable to pay college fees",
            "financial assistance for education",
            "need based financial support",
        ),
    ),
    # ── Academics ─────────────────────────────────────────────────────────────
    (
        "Academics",
        "75%+",
        (
            r"(?<!\d)75\s*(?:%|percent)(?:\s*\+)?",
            r"(?<!\d)(?:above|more\s+than|at\s+least)\s+75\s*(?:%|percent)",
            r"(?<!\d)75\s*(?:%|percent)\s*(?:or|and)\s+(?:above|more|up)",
        ),
    ),
    (
        "Academics",
        "85%+",
        (
            r"(?<!\d)85\s*(?:%|percent)(?:\s*\+)?",
            r"(?<!\d)(?:above|more\s+than|at\s+least)\s+85\s*(?:%|percent)",
            r"(?<!\d)85\s*(?:%|percent)\s*(?:or|and)\s+(?:above|more|up)",
        ),
    ),
    (
        "Academics",
        "Academic Excellence",
        _phrase_patterns(
            "academic excellence",
            "excellent academic",
            "excellent academics",
            "outstanding academic",
            "outstanding academics",
            "academic topper",
            "school topper",
            "class topper",
            "high academic merit",
            "high academic performance",
            "exceptional academic",
            "distinction in academics",
            "top rank",
            "rank holder",
        ),
    ),
    (
        "Academics",
        "Good Academic Performance",
        _phrase_patterns(
            "good academic performance",
            "good academic record",
            "good academic",
            "good academics",
            "good marks",
            "good score",
            "good results",
            "strong academic",
            "strong academic record",
            "consistent academic performance",
            "performed well in studies",
            "above average academic",
        ),
    ),
    # ── Attitude ──────────────────────────────────────────────────────────────
    (
        "Attitude",
        "Self-Motivated",
        _phrase_patterns(
            "self motivated",
            "self motivation",
            "self driven",
            "self starter",
            "internally motivated",
            "intrinsically motivated",
        ),
    ),
    (
        "Attitude",
        "Positive Attitude",
        _phrase_patterns(
            "positive attitude",
            "positive mindset",
            "positive outlook",
            "optimistic",
            "can do attitude",
        ),
    ),
    (
        "Attitude",
        "Determined to change themselves",
        _phrase_patterns(
            "determined to change themselves",
            "determined to change myself",
            "determined to change ourselves",
            "determined to change their life",
            "determined to change my life",
            "determined to improve myself",
            "determined to transform myself",
            "determined to transform their life",
        ),
    ),
    (
        "Attitude",
        "Does not give excuses",
        _phrase_patterns(
            "does not give excuses",
            "doesn't give excuses",
            "do not give excuses",
            "don't give excuses",
            "never gives excuses",
            "never give excuses",
            "no excuses",
            "does not make excuses",
            "doesn't make excuses",
            "never make excuses",
        ),
    ),
    (
        "Attitude",
        "Willing to make changes",
        _phrase_patterns(
            "willing to make changes",
            "willing to change",
            "ready to change",
            "open to change",
            "adaptable to change",
            "willing to adapt",
            "flexible to change",
        ),
    ),
    (
        "Attitude",
        "Hardworking",
        _phrase_patterns(
            "hardworking",
            "hard working",
            "diligent",
            "dedicated worker",
            "sincere and hardworking",
            "committed student",
        ),
    ),
    (
        "Attitude",
        "Disciplined",
        _phrase_patterns(
            "disciplined",
            "self disciplined",
            "punctual",
            "regular in studies",
        ),
    ),
    (
        "Attitude",
        "Perseverance",
        _phrase_patterns(
            "perseverance",
            "persistent",
            "never gives up",
            "never give up",
            "resilient",
            "resilience",
            "grit",
            "overcomes obstacles",
            "overcome obstacles",
        ),
    ),
    # ── Ambition ──────────────────────────────────────────────────────────────
    (
        "Ambition",
        "Career Aspiration",
        _phrase_patterns(
            "career aspiration",
            "career aspirations",
            "career goal",
            "career goals",
            "career ambition",
            "career objective",
            "dream career",
            "dream job",
            "aspire to become",
            "aspiring to become",
            "want to become",
            "aim to become",
            "goal is to become",
            "professional goal",
        ),
    ),
    (
        "Ambition",
        "Family Upliftment",
        _phrase_patterns(
            "family upliftment",
            "uplift my family",
            "uplift my family condition",
            "upliftment of my family",
            "improve my family condition",
            "improve family condition",
            "support my family",
            "help my family financially",
            "bring my family out of poverty",
            "lift my family out of poverty",
            "change my family life",
            "improve our standard of living",
            "family betterment",
        ),
    ),
    (
        "Ambition",
        "Burning desire to improve family's status",
        _phrase_patterns(
            "burning desire to improve family status",
            "burning desire to improve my family status",
            "burning desire to improve family's status",
            "burning desire to improve my family's status",
            "desire to improve family status",
            "desire to improve my family status",
            "improve family status",
            "improve my family status",
            "improve our family status",
            "improve our financial status",
            "improve family financial condition",
            "better life for my family",
        ),
    ),
    (
        "Ambition",
        "Goal-Oriented",
        _phrase_patterns(
            "goal oriented",
            "goal oriented student",
            "focused on goals",
            "clear career vision",
            "ambitious",
            "strong ambition",
        ),
    ),
    # ── Flexibility ───────────────────────────────────────────────────────────
    (
        "Flexibility",
        "Willingness to Relocate",
        _phrase_patterns(
            "willingness to relocate",
            "willing to relocate",
            "ready to relocate",
            "open to relocate",
            "willing to move",
            "ready to move",
            "can relocate",
            "relocation flexible",
            "flexible to relocate",
        ),
    ),
    (
        "Flexibility",
        "Flexible to relocate anywhere in Tamil Nadu",
        _phrase_patterns(
            "flexible to relocate anywhere in tamil nadu",
            "relocate anywhere in tamil nadu",
            "willing to relocate anywhere in tamil nadu",
            "ready to relocate anywhere in tamil nadu",
            "willing to move anywhere in tamil nadu",
            "any location in tamil nadu",
            "anywhere in tamil nadu",
            "flexible to relocate anywhere",
        ),
    ),
    # ── Social ────────────────────────────────────────────────────────────────
    (
        "Social",
        "Underprivileged Background",
        _phrase_patterns(
            "underprivileged background",
            "underprivileged",
            "disadvantaged background",
            "disadvantaged",
            "marginalized background",
            "marginalized",
            "socially backward",
            "weak socio economic background",
            "low socio economic background",
            "deprived background",
            "vulnerable background",
        ),
    ),
    (
        "Social",
        "Rural / Village Background",
        _phrase_patterns(
            "rural background",
            "village background",
            "from a village",
            "rural area",
            "village family",
        ),
    ),
    # ── Potential ─────────────────────────────────────────────────────────────
    (
        "Potential",
        "Determination",
        _phrase_patterns(
            "determination",
            "determination to succeed",
            "strong determination",
            "strong will",
            "willpower",
            "will power",
        ),
    ),
    (
        "Potential",
        "Learning Potential",
        _phrase_patterns(
            "learning potential",
            "potential to learn",
            "eager to learn",
            "keen to learn",
            "willing to learn",
            "desire to learn",
            "quick learner",
            "fast learner",
            "curious learner",
            "growth mindset",
            "self learner",
            "continuous learning",
            "inquisitive",
        ),
    ),
    # ── Additional relevant scholarship indicators ────────────────────────────
    (
        "Other Scholarship Indicators",
        "Leadership",
        _phrase_patterns(
            "leadership",
            "leadership qualities",
            "class representative",
            "head boy",
            "head girl",
            "prefect",
            "team leader",
            "school captain",
            "department captain",
        ),
    ),
    (
        "Other Scholarship Indicators",
        "Community Service",
        _phrase_patterns(
            "community service",
            "social service",
            "volunteering",
            "volunteer work",
            "nss volunteer",
            "nss",
            "ncc",
            "scouts",
            "social work",
            "helping others",
        ),
    ),
    (
        "Other Scholarship Indicators",
        "Extracurricular Excellence",
        _phrase_patterns(
            "extracurricular",
            "extra curricular",
            "sports achievement",
            "state level player",
            "district level player",
            "state level sports",
            "district level sports",
            "state level competition",
            "district level competition",
            "cultural achievement",
            "debate competition",
            "quiz competition",
            "olympiad",
            "science exhibition",
            "coding competition",
            "hackathon",
        ),
    ),
    (
        "Other Scholarship Indicators",
        "Innovation / Research",
        _phrase_patterns(
            "innovation",
            "innovative",
            "research",
            "research project",
            "science project",
            "project exhibition",
            "coding",
            "programming",
            "robotics",
            "entrepreneurship",
            "entrepreneurial",
        ),
    ),
    (
        "Other Scholarship Indicators",
        "Communication Skills",
        _phrase_patterns(
            "communication skills",
            "public speaking",
            "presentation skills",
            "good communication",
            "leadership and communication",
        ),
    ),
    (
        "Other Scholarship Indicators",
        "Social Responsibility",
        _phrase_patterns(
            "role model",
            "social responsibility",
            "give back to society",
            "serve the community",
            "social awareness",
            "nation building",
        ),
    ),
]


@dataclass(frozen=True)
class _CompiledRule:
    category: str
    label: str
    patterns: Tuple[re.Pattern, ...]


KEYWORD_RULES: List[_CompiledRule] = [
    _CompiledRule(
        category=category,
        label=label,
        patterns=tuple(re.compile(pattern, re.IGNORECASE) for pattern in patterns),
    )
    for category, label, patterns in _RAW_KEYWORD_RULES
]


def register_keyword_rule(category: str, label: str, phrases: Sequence[str]) -> None:
    """
    Extends the scholarship keyword library at runtime.

    `phrases` are plain keywords/variants (case, hyphen, slash and whitespace
    variants are handled automatically). New categories are supported and will
    appear after the built-in categories in the result.
    """
    patterns = tuple(
        re.compile(pattern, re.IGNORECASE) for pattern in _phrase_patterns(*phrases)
    )
    if not patterns:
        return
    KEYWORD_RULES.append(_CompiledRule(category=category, label=label, patterns=patterns))


def _extract_pdf_text_all_pages(source: Union[bytes, str, Path]) -> str:
    """Reads the embedded text layer across every page of a PDF statement."""
    doc = None
    try:
        if isinstance(source, (str, Path)):
            doc = fitz.open(str(source))
        else:
            doc = fitz.open(stream=bytes(source), filetype="pdf")
        pages: List[str] = []
        for page in doc:
            page_text = page.get_text("text")
            if page_text and page_text.strip():
                pages.append(page_text.strip())
        return "\n".join(pages)
    except Exception as exc:
        logger.debug("Applicant statement PDF text extraction failed: %s", exc)
        return ""
    finally:
        if doc is not None:
            try:
                doc.close()
            except Exception:
                pass


def _source_is_pdf(source: Union[bytes, str, Path]) -> bool:
    try:
        if isinstance(source, (str, Path)):
            with open(source, "rb") as f:
                return f.read(4) == b"%PDF"
        return bytes(source[:4]) == b"%PDF"
    except Exception:
        return False


def _ocr_statement_page(source: Union[bytes, str, Path]) -> str:
    init_tesseract()
    img = load_bgr_image(source)
    if img is None:
        return ""
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    h, w = gray.shape[:2]
    if w < 1300:
        scale = min(3.0, 1300.0 / max(1, w))
        gray = cv2.resize(
            gray, (int(round(w * scale)), int(round(h * scale))), interpolation=cv2.INTER_CUBIC
        )
    try:
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(gray)
    except Exception:
        clahe = gray
    candidates: List[str] = []
    for config in ("--psm 6", "--psm 4"):
        try:
            txt = pytesseract.image_to_string(clahe, config=config)
            if txt.strip():
                candidates.append(txt.strip())
        except Exception:
            continue
    return max(candidates, key=len) if candidates else ""


def extract_statement_text(source: Union[bytes, str, Path]) -> Tuple[str, str]:
    """Returns (text, extraction_method). Falls back to OCR for image-only PDFs."""
    if source is None:
        return "", ""
    if _source_is_pdf(source):
        native_text = _extract_pdf_text_all_pages(source)
        if is_native_text_usable(native_text):
            return native_text.strip(), "pdf_text_layer"
        ocr_text = _ocr_statement_page(source)
        if ocr_text and len(ocr_text) >= len(native_text.strip()):
            return ocr_text.strip(), "ocr"
        return native_text.strip(), "pdf_text_layer"

    try:
        text = extract_text_from_document(source)
    except Exception as exc:
        logger.warning("Applicant statement text extraction failed: %s", exc)
        text = ""
    return (text or "").strip(), "document_text"


def match_scholarship_keywords(raw_text: str) -> Tuple[List[str], Dict[str, List[str]]]:
    """Matches normalized statement text against the keyword library."""
    normalized = _normalize_for_match(raw_text)
    matched_keywords: List[str] = []
    matched_by_category: Dict[str, List[str]] = {}
    if not normalized:
        return matched_keywords, matched_by_category

    for rule in KEYWORD_RULES:
        if any(pattern.search(normalized) for pattern in rule.patterns):
            matched_keywords.append(rule.label)
            matched_by_category.setdefault(rule.category, []).append(rule.label)

    # Keep a stable category order
    ordered: Dict[str, List[str]] = {}
    for category in STATEMENT_CATEGORY_ORDER:
        if category in matched_by_category:
            ordered[category] = matched_by_category[category]
    for category, labels in matched_by_category.items():
        if category not in ordered:
            ordered[category] = labels
    return matched_keywords, ordered


def _evidence_band(total_matches: int, categories_matched: int) -> str:
    if total_matches == 0:
        return "No Matches"
    if categories_matched >= 4 or total_matches >= 6:
        return "Strong"
    if categories_matched >= 2 or total_matches >= 3:
        return "Moderate"
    return "Limited"


def parse_applicant_statement(
    source: Union[bytes, str, Path, None],
) -> ApplicantStatementData:
    """Extracts text and scholarship keyword evidence from an optional statement."""
    data = ApplicantStatementData()
    if source is None:
        return data
    if isinstance(source, (bytes, bytearray)) and not bytes(source).strip():
        return data

    text, method = extract_statement_text(source)
    data.raw_text = text
    data.extraction_method = method
    if not text.strip():
        data.extraction_error = "Could not extract readable text from the applicant statement."
        data.evidence_band = "Unreadable"
        return data

    matched, by_category = match_scholarship_keywords(text)
    data.matched_keywords = matched
    data.matched_by_category = by_category
    data.total_matches = len(matched)
    data.categories_matched = len(by_category)
    data.evidence_band = _evidence_band(data.total_matches, data.categories_matched)
    return data
