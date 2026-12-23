"""
Tamil Nadu State Board Mark Sheet Parser (SSLC Class 10 and HSC Class 12).
Extracts candidate identity, subject marks (theory, practical, total), marks in words,
printed total, and result. Validates consistency of sum and figures vs words.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import logging
import re
from typing import Any, Dict, List, Optional, Tuple

from validators.formats.base import (
    match_subject_alias,
    normalize_numeric_str,
    words_to_number,
)
from validators.tesseract_utils import OCRLine, OCRWord
from rules import get_rules

logger = logging.getLogger(__name__)


@dataclass
class TNSubjectRow:
    canonical_name: str
    raw_name: str
    marks: int
    theory: Optional[int] = None
    practical: Optional[int] = None
    marks_word: Optional[str] = None
    confidence: float = 90.0
    bbox: Optional[Dict[str, int]] = None


@dataclass
class TNParseResult:
    is_hsc: bool
    register_number: Optional[str] = None
    name: Optional[str] = None
    dob: Optional[str] = None
    subjects: Dict[str, TNSubjectRow] = field(default_factory=dict)
    total_marks: Optional[int] = None
    result: Optional[str] = None
    sum_calculated: int = 0
    is_sum_consistent: bool = True
    inconsistencies: List[str] = field(default_factory=list)
    confidences: Dict[str, float] = field(default_factory=dict)
    bboxes: Dict[str, Dict[str, int]] = field(default_factory=dict)


_NAME_NOISE = (
    "DATE",
    "DOB",
    "REGISTER",
    "ROLL",
    "SESSION",
    "SCHOOL",
    "CANDIDATE",
    "MEDIUM",
    "INSTRUCTION",
    "EXAMINATION",
    "BOARD",
    "GOVERNMENT",
    "DEPARTMENT",
    "SUBJECT",
    "CERTIFICATE",
    "TOTAL MARK",
    "MARK CERTIFICATE",
    "ISSUE OF",
)


def _subject_zone_text(line: OCRLine) -> str:
    """
    Returns the leading subject-name words of a table row (skipping leading
    serial numbers / subject codes and stopping at the first marks column).
    Header sentences therefore cannot be fuzzy-matched as subjects.
    """
    parts: List[str] = []
    started = False
    for w in line.words:
        txt = w.text.strip()
        if not txt:
            continue
        cleaned = normalize_numeric_str(txt)
        if cleaned and cleaned.isdigit():
            if started:
                break
            continue
        if re.search(r"[A-Za-z]", txt):
            started = True
            parts.append(txt)
            if len(parts) >= 4:
                break
    return " ".join(parts)


def parse_tn_board_marksheet(
    text: str, lines: List[OCRLine], words: List[OCRWord]
) -> TNParseResult:
    """Parses Tamil Nadu SSLC or HSC mark sheet from OCR lines and words."""
    cfg = get_rules().get_format("tn_board") or {}
    aliases = cfg.get("subject_aliases", {})

    is_hsc = "HIGHER SECONDARY" in text.upper() or "HSC" in text.upper()
    result_obj = TNParseResult(is_hsc=is_hsc)

    # Combined 11th+12th mark sheets contain both "First Year" and "Second Year"
    # sections. For admission verification use the final (Second Year) section.
    section_start = 0
    for idx, line in enumerate(lines):
        if re.fullmatch(r"SECOND\s+YEAR[:\s]*", line.text.strip().upper()):
            section_start = idx + 1

    # 1. Extract Identity Fields (Register No, Name, DOB)
    for line_idx, line in enumerate(lines):
        line_txt = line.text.strip()
        line_upper = line_txt.upper()

        # Register Number
        if not result_obj.register_number:
            reg_match = re.search(
                r"(?:REG(?:ISTER)?\.?\s*(?:NO|NUM|NUMBER)?[:\s\-]+)([A-Z0-9]{5,12})",
                line_txt,
                re.IGNORECASE,
            )
            if reg_match:
                cand_reg = reg_match.group(1).strip()
                # Reject label words such as "NUMBER"/"INSTRUCTION" — real register numbers contain digits.
                if any(ch.isdigit() for ch in cand_reg):
                    result_obj.register_number = cand_reg
                    result_obj.bboxes["register_number"] = line.bbox
                    result_obj.confidences["register_number"] = line.avg_confidence
            elif "REG" in line_upper:
                for w in line.words:
                    clean_d = normalize_numeric_str(w.text)
                    if len(clean_d) >= 5 and any(ch.isdigit() for ch in clean_d):
                        result_obj.register_number = clean_d
                        result_obj.bboxes["register_number"] = w.bbox
                        result_obj.confidences["register_number"] = w.confidence
                        break

        # Candidate Name
        if not result_obj.name:
            name_match = re.search(
                r"(?:NAME(?:\s*OF\s*THE\s*CANDIDATE)?[:\s\-]+)([A-Za-z\.\s]{3,45})",
                line_txt,
                re.IGNORECASE,
            )
            if name_match:
                cand_name = name_match.group(1).strip()
                cand_name = re.sub(
                    r"\b(student\s*photo|photo(?:graph)?|signature|sign)\b.*$",
                    "",
                    cand_name,
                    flags=re.IGNORECASE,
                ).strip()
                if (
                    cand_name
                    and len(cand_name) >= 3
                    and any(ch.isupper() for ch in cand_name)
                    and not any(k in cand_name.upper() for k in _NAME_NOISE)
                ):
                    result_obj.name = cand_name
                    result_obj.bboxes["name"] = line.bbox
                    result_obj.confidences["name"] = line.avg_confidence

        # Date of Birth
        if not result_obj.dob and "DATE & TIME" not in line_upper:
            dob_match = re.search(
                r"(?:DOB|D\.O\.B|DATE\s*OF\s*BIRTH)?[:\s\-]*(\d{1,2}[\/\-\.]\d{1,2}[\/\-\.]\d{2,4})",
                line_txt,
                re.IGNORECASE,
            )
            if dob_match and ("DOB" in line_upper or "DATE" in line_upper or "BIRTH" in line_upper):
                d_val = dob_match.group(1).strip()
                d_parts = re.split(r"[/\-.]", d_val)
                valid_year = True
                if len(d_parts) == 3 and len(d_parts[-1]) == 4:
                    valid_year = 1980 <= int(d_parts[-1]) <= 2016
                if valid_year:
                    result_obj.dob = d_val
                    result_obj.bboxes["dob"] = line.bbox
                    result_obj.confidences["dob"] = line.avg_confidence

        # Total Marks (final year section only)
        if (
            line_idx >= section_start
            and result_obj.total_marks is None
            and ("TOTAL" in line_upper or "GRAND TOTAL" in line_upper)
        ):
            nums = re.findall(r"\b\d{1,4}\b", line_txt)
            for num_s in nums:
                try:
                    candidate = int(num_s)
                except ValueError:
                    continue
                if 1 <= candidate <= 1500:
                    result_obj.total_marks = candidate
                    result_obj.bboxes["total_marks"] = line.bbox
                    result_obj.confidences["total_marks"] = line.avg_confidence
                    break

        # Result status (final year section only)
        if not result_obj.result and line_idx >= section_start:
            if "PASS" in line_upper and "PASSED" not in line_upper:
                result_obj.result = "PASS"
            elif "FAIL" in line_upper:
                result_obj.result = "FAIL"

    # 1b. Fallbacks for PDF text layers where labels and values sit on adjacent lines
    if not result_obj.dob:
        for line in lines:
            for d in re.findall(r"\b(\d{1,2}[/\-.]\d{1,2}[/\-.]\d{4})\b", line.text):
                try:
                    yr = int(re.split(r"[/\-.]", d)[-1])
                except ValueError:
                    continue
                if 1980 <= yr <= 2016:
                    result_obj.dob = d
                    result_obj.bboxes["dob"] = line.bbox
                    result_obj.confidences["dob"] = line.avg_confidence
                    break
            if result_obj.dob:
                break

    if not result_obj.register_number:
        for line in lines:
            found = None
            for w in line.words:
                token = w.text.strip().strip(".,")
                if re.fullmatch(r"\d{10}", token):
                    found = (token, w)
                    break
            if found:
                result_obj.register_number = found[0]
                result_obj.bboxes["register_number"] = found[1].bbox
                result_obj.confidences["register_number"] = found[1].confidence
                break

    if not result_obj.name:
        for idx, line in enumerate(lines):
            upper_line = line.text.upper()
            if "NAME" in upper_line and "CANDIDATE" in upper_line:
                for nxt in lines[idx + 1: idx + 4]:
                    m_name = re.match(
                        r"^\s*([A-Z][A-Za-z\.]*(?:\s+[A-Z][A-Za-z\.]*){0,3}?)"
                        r"(?:\s+AND\b|\s+SON\b|\s+DATE\b|"
                        r"\s+(?:JAN|FEB|MAR|APR|MAY|JUN|JUL|AUG|SEP|OCT|NOV|DEC)\b|\s*$)",
                        nxt.text,
                    )
                    if m_name:
                        cand = m_name.group(1).strip()
                        if len(cand) >= 3 and not any(k in cand.upper() for k in _NAME_NOISE):
                            result_obj.name = cand
                            result_obj.bboxes["name"] = nxt.bbox
                            result_obj.confidences["name"] = nxt.avg_confidence
                            break
                if result_obj.name:
                    break

    # 2. Extract Subject Marks from Table Lines
    for line in lines[section_start:]:
        line_txt = line.text.strip()
        if not line_txt or len(line_txt) < 3:
            continue

        line_upper = line.text.upper()
        if any(
            h in line_upper
            for h in [
                "MAX MARKS",
                "THEORY",
                "PRACTICAL",
                "INTERNAL",
                "OBTAINED",
                "CENTRE",
                "REGISTER",
                "SUBJECT CODE",
                "PASSING",
                "ROLL NO",
                "SESSION",
                "GROUP CODE",
                "MEDIUM OF INSTRUCTION",
                "TOTAL MARKS",
                "TOTAL:",
            ]
        ):
            continue

        subject_zone = _subject_zone_text(line)
        if not subject_zone:
            continue
        m = match_subject_alias(subject_zone, aliases, threshold=72.0)
        if not m:
            continue
        matched_subject = m[0]

        # Find the last word in line.words that belongs to the subject name.
        # Guard against 1-2 letter tokens (e.g. trailing "P" grade) substring-matching.
        sub_tokens = matched_subject.lower().split()
        sub_end_idx = -1
        for idx, w in enumerate(line.words):
            w_norm = w.text.lower().strip(",.:;-()/")
            if not w_norm:
                continue
            for st in sub_tokens:
                if w_norm == st or (
                    len(w_norm) >= 3
                    and (w_norm in st or (len(st) >= 3 and st in w_norm))
                ):
                    sub_end_idx = idx
                    break

        # If we couldn't isolate the exact token, skip the first 2 tokens (sl no + subject)
        words_after = line.words[sub_end_idx + 1:] if sub_end_idx >= 0 else line.words[2:]

        line_numbers: List[Tuple[int, OCRWord]] = []
        words_after_subject: List[str] = []

        for w in words_after:
            clean_num = normalize_numeric_str(w.text)
            if clean_num.isdigit():
                val = int(clean_num)
                if 0 <= val <= 100:
                    line_numbers.append((val, w))
            else:
                if any(t in w.text.lower() for t in ["eight", "nine", "seven", "six", "five", "four", "three", "two", "one", "zero", "hundred"]):
                    words_after_subject.append(w.text)

        marks_word_str = " ".join(words_after_subject) if words_after_subject else None
        word_num = words_to_number(marks_word_str) if marks_word_str else None

        tot: Optional[int] = None
        th: Optional[int] = None
        pr: Optional[int] = None
        chosen_w: Optional[OCRWord] = None

        reasonable_nums = [(num, w) for num, w in line_numbers if 20 <= num <= 100]

        if is_hsc and len(line_numbers) >= 3:
            th = line_numbers[0][0]
            if len(line_numbers) >= 4:
                pr = line_numbers[1][0]
            # Marks Obtained for 100 is always the rightmost/last column (after Theory/Practical/Internal)
            tot = line_numbers[-1][0]
            chosen_w = line_numbers[-1][1]
        elif reasonable_nums:
            tot = reasonable_nums[-1][0]
            chosen_w = reasonable_nums[-1][1]
            if len(reasonable_nums) >= 2:
                th = reasonable_nums[0][0]
        elif line_numbers:
            tot = line_numbers[-1][0]
            chosen_w = line_numbers[-1][1]
        elif word_num is not None:
            tot = word_num
            chosen_w = words_after[0] if words_after else (line.words[-1] if line.words else None)

        # Cross-validation: if OCR digits had an error (e.g. 3) but words state SEVENTY THREE (73)
        if word_num is not None:
            if tot is None or (tot < 25 and word_num >= 25):
                tot = word_num
            elif abs(tot - word_num) > 0 and word_num >= 35:
                # If digits and words differ, verify against word_num
                pass

        if tot is None or not (0 <= tot <= 100):
            continue

        # Never let a later stray line overwrite an already-extracted subject row
        if matched_subject in result_obj.subjects:
            continue

        conf = chosen_w.confidence if chosen_w else line.avg_confidence
        bb = chosen_w.bbox if chosen_w else line.bbox

        row = TNSubjectRow(
            canonical_name=matched_subject,
            raw_name=line_txt,
            marks=tot,
            theory=th,
            practical=pr,
            marks_word=marks_word_str,
            confidence=conf,
            bbox=bb,
        )
        result_obj.subjects[matched_subject] = row
        result_obj.bboxes[matched_subject] = bb
        result_obj.confidences[matched_subject] = conf

        # Figures vs words validation
        if marks_word_str and word_num is not None:
            if word_num != tot:
                result_obj.inconsistencies.append(
                    f"{matched_subject}: figure {tot} != words '{marks_word_str}' ({word_num})"
                )

    calc_sum = sum(s.marks for s in result_obj.subjects.values())
    result_obj.sum_calculated = calc_sum
    if result_obj.total_marks is not None:
        if abs(calc_sum - result_obj.total_marks) > 0:
            result_obj.is_sum_consistent = False
            result_obj.inconsistencies.append(
                f"Sum of marks ({calc_sum}) does not match printed total ({result_obj.total_marks})"
            )
        else:
            result_obj.is_sum_consistent = True

    return result_obj
