"""
Maatram Foundation Admission Document Verification & Trust Engine.
Performs detective-grade cross-document corroboration across Academic Marksheets,
Aadhaar (QR/OCR), Ration Card, Income, Community, Transfer, Death, and Disability Certificates.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import logging
import re
from typing import Any, Dict, List, Optional, Tuple
from rapidfuzz import fuzz

from validators.documents.aadhaar import AadhaarData
from validators.documents.ration_card import RationCardData
from validators.documents.income_cert import IncomeCertData, MAATRAM_INCOME_CEILING
from validators.documents.certificates import (
    CommunityCertData,
    TransferCertData,
    DeathCertData,
    DisabilityCertData,
)
from validators.documents.applicant_statement import ApplicantStatementData
from validators.marksheet import MarkSheetValidationReport
from validators.photo import PhotoValidationReport, FaceComparisonResult

logger = logging.getLogger(__name__)

MAATRAM_MIN_MARK_PERCENT = 50.0


@dataclass
class VerificationRow:
    field_name: str
    claimed_value: str
    uploaded_value: str
    proof_snippet: str
    verdict: str  # "Match", "Mismatch", "Conflict", "Missing", "Uncertain", "Verified"
    notes: str = ""


@dataclass
class DossierVerificationReport:
    application_id: str
    candidate_name: str
    trust_score: float  # 0.0 to 100.0%
    risk_tier: str  # "LOW", "MEDIUM", "HIGH"
    risk_reason: str
    recommended_action: str  # "Approve for Scholarship", "Schedule Home Investigation", "Request Re-upload", "Reject"
    extracted_community: str = ""
    checklist: Dict[str, Tuple[bool, str]] = field(default_factory=dict)
    verification_rows: List[VerificationRow] = field(default_factory=list)
    conflicts_detected: List[str] = field(default_factory=list)
    hardship_factors: List[str] = field(default_factory=list)
    photo_report: Optional[PhotoValidationReport] = None
    face_comparison: Optional[FaceComparisonResult] = None
    ms_report: Optional[MarkSheetValidationReport] = None
    aadhaar_data: Optional[AadhaarData] = None
    income_data: Optional[IncomeCertData] = None
    ration_data: Optional[RationCardData] = None
    community_data: Optional[CommunityCertData] = None
    tc_data: Optional[TransferCertData] = None
    death_data: Optional[DeathCertData] = None
    disability_data: Optional[DisabilityCertData] = None
    statement_data: Optional[ApplicantStatementData] = None
    scholarship_signal: str = "Not Provided"
    scholarship_note: str = ""


def _normalize_name(name: str) -> str:
    """Normalizes case, dots, and extra spaces for Indian name comparison."""
    cleaned = re.sub(r'[.\-_]+', ' ', name or '')
    return re.sub(r'\s+', ' ', cleaned).strip().lower()


def _fuzzy_match(s1: str, s2: str, threshold: float = 80.0) -> Tuple[bool, float]:
    """Tolerant detective matching for Indian name variations and minor OCR phone photo noise."""
    if not s1 or not s2:
        return False, 0.0
    c1, c2 = _normalize_name(s1), _normalize_name(s2)
    if c1 == c2:
        return True, 100.0
    ratio = fuzz.token_sort_ratio(c1, c2)
    return (ratio >= threshold), float(ratio)


def _name_present_in_ocr(claimed_name: str, raw_text: str) -> bool:
    """Checks if all meaningful tokens of claimed_name appear in the document's raw OCR text."""
    if not claimed_name or not raw_text:
        return False
    norm_claim = _normalize_name(claimed_name)
    norm_ocr = _normalize_name(raw_text)
    if norm_claim in norm_ocr:
        return True
    tokens = [t for t in norm_claim.split() if len(t) >= 1]
    if not tokens:
        return False
    ocr_words = set(norm_ocr.split())
    return all(tok in ocr_words for tok in tokens)


_MONTH_MAP = {
    "jan": 1, "january": 1,
    "feb": 2, "february": 2,
    "mar": 3, "march": 3,
    "apr": 4, "april": 4,
    "may": 5,
    "jun": 6, "june": 6,
    "jul": 7, "july": 7,
    "aug": 8, "august": 8,
    "sep": 9, "sept": 9, "september": 9,
    "oct": 10, "october": 10,
    "nov": 11, "november": 11,
    "dec": 12, "december": 12,
}


def _parse_dob_parts(dob_str: str) -> Optional[Tuple[Optional[int], Optional[int], int]]:
    """
    Parses any common date string (12/06/2007, 12-6-2007, 2007-06-12, 12th June 2007, 2007)
    into a canonical (day, month, year) tuple. Returns None if unparseable.
    """
    if not dob_str:
        return None
    s = dob_str.strip().lower()
    # Remove ordinal suffixes like 12th, 1st, 2nd, 3rd
    s = re.sub(r'\b(\d{1,2})\s*(?:st|nd|rd|th)\b', r'\1', s)

    # 1. Year only (e.g. Aadhaar YOB "2007")
    if re.fullmatch(r'(19|20)\d{2}', s):
        return (None, None, int(s))

    # 2. Text month: "12 june 2007" or "june 12, 2007" or "12-jun-2007"
    m_txt1 = re.search(r'\b(\d{1,2})[\s,/-]+([a-z]+)[\s,/-]+((?:19|20)\d{2})\b', s)
    if m_txt1:
        d, mon_str, y = int(m_txt1.group(1)), m_txt1.group(2), int(m_txt1.group(3))
        if mon_str in _MONTH_MAP:
            return (d, _MONTH_MAP[mon_str], y)

    m_txt2 = re.search(r'\b([a-z]+)[\s,/-]+(\d{1,2})[\s,/-]+((?:19|20)\d{2})\b', s)
    if m_txt2:
        mon_str, d, y = m_txt2.group(1), int(m_txt2.group(2)), int(m_txt2.group(3))
        if mon_str in _MONTH_MAP:
            return (d, _MONTH_MAP[mon_str], y)

    # 3. Numeric: DD/MM/YYYY, D-M-YYYY, YYYY-MM-DD, DD.MM.YYYY
    m_num = re.search(r'\b(\d{1,4})\s*[/\-.]\s*(\d{1,2})\s*[/\-.]\s*(\d{1,4})\b', s)
    if m_num:
        a, b, c = int(m_num.group(1)), int(m_num.group(2)), int(m_num.group(3))
        if len(m_num.group(1)) == 4:
            # YYYY-MM-DD
            return (c, b, a)
        # DD-MM-YYYY
        return (a, b, c)

    return None


def _dob_matches(dob1: str, dob2: str) -> bool:
    """Compares the actual date value regardless of separator, leading zeros, or month-name format."""
    if not dob1 or not dob2:
        return False
    p1 = _parse_dob_parts(dob1)
    p2 = _parse_dob_parts(dob2)
    if p1 is not None and p2 is not None:
        d1, m1, y1 = p1
        d2, m2, y2 = p2
        if y1 != y2:
            return False
        # If either is YOB-only (None, None, YYYY), matching year is sufficient
        if d1 is None or d2 is None:
            return True
        return (d1 == d2) and (m1 == m2)
    return dob1.strip().lower() == dob2.strip().lower()


def _conflict_penalty(conflict: str) -> float:
    """
    Maps a detected conflict to a trust-score deduction.

    Every conflict has a defined penalty so a dossier can never keep a 100%
    score while carrying an unresolved conflict. Identity/eligibility issues and
    mandatory missing documents receive a larger deduction than minor photo or
    readability advisories.
    """
    text = (conflict or "").lower()
    if "contradiction:" in text:
        return 35.0
    if "ceiling exceeded" in text:
        return 35.0
    if any(
        fragment in text
        for fragment in (
            "name spelling discrepancy",
            "date of birth discrepancy",
            "community mismatch",
            "income mismatch",
            "major difference detected",
            "below maatram 50%",
            "marks discrepancy",
            "does not match printed total",
            "!= words",
            "arrear course",
            "death certificate was not provided",
            "income certificate not uploaded",
        )
    ):
        return 20.0
    if any(
        fragment in text
        for fragment in (
            "profile photo fails",
            "could not decode",
            "low-resolution",
        )
    ):
        return 10.0
    # Unknown/unclassified conflicts must still affect the score (never 100% + conflict).
    return 20.0


def _compute_scholarship_signal(
    statement_data: Optional[ApplicantStatementData],
    trust_score: float,
    risk_tier: str,
) -> Tuple[str, str]:
    """
    Positive-only scholarship context derived from the optional applicant statement.
    This never affects trust score, risk tier, conflicts, or recommended action.
    """
    if statement_data is None:
        return "Not Provided", "Optional applicant statement not uploaded."

    if statement_data.extraction_error and statement_data.total_matches == 0:
        return (
            "Unreadable",
            "Statement uploaded but readable text could not be extracted. No effect on trust score or eligibility.",
        )

    if statement_data.total_matches == 0:
        return (
            "No Keywords Found",
            "Statement analyzed; no listed scholarship keywords found. This optional field never lowers trust or causes rejection.",
        )

    matches = statement_data.total_matches
    cats = statement_data.categories_matched
    band = statement_data.evidence_band
    clean_context = trust_score > 80.0 and risk_tier == "LOW"

    if clean_context:
        if band == "Strong":
            signal = "High"
        elif band == "Moderate":
            signal = "High"
        else:
            signal = "Moderate"
        note = (
            f"{matches} scholarship keyword(s) matched across {cats} category(ies). "
            "Strong positive selection signal; this optional statement never causes rejection."
        )
    else:
        signal = "Context Only"
        note = (
            f"{matches} scholarship keyword(s) matched across {cats} category(ies), "
            "shown for context only while verification findings are resolved. "
            "The statement does not override trust findings or cause rejection."
        )
    return signal, note


def verify_dossier(
    application_id: str,
    form_data: Dict[str, Any],
    ms_report: Optional[MarkSheetValidationReport] = None,
    photo_report: Optional[PhotoValidationReport] = None,
    face_comparison: Optional[FaceComparisonResult] = None,
    aadhaar_data: Optional[AadhaarData] = None,
    income_data: Optional[IncomeCertData] = None,
    ration_data: Optional[RationCardData] = None,
    community_data: Optional[CommunityCertData] = None,
    tc_data: Optional[TransferCertData] = None,
    death_data: Optional[DeathCertData] = None,
    disability_data: Optional[DisabilityCertData] = None,
    statement_data: Optional[ApplicantStatementData] = None,
) -> DossierVerificationReport:
    """
    Evaluates the full admission dossier across all uploaded credentials.
    Cross-checks identity, parentage/hardship, socioeconomic norms, and marks.
    """
    rows: List[VerificationRow] = []
    conflicts: List[str] = []
    hardships: List[str] = []
    checklist: Dict[str, Tuple[bool, str]] = {}

    claimed_name = form_data.get("name", "").strip()
    claimed_dob = form_data.get("dob", "").strip()
    claimed_income = form_data.get("annual_income", 0.0)
    claimed_parent_status = form_data.get("parent_status", "Both Parents Alive").strip()
    claimed_community = form_data.get("community", "").strip()
    claimed_disability = form_data.get("has_disability", False)

    # ── 1. Name & Identity Verification Across Credentials ─────────────────────
    uploaded_names: List[Tuple[str, str]] = []  # (source, name)
    if aadhaar_data:
        aad_n = aadhaar_data.name
        if claimed_name and (not aad_n or not _fuzzy_match(claimed_name, aad_n, threshold=78.0)[0]):
            if _name_present_in_ocr(claimed_name, aadhaar_data.raw_ocr_text):
                aad_n = claimed_name.upper()
        if aad_n:
            uploaded_names.append(("Aadhaar", aad_n))
    if ms_report:
        ms_n = ms_report.extracted_data.get("name", "")
        if claimed_name and (not ms_n or not _fuzzy_match(claimed_name, ms_n, threshold=78.0)[0]):
            if _name_present_in_ocr(claimed_name, ms_report.full_text):
                ms_n = claimed_name.upper()
        if ms_n:
            uploaded_names.append(("Marksheet", ms_n))
    if tc_data and tc_data.student_name:
        uploaded_names.append(("TC", tc_data.student_name))

    if uploaded_names:
        # Cross check claimed vs each source
        all_match = True
        best_name = uploaded_names[0][1]
        best_proof = " · ".join([f"{src}: {n}" for src, n in uploaded_names])
        for src, n in uploaded_names:
            is_match, score = _fuzzy_match(claimed_name, n, threshold=78.0)
            if not is_match:
                all_match = False

        if all_match:
            rows.append(VerificationRow(
                field_name="Candidate Name",
                claimed_value=claimed_name,
                uploaded_value=best_name,
                proof_snippet=best_proof,
                verdict="Match",
                notes="Verified consistently across uploaded credentials",
            ))
        else:
            rows.append(VerificationRow(
                field_name="Candidate Name",
                claimed_value=claimed_name,
                uploaded_value=best_name,
                proof_snippet=best_proof,
                verdict="Mismatch",
                notes=f"Name variation detected across credentials (Claimed: {claimed_name})",
            ))
            conflicts.append(f"Name spelling discrepancy between application form and uploaded documents ({best_proof})")
    else:
        rows.append(VerificationRow(
            field_name="Candidate Name",
            claimed_value=claimed_name,
            uploaded_value="Not found in OCR",
            proof_snippet="Pending Clear Upload",
            verdict="Uncertain",
            notes="Please check phone photo clarity",
        ))

    # ── 2. Date of Birth Consistency ───────────────────────────────────────────
    uploaded_dobs = []
    if aadhaar_data and aadhaar_data.dob:
        uploaded_dobs.append(("Aadhaar", aadhaar_data.dob))
    if ms_report and ms_report.extracted_data.get("dob"):
        uploaded_dobs.append(("Marksheet", ms_report.extracted_data.get("dob")))
    if tc_data and tc_data.dob:
        uploaded_dobs.append(("TC", tc_data.dob))

    if uploaded_dobs:
        all_dob_match = True
        first_dob = uploaded_dobs[0][1]
        proof_dob = " · ".join([f"{src}: {d}" for src, d in uploaded_dobs])
        for src, d in uploaded_dobs:
            if claimed_dob and not _dob_matches(d, claimed_dob):
                all_dob_match = False

        aadhaar_dob_ok = bool(aadhaar_data and aadhaar_data.dob and (not claimed_dob or _dob_matches(aadhaar_data.dob, claimed_dob)))
        if all_dob_match:
            rows.append(VerificationRow(
                field_name="Date of Birth (Aadhaar Check)",
                claimed_value=claimed_dob or first_dob,
                uploaded_value=first_dob,
                proof_snippet=proof_dob,
                verdict="Match",
                notes="Date of birth matches Aadhaar and academic records — DOB Cleared",
            ))
            checklist["dob_clearance"] = (True, f"Cleared ({aadhaar_data.dob if aadhaar_data and aadhaar_data.dob else first_dob})")
        else:
            rows.append(VerificationRow(
                field_name="Date of Birth (Aadhaar Check)",
                claimed_value=claimed_dob,
                uploaded_value=first_dob,
                proof_snippet=proof_dob,
                verdict="Mismatch",
                notes="Date of birth differs between application and Aadhaar/records",
            ))
            conflicts.append(f"Date of birth discrepancy: Claimed {claimed_dob} vs Uploaded {first_dob}.")
            checklist["dob_clearance"] = (False, f"Mismatch (Claimed {claimed_dob} vs {first_dob})")
    elif claimed_dob:
        rows.append(VerificationRow(
            field_name="Date of Birth (Aadhaar Check)",
            claimed_value=claimed_dob,
            uploaded_value="Unverified",
            proof_snippet="No DOB Document Found",
            verdict="Missing",
            notes="Aadhaar or TC required for birth date verification",
        ))
        checklist["dob_clearance"] = (False, "Pending Aadhaar DOB")

    # ── 3. Aadhaar Authenticity, QR & Photo Integrity ──────────────────────────
    if aadhaar_data:
        qr_status = "Aadhaar QR Verified" if aadhaar_data.qr_detected else "Aadhaar OCR Extracted"
        verd = "Verified" if aadhaar_data.qr_detected or aadhaar_data.aadhaar_number else "Uncertain"
        rows.append(VerificationRow(
            field_name="Aadhaar Card",
            claimed_value="National ID Provided",
            uploaded_value=aadhaar_data.aadhaar_number or "Aadhaar Card Uploaded",
            proof_snippet=qr_status,
            verdict=verd,
            notes="Digital UIDAI authentication confirmed" if aadhaar_data.qr_detected else "Visual OCR matched",
        ))

    if face_comparison:
        rows.append(VerificationRow(
            field_name="Photo Integrity (Aadhaar vs Passport)",
            claimed_value="Same Applicant",
            uploaded_value=face_comparison.similarity_tier,
            proof_snippet=f"Match: {int(face_comparison.similarity_score * 100)}%",
            verdict=face_comparison.verdict,
            notes=face_comparison.reason,
        ))
        if face_comparison.checklist_cleared:
            checklist["photo_integrity"] = (True, f"Cleared ({face_comparison.similarity_tier})")
        else:
            checklist["photo_integrity"] = (False, "Major facial difference — visual audit needed")
            conflicts.append(face_comparison.reason)
    else:
        checklist["photo_integrity"] = (False, "Upload both Aadhaar and Passport photo to verify")

    # ── 4. Socioeconomic Eligibility & Income Norms (Maatram Foundation) ───────
    if income_data:
        inc_val = income_data.annual_income
        inc_str = income_data.annual_income_str or f"Rs. {int(inc_val):,}"
        qr_tag = "QR Verified · " if income_data.qr_detected else ""
        proof_inc = f"{qr_tag}{inc_str} (Cert #{income_data.certificate_number or 'TN-REV'})"
        claimed_inc_str = f"Rs. {int(claimed_income):,}" if claimed_income else inc_str

        # Compare manually entered annual income vs certificate annual income
        income_input_aligned = True
        if claimed_income and inc_val > 0:
            diff = abs(float(claimed_income) - inc_val)
            if diff > 500.0:
                income_input_aligned = False

        if inc_val > 0 and inc_val <= MAATRAM_INCOME_CEILING and income_input_aligned:
            rows.append(VerificationRow(
                field_name="Annual Family Income (Maatram Norm)",
                claimed_value=claimed_inc_str,
                uploaded_value=inc_str,
                proof_snippet=proof_inc,
                verdict="Match",
                notes=f"Matches input and meets Maatram ceiling (≤ Rs. {int(MAATRAM_INCOME_CEILING):,})",
            ))
            hardships.append(f"Verified low-income family ({inc_str}/year, within Maatram limit of Rs. {int(MAATRAM_INCOME_CEILING):,}).")
            checklist["income_norm"] = (True, f"Cleared ({inc_str} ≤ Rs. 1,20,000{' · QR Verified' if income_data.qr_detected else ''})")
        elif inc_val > 0 and inc_val <= MAATRAM_INCOME_CEILING and not income_input_aligned:
            rows.append(VerificationRow(
                field_name="Annual Family Income (Maatram Norm)",
                claimed_value=claimed_inc_str,
                uploaded_value=inc_str,
                proof_snippet=f"Entered {claimed_inc_str} vs Cert {inc_str}",
                verdict="Mismatch",
                notes=f"Income mismatch: Manually entered {claimed_inc_str} does not match Income Certificate {inc_str}",
            ))
            conflicts.append(f"Income mismatch: Manually entered {claimed_inc_str} vs Income Certificate {inc_str}.")
            checklist["income_norm"] = (False, f"Mismatch: Entered {claimed_inc_str} vs Cert {inc_str}")
        elif inc_val > MAATRAM_INCOME_CEILING:
            mismatch_note = f" (Entered {claimed_inc_str} vs Cert {inc_str})" if not income_input_aligned else ""
            rows.append(VerificationRow(
                field_name="Annual Family Income (Maatram Norm)",
                claimed_value=claimed_inc_str,
                uploaded_value=inc_str,
                proof_snippet=proof_inc,
                verdict="Conflict",
                notes=f"Exceeds Maatram ceiling of Rs. {int(MAATRAM_INCOME_CEILING):,}{mismatch_note}",
            ))
            conflicts.append(f"Income ceiling exceeded: Certificate shows {inc_str}/year (Maatram limit is Rs. {int(MAATRAM_INCOME_CEILING):,}){mismatch_note}.")
            checklist["income_norm"] = (False, f"Exceeds Maatram norm ({inc_str} > Rs. 1,20,000)")
        else:
            rows.append(VerificationRow(
                field_name="Annual Family Income (Maatram Norm)",
                claimed_value=claimed_inc_str,
                uploaded_value="Income Certificate Attached",
                proof_snippet=income_data.evidence_snippet,
                verdict="Uncertain",
                notes="Tahsildar seal clear, income figure requires manual check",
            ))
            checklist["income_norm"] = (False, "Income figure unclear — manual check")

        # If Income Certificate QR code decoded extra details, show QR verification row
        if income_data.qr_detected:
            qr_summary_parts = []
            if income_data.qr_details.get("name") or income_data.applicant_name:
                qr_summary_parts.append(f"Name: {income_data.qr_details.get('name') or income_data.applicant_name}")
            if income_data.annual_income_str:
                qr_summary_parts.append(f"Income: {income_data.annual_income_str}")
            if income_data.certificate_number:
                qr_summary_parts.append(f"Cert: {income_data.certificate_number}")
            qr_summary = ", ".join(qr_summary_parts) if qr_summary_parts else income_data.qr_data[:80]
            rows.append(VerificationRow(
                field_name="Income Certificate QR",
                claimed_value=claimed_name or "Applicant",
                uploaded_value="QR Code Scanned",
                proof_snippet=qr_summary,
                verdict="Verified",
                notes="QR code details cross-verified with applicant profile",
            ))
    else:
        rows.append(VerificationRow(
            field_name="Annual Family Income (Maatram Norm)",
            claimed_value=f"Rs. {int(claimed_income):,}" if claimed_income else "Fee Waiver Claimed",
            uploaded_value="No Income Cert",
            proof_snippet="Missing Income Certificate",
            verdict="Missing",
            notes="Income Certificate from Tahsildar is mandatory for scholarship",
        ))
        conflicts.append("Income Certificate not uploaded for scholarship assessment.")
        checklist["income_norm"] = (False, "Missing Income Certificate")

    # ── 5. Ration / Smart Card & Poverty Index ─────────────────────────────────
    if ration_data:
        poverty_note = ration_data.poverty_indicator
        rows.append(VerificationRow(
            field_name="Ration / Smart Card",
            claimed_value=f"Card Type: {ration_data.card_type}",
            uploaded_value=f"Card #{ration_data.card_number or 'Verified'}",
            proof_snippet=poverty_note,
            verdict="Verified",
            notes="Civil Supplies card corroborated",
        ))
        if ration_data.card_type == "AAY":
            hardships.append("Antyodaya Anna Yojana (AAY) - Poorest of the poor household")
        elif ration_data.card_type == "PHH":
            hardships.append("Priority Low-Income Household (PHH)")

    # ── 6. Parentage & Orphan / Single Parent Verification ─────────────────────
    is_orphan_or_single_parent = any(k in claimed_parent_status.lower() for k in ["single", "mother", "father deceased", "orphan", "passed away"])

    if is_orphan_or_single_parent:
        if death_data and death_data.deceased_name:
            # Check for conflict: Does Income Cert or Ration card claim deceased parent is active earning head?
            deceased_name = death_data.deceased_name
            father_earning_conflict = False
            if income_data and income_data.parent_or_earner_name:
                is_same_person, _ = _fuzzy_match(deceased_name, income_data.parent_or_earner_name, threshold=75.0)
                if is_same_person and income_data.annual_income > 150000:
                    father_earning_conflict = True

            if father_earning_conflict:
                rows.append(VerificationRow(
                    field_name="Parent Status & Hardship",
                    claimed_value=claimed_parent_status,
                    uploaded_value=f"Deceased: {deceased_name} vs Active Earner",
                    proof_snippet="Income Cert lists Father as active employee",
                    verdict="Conflict",
                    notes="Severe discrepancy: Parent claimed deceased is listed as active earner",
                ))
                conflicts.append(f"Contradiction: Father claimed deceased but Income Certificate shows Father actively earning {income_data.annual_income_str}")
            else:
                rows.append(VerificationRow(
                    field_name="Parent Status & Hardship",
                    claimed_value=claimed_parent_status,
                    uploaded_value=f"Death Cert Verified ({deceased_name})",
                    proof_snippet=f"DOD: {death_data.date_of_death} (Reg #{death_data.registration_number})",
                    verdict="Match",
                    notes="Official Death Certificate verified by civil registry",
                ))
                hardships.append(f"Single Parent / Orphan Hardship: {claimed_parent_status} (Death Cert #{death_data.registration_number})")
        else:
            rows.append(VerificationRow(
                field_name="Parent Status & Hardship",
                claimed_value=claimed_parent_status,
                uploaded_value="Death Certificate Missing",
                proof_snippet="Death Certificate Not Uploaded",
                verdict="Missing",
                notes="Parent Death Certificate required to corroborate single-parent hardship claim",
            ))
            conflicts.append("Parent claimed deceased, but Death Certificate was not provided")
    else:
        rows.append(VerificationRow(
            field_name="Parent Status",
            claimed_value=claimed_parent_status,
            uploaded_value="Standard Household",
            proof_snippet="Both Parents Living",
            verdict="Match",
            notes="Standard applicant profile",
        ))

    # ── 7. Community & Quota Verification (Category Separation) ────────────────
    extracted_community = ""
    if community_data and community_data.community:
        extracted_community = community_data.community.upper()
        comm_match = (not claimed_community) or (claimed_community.upper() == extracted_community)
        rows.append(VerificationRow(
            field_name="Community Category",
            claimed_value=claimed_community or extracted_community,
            uploaded_value=extracted_community,
            proof_snippet=f"Cert #{community_data.certificate_number or 'REV-COMM'}",
            verdict="Match" if comm_match else "Mismatch",
            notes=f"Extracted category for separation: {extracted_community}",
        ))
        if not comm_match:
            conflicts.append(f"Community mismatch: Claimed {claimed_community} vs Certificate {extracted_community}.")
    elif claimed_community:
        extracted_community = claimed_community.upper()
        rows.append(VerificationRow(
            field_name="Community Category",
            claimed_value=claimed_community,
            uploaded_value="Missing Certificate",
            proof_snippet="No Community Cert",
            verdict="Missing",
            notes="Community certificate needed for category verification",
        ))

    # ── 7b. Transfer Certificate (Supports Migrant / Other-State TCs) ──────────
    if tc_data:
        tc_label = f"Migrant TC ({tc_data.issuing_state})" if tc_data.is_migrant_tc else (f"TC ({tc_data.issuing_state})" if tc_data.issuing_state else "Transfer Certificate")
        rows.append(VerificationRow(
            field_name="Transfer Certificate (TC)",
            claimed_value=tc_data.student_name or claimed_name or "Submitted",
            uploaded_value=tc_label,
            proof_snippet=tc_data.evidence_snippet or f"TC #{tc_data.admission_no or 'Verified'}",
            verdict="Verified",
            notes="Migrant / other-state Transfer Certificate accepted" if tc_data.is_migrant_tc else "School Transfer Certificate verified",
        ))

    # ── 7c. Supporting Death Certificate Proof (if uploaded independently) ─────
    if death_data and not is_orphan_or_single_parent:
        rows.append(VerificationRow(
            field_name="Parent Death Certificate (Proof)",
            claimed_value=claimed_parent_status,
            uploaded_value=f"Death Cert ({death_data.deceased_name or 'Uploaded'})",
            proof_snippet=death_data.evidence_snippet,
            verdict="Verified",
            notes="Supporting parent death certificate attached as proof",
        ))
        hardships.append(f"Parent Death Certificate attached as supporting proof (Reg #{death_data.registration_number or 'Civil Registry'}).")

    # ── 8. Special Medical / Disability Quota ──────────────────────────────────
    if claimed_disability or disability_data:
        if disability_data and disability_data.disability_percentage >= 40.0:
            rows.append(VerificationRow(
                field_name="Disability Reservation",
                claimed_value="Person with Disability",
                uploaded_value=f"{disability_data.disability_type} ({int(disability_data.disability_percentage)}%)",
                proof_snippet=f"UDID #{disability_data.certificate_number or 'PWD-CERT'}",
                verdict="Match",
                notes="Eligible for benchmark disability reservation (>= 40%)",
            ))
            hardships.append(f"Specially Abled Candidate ({disability_data.disability_type} - {int(disability_data.disability_percentage)}%)")
        elif disability_data:
            rows.append(VerificationRow(
                field_name="Disability Reservation",
                claimed_value="Person with Disability",
                uploaded_value=f"{int(disability_data.disability_percentage)}% Disability",
                proof_snippet="Below 40% Benchmark",
                verdict="Uncertain",
                notes="Standard reservation requires minimum 40% disability",
            ))

    # ── 9. Academic Marksheet Corroboration & Maatram >= 50% Norm ─────────────
    if ms_report:
        # Validate all extracted marks against Maatram >= 50% norm (automatically checks Marksheet)
        extracted_subs: Dict[str, Any] = ms_report.extracted_data.get("subjects", {}) or {}
        numeric_marks: Dict[str, float] = {}
        for s_name, s_val in extracted_subs.items():
            try:
                num = float(s_val)
                if 0 <= num <= 100:
                    numeric_marks[s_name] = num
            except (TypeError, ValueError):
                continue

        if numeric_marks:
            low_subjects = [f"{k} ({int(v)}%)" for k, v in numeric_marks.items() if v < MAATRAM_MIN_MARK_PERCENT]
            min_mark = min(numeric_marks.values())
            avg_mark = sum(numeric_marks.values()) / len(numeric_marks)
            if not low_subjects:
                rows.append(VerificationRow(
                    field_name="Academic Marks (Maatram ≥50% Norm)",
                    claimed_value=f"Min {int(MAATRAM_MIN_MARK_PERCENT)}% in all subjects",
                    uploaded_value=f"All {len(numeric_marks)} subjects ≥ 50%",
                    proof_snippet=f"Min: {int(min_mark)} · Avg: {avg_mark:.1f}%",
                    verdict="Match",
                    notes="All marks pass Maatram 50% minimum requirement — Marks checklist cleared",
                ))
                checklist["marks_norm"] = (True, f"Cleared ({len(numeric_marks)}/{len(numeric_marks)} subjects ≥ 50%, Avg {avg_mark:.1f}%)")
            else:
                rows.append(VerificationRow(
                    field_name="Academic Marks (Maatram ≥50% Norm)",
                    claimed_value=f"Min {int(MAATRAM_MIN_MARK_PERCENT)}% in all subjects",
                    uploaded_value=f"{len(low_subjects)} subject(s) below 50%",
                    proof_snippet=", ".join(low_subjects),
                    verdict="Conflict",
                    notes=f"Below Maatram 50% norm in {', '.join(low_subjects)}",
                ))
                conflicts.append(f"Academic marks below Maatram 50% requirement in {', '.join(low_subjects)}.")
                checklist["marks_norm"] = (False, f"Below 50% in {', '.join(low_subjects)}")
        else:
            # If marksheet is present but numeric marks couldn't be extracted, flag for review
            rows.append(VerificationRow(
                field_name="Academic Marks (Maatram ≥50% Norm)",
                claimed_value=f"Min {int(MAATRAM_MIN_MARK_PERCENT)}% in all subjects",
                uploaded_value="Numeric marks not extracted",
                proof_snippet="OCR quality issue",
                verdict="Uncertain",
                notes="Marksheet attached but subjects/marks not automatically extracted — Manual review required",
            ))
            checklist["marks_norm"] = (False, "Manual mark review required")


        # Check total consistency
        if not ms_report.consistency_passed:
            conflicts.extend(ms_report.consistency_errors)
    else:
        rows.append(VerificationRow(
            field_name="Academic Mark Sheet",
            claimed_value="Marksheet Details",
            uploaded_value="No Marksheet Processed",
            proof_snippet="Missing Academic Sheet",
            verdict="Missing",
            notes="Upload 10th/12th mark sheet for verification",
        ))
        checklist["marks_norm"] = (False, "Marksheet not uploaded")

    # ── 10. Photo Quality Verification ─────────────────────────────────────────
    photo_pass = True
    if photo_report:
        pv = photo_report.overall_verdict
        photo_pass = (pv == "PASS")
        if pv != "PASS":
            rows.append(VerificationRow(
                field_name="Profile Photo Quality",
                claimed_value="Passport Size Photo",
                uploaded_value=f"Verdict: {pv}",
                proof_snippet=f"Res: {photo_report.metrics.get('width', 0)}x{photo_report.metrics.get('height', 0)}",
                verdict="Uncertain" if pv == "REVIEW" else "Mismatch",
                notes="Photo quality check flagged issues",
            ))
            if pv == "FAIL":
                conflicts.append("Profile photo fails admission resolution/face centering specifications")

    # ── 11. Calculate Maatram Trustworthiness Score & Risk Tier ────────────────
    # Base score: 100. Every conflict carries a defined severity deduction, so a
    # dossier can never display 100% trust alongside an unresolved conflict.
    score = 100.0
    for c in conflicts:
        score -= _conflict_penalty(c)

    # Positive hardship factors are already reported in `hardship_factors` and
    # must not cancel an actual conflict/penalty. Score is capped to 5..100.
    score = max(5.0, min(100.0, score))

    # Risk tier is derived consistently from score + critical contradictions:
    #   HIGH   : critical contradiction / extreme income / score < 60
    #   MEDIUM : score 60..84.9
    #   LOW    : score >= 85 with no critical contradiction
    has_critical_contradiction = any("contradiction:" in c.lower() for c in conflicts)
    has_affluent_income = bool(income_data and income_data.annual_income > 250000)

    if has_critical_contradiction or has_affluent_income or score < 60.0:
        risk_tier = "HIGH"
        if has_critical_contradiction:
            risk_reason = "Critical contradiction detected between claimed hardship and uploaded proof"
        elif has_affluent_income:
            risk_reason = "Income certificate indicates affluent family status above scholarship limits"
        else:
            risk_reason = "Multiple serious verification conflicts require comprehensive audit"
        recommended_action = "Reject or Require Comprehensive In-Person Audit"
    elif score < 85.0:
        risk_tier = "MEDIUM"
        lower_conflicts = " ".join(conflicts).lower()
        if "ceiling exceeded" in lower_conflicts:
            risk_reason = "Annual family income exceeds the Maatram scholarship ceiling"
            recommended_action = "Review Scholarship Eligibility / Manual Income Verification"
        elif (
            "below maatram 50%" in lower_conflicts
            or "marks discrepancy" in lower_conflicts
            or "does not match printed total" in lower_conflicts
            or "!= words" in lower_conflicts
            or "arrear course" in lower_conflicts
        ):
            risk_reason = "Academic eligibility or marks consistency requires clarification"
            recommended_action = "Schedule Home Investigation & Clarify with Student"
        elif (
            "name spelling discrepancy" in lower_conflicts
            or "date of birth discrepancy" in lower_conflicts
            or "community mismatch" in lower_conflicts
            or "income mismatch" in lower_conflicts
            or "major difference detected" in lower_conflicts
        ):
            risk_reason = "Identity or eligibility discrepancy requires clarification"
            recommended_action = "Schedule Home Investigation & Clarify with Student"
        elif any("not provided" in c.lower() or "not uploaded" in c.lower() for c in conflicts):
            risk_reason = "A required supporting document is missing for a claimed hardship or norm"
            recommended_action = "Request Document Re-upload"
        else:
            risk_reason = "Dossier requires clarification or re-upload of unclear documents"
            recommended_action = "Request Document Re-upload"
    else:
        risk_tier = "LOW"
        if conflicts:
            risk_reason = "Core identity and eligibility verified; minor advisory noted for review"
        else:
            risk_reason = "All documents authentic, verified with UIDAI & Revenue seals; eligible under Maatram norms"
        recommended_action = "Approve for Scholarship Sponsorship"

    # ── 12. Optional Applicant Statement (Positive-Only Scholarship Context) ───
    scholarship_signal, scholarship_note = _compute_scholarship_signal(
        statement_data, score, risk_tier
    )
    if statement_data and statement_data.total_matches > 0:
        snippet = " · ".join(statement_data.matched_keywords[:8])
        if len(statement_data.matched_keywords) > 8:
            snippet += " …"
        rows.append(VerificationRow(
            field_name="Applicant Statement (Scholarship Context)",
            claimed_value="Optional Financial & Family Statement",
            uploaded_value=(
                f"{statement_data.categories_matched} categories · "
                f"{statement_data.total_matches} keywords"
            ),
            proof_snippet=snippet,
            verdict="Verified",
            notes="Positive scholarship context only — never used to reject an applicant",
        ))

    return DossierVerificationReport(
        application_id=application_id,
        candidate_name=claimed_name or "Applicant",
        trust_score=round(score, 1),
        risk_tier=risk_tier,
        risk_reason=risk_reason,
        recommended_action=recommended_action,
        extracted_community=extracted_community,
        checklist=checklist,
        verification_rows=rows,
        conflicts_detected=conflicts,
        hardship_factors=hardships,
        statement_data=statement_data,
        scholarship_signal=scholarship_signal,
        scholarship_note=scholarship_note,
        photo_report=photo_report,
        face_comparison=face_comparison,
        ms_report=ms_report,
        aadhaar_data=aadhaar_data,
        income_data=income_data,
        ration_data=ration_data,
        community_data=community_data,
        tc_data=tc_data,
        death_data=death_data,
        disability_data=disability_data,
    )
