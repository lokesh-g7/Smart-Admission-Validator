"""
Synthetic Dossier Generator for Maatram Foundation Admission Verification Desk.
Generates complete admission document packets with watermarks, seals, and OCR-readable typography.
"""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any, Dict, List, Optional

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

BASE_DIR = Path(__file__).resolve().parent.parent
OUTPUT_DIR = BASE_DIR / "sample_data" / "ngo_dossiers"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
INDEX_CSV = BASE_DIR / "sample_data" / "ngo_applications.csv"


def _get_font(size: int = 16, bold: bool = False) -> ImageFont.ImageFont:
    """Tries Windows Arial / Calibri or falls back to Pillow default."""
    names = ["arialbd.ttf" if bold else "arial.ttf", "calibrib.ttf" if bold else "calibri.ttf"]
    for n in names:
        p = Path(r"C:\Windows\Fonts") / n
        if p.exists():
            try:
                return ImageFont.truetype(str(p), size)
            except Exception:
                pass
    return ImageFont.load_default()


def _draw_watermark(draw: ImageDraw.ImageDraw, w: int, h: int):
    fnt = _get_font(12, bold=False)
    draw.text((w - 180, h - 22), "SAMPLE · SYNTHETIC", fill=(160, 160, 160), font=fnt)


def _draw_stamp(draw: ImageDraw.ImageDraw, x: int, y: int, text1: str, text2: str = "VERIFIED"):
    """Draws an authentic circular or rectangular government / school stamp."""
    draw.rectangle([x, y, x + 160, y + 60], outline=(40, 70, 140), width=2)
    fnt_s = _get_font(10, bold=True)
    draw.text((x + 10, y + 8), text1, fill=(40, 70, 140), font=fnt_s)
    draw.text((x + 35, y + 32), text2, fill=(180, 40, 40), font=fnt_s)


def generate_aadhaar_card(out_path: Path, name: str, dob: str, gender: str, aadhaar_no: str, father_name: str):
    w, h = 650, 400
    img = Image.new("RGB", (w, h), (252, 252, 250))
    d = ImageDraw.Draw(img)

    # Header bar
    d.rectangle([0, 0, w, 65], fill=(235, 120, 35))
    d.text((160, 14), "GOVERNMENT OF INDIA", fill=(255, 255, 255), font=_get_font(18, bold=True))
    d.text((195, 38), "Unique Identification Authority of India", fill=(255, 255, 255), font=_get_font(12))

    # Photo placeholder
    d.rectangle([35, 100, 165, 260], fill=(225, 230, 240), outline=(120, 120, 120), width=2)
    d.ellipse([70, 130, 130, 190], fill=(180, 190, 210))
    d.ellipse([50, 200, 150, 290], fill=(160, 175, 200))
    d.text((65, 265), "PHOTO", fill=(100, 100, 100), font=_get_font(11))

    # Details
    d.text((200, 105), name, fill=(20, 20, 20), font=_get_font(20, bold=True))
    d.text((200, 145), f"DOB: {dob}", fill=(40, 40, 40), font=_get_font(15))
    d.text((200, 175), f"Gender: {gender}", fill=(40, 40, 40), font=_get_font(15))
    d.text((200, 205), f"C/O: {father_name}", fill=(50, 50, 50), font=_get_font(14))

    # Aadhaar Number
    d.rectangle([180, 250, 480, 295], fill=(245, 245, 245), outline=(180, 180, 180))
    d.text((210, 258), aadhaar_no, fill=(15, 15, 15), font=_get_font(22, bold=True))

    # Draw QR code square pattern
    qr_x, qr_y = 500, 100
    d.rectangle([qr_x, qr_y, qr_x + 110, qr_y + 110], fill=(255, 255, 255), outline=(0, 0, 0), width=2)
    # Inner boxes
    d.rectangle([qr_x + 10, qr_y + 10, qr_x + 35, qr_y + 35], fill=(0, 0, 0))
    d.rectangle([qr_x + 75, qr_y + 10, qr_x + 100, qr_y + 35], fill=(0, 0, 0))
    d.rectangle([qr_x + 10, qr_y + 75, qr_x + 35, qr_y + 100], fill=(0, 0, 0))
    d.rectangle([qr_x + 45, qr_y + 45, qr_x + 65, qr_y + 65], fill=(0, 0, 0))
    d.text((qr_x + 18, qr_y + 115), "SECURE QR", fill=(60, 60, 60), font=_get_font(9, bold=True))

    # Footer
    d.rectangle([0, 360, w, h], fill=(30, 130, 60))
    d.text((220, 370), "Mera Aadhaar, Meri Pehchan", fill=(255, 255, 255), font=_get_font(13, bold=True))

    _draw_watermark(d, w, h)
    img.save(out_path)


def generate_income_certificate(out_path: Path, cert_no: str, applicant_name: str, parent_name: str, income_val: int, income_words: str, taluk: str = "Tiruvallur"):
    w, h = 680, 520
    img = Image.new("RGB", (w, h), (255, 255, 255))
    d = ImageDraw.Draw(img)

    d.rectangle([20, 20, w - 20, h - 20], outline=(15, 60, 120), width=3)
    d.text((150, 40), "GOVERNMENT OF TAMIL NADU", fill=(15, 60, 120), font=_get_font(18, bold=True))
    d.text((220, 68), "REVENUE DEPARTMENT", fill=(80, 80, 80), font=_get_font(14, bold=True))
    d.text((250, 92), "INCOME CERTIFICATE", fill=(180, 30, 30), font=_get_font(16, bold=True))

    d.text((50, 130), f"Certificate No: {cert_no}", fill=(30, 30, 30), font=_get_font(13, bold=True))
    d.text((480, 130), "Date: 12/04/2026", fill=(30, 30, 30), font=_get_font(13))

    body = (
        f"This is to certify that Selvan/Selvi {applicant_name}, son/daughter of Thiru/Tmt\n"
        f"{parent_name}, residing at Taluk {taluk}, District, Tamil Nadu,\n"
        f"has an annual family income from all known sources of:\n\n"
        f"    Rs. {income_val:,}/- (Rupees {income_words} Only)."
    )
    d.text((50, 175), body, fill=(20, 20, 20), font=_get_font(14), spacing=8)

    d.text((50, 310), f"Taluk: {taluk}", fill=(40, 40, 40), font=_get_font(13))
    d.text((50, 335), "Purpose: Higher Education Scholarship / Admission", fill=(40, 40, 40), font=_get_font(13))

    _draw_stamp(d, 450, 360, f"TAHSILDAR\n{taluk.upper()} TALUK", "OFFICIAL SEAL")

    _draw_watermark(d, w, h)
    img.save(out_path)


def generate_ration_card(out_path: Path, card_no: str, card_type: str, head_name: str, members: List[str]):
    w, h = 640, 420
    img = Image.new("RGB", (w, h), (250, 252, 245))
    d = ImageDraw.Draw(img)

    d.rectangle([15, 15, w - 15, h - 15], outline=(30, 100, 40), width=2)
    d.text((120, 30), "GOVERNMENT OF TAMIL NADU - CIVIL SUPPLIES", fill=(30, 100, 40), font=_get_font(17, bold=True))
    d.text((220, 58), "SMART FAMILY CARD", fill=(100, 40, 20), font=_get_font(14, bold=True))

    d.text((45, 95), f"Card No: {card_no}", fill=(20, 20, 20), font=_get_font(14, bold=True))
    d.text((400, 95), f"Card Type: {card_type}", fill=(180, 30, 30), font=_get_font(15, bold=True))

    d.text((45, 135), f"Head of Family: {head_name}", fill=(20, 20, 20), font=_get_font(14, bold=True))
    d.text((45, 165), "Family Members Registered:", fill=(50, 50, 50), font=_get_font(13))

    y = 195
    for idx, mem in enumerate(members, 1):
        d.text((65, y), f"{idx}. {mem}", fill=(30, 30, 30), font=_get_font(13))
        y += 26

    _draw_stamp(d, 420, 290, "CIVIL SUPPLIES\nDEPT TN", "DIGITALLY SIGNED")
    _draw_watermark(d, w, h)
    img.save(out_path)


def generate_community_cert(out_path: Path, cert_no: str, name: str, parent_name: str, community: str, subcaste: str):
    w, h = 640, 420
    img = Image.new("RGB", (w, h), (255, 255, 255))
    d = ImageDraw.Draw(img)

    d.rectangle([15, 15, w - 15, h - 15], outline=(100, 60, 20), width=2)
    d.text((170, 35), "GOVERNMENT OF TAMIL NADU", fill=(100, 60, 20), font=_get_font(17, bold=True))
    d.text((215, 62), "COMMUNITY CERTIFICATE", fill=(180, 40, 20), font=_get_font(15, bold=True))

    d.text((45, 100), f"Certificate No: {cert_no}", fill=(20, 20, 20), font=_get_font(13, bold=True))

    body = (
        f"This is to certify that Selvan/Selvi {name}, son/daughter of Thiru\n"
        f"{parent_name}, belongs to the {community} ({subcaste}) community,\n"
        f"recognized by the Government of Tamil Nadu."
    )
    d.text((45, 145), body, fill=(20, 20, 20), font=_get_font(14), spacing=8)

    d.text((45, 255), f"Community: {community}", fill=(180, 20, 20), font=_get_font(16, bold=True))

    _draw_stamp(d, 420, 280, "ZONAL DEPUTY\nTAHSILDAR", "AUTHENTICATED")
    _draw_watermark(d, w, h)
    img.save(out_path)


def generate_transfer_cert(out_path: Path, student_name: str, dob: str, adm_no: str, school_name: str):
    w, h = 640, 440
    img = Image.new("RGB", (w, h), (255, 255, 252))
    d = ImageDraw.Draw(img)

    d.rectangle([15, 15, w - 15, h - 15], outline=(20, 50, 100), width=2)
    d.text((120, 30), school_name, fill=(20, 50, 100), font=_get_font(16, bold=True))
    d.text((220, 58), "TRANSFER CERTIFICATE", fill=(160, 30, 30), font=_get_font(14, bold=True))

    d.text((45, 95), f"Admission No: {adm_no}", fill=(30, 30, 30), font=_get_font(13, bold=True))
    d.text((420, 95), "T.C. No: TC/2026/0412", fill=(30, 30, 30), font=_get_font(13))

    d.text((45, 140), f"Name of the Pupil: {student_name}", fill=(20, 20, 20), font=_get_font(15, bold=True))
    d.text((45, 175), f"Date of Birth: {dob}", fill=(30, 30, 30), font=_get_font(14))
    d.text((45, 210), "Class from which leaving: Standard XII (Higher Secondary)", fill=(30, 30, 30), font=_get_font(13))
    d.text((45, 245), "Date of pupil's relieving: 24/04/2026", fill=(30, 30, 30), font=_get_font(13))
    d.text((45, 280), "General Conduct and Character: Good", fill=(30, 30, 30), font=_get_font(13))

    _draw_stamp(d, 420, 310, "HEADMASTER\nGOVT HR SEC", "INSTITUTION SEAL")
    _draw_watermark(d, w, h)
    img.save(out_path)


def generate_death_cert(out_path: Path, reg_no: str, deceased_name: str, dod: str):
    w, h = 640, 400
    img = Image.new("RGB", (w, h), (255, 255, 255))
    d = ImageDraw.Draw(img)

    d.rectangle([15, 15, w - 15, h - 15], outline=(60, 60, 60), width=2)
    d.text((170, 35), "GOVERNMENT OF TAMIL NADU", fill=(40, 40, 40), font=_get_font(17, bold=True))
    d.text((220, 62), "DEPARTMENT OF PUBLIC HEALTH", fill=(70, 70, 70), font=_get_font(13))
    d.text((250, 88), "DEATH CERTIFICATE", fill=(180, 20, 20), font=_get_font(16, bold=True))

    d.text((45, 130), f"Registration No: {reg_no}", fill=(20, 20, 20), font=_get_font(13, bold=True))
    d.text((45, 170), f"Name of the Deceased: {deceased_name}", fill=(20, 20, 20), font=_get_font(15, bold=True))
    d.text((45, 205), f"Date of Death: {dod}", fill=(30, 30, 30), font=_get_font(14))
    d.text((45, 240), "Place of Death: Government Hospital, Tiruvallur", fill=(40, 40, 40), font=_get_font(13))

    _draw_stamp(d, 420, 280, "REGISTRAR OF\nBIRTHS & DEATHS", "CIVIL SEAL")
    _draw_watermark(d, w, h)
    img.save(out_path)


def generate_disability_cert(out_path: Path, udid_no: str, name: str, dis_type: str, pct: int):
    w, h = 640, 400
    img = Image.new("RGB", (w, h), (255, 255, 255))
    d = ImageDraw.Draw(img)

    d.rectangle([15, 15, w - 15, h - 15], outline=(30, 70, 120), width=2)
    d.text((150, 35), "MEDICAL BOARD - DISABILITY CERTIFICATE", fill=(30, 70, 120), font=_get_font(16, bold=True))
    d.text((220, 62), "GOVERNMENT OF TAMIL NADU", fill=(70, 70, 70), font=_get_font(13))

    d.text((45, 110), f"UDID / Card No: {udid_no}", fill=(20, 20, 20), font=_get_font(13, bold=True))
    d.text((45, 150), f"Name of the Person: {name}", fill=(20, 20, 20), font=_get_font(15, bold=True))
    d.text((45, 185), f"Type of Disability: {dis_type}", fill=(30, 30, 30), font=_get_font(14))
    d.text((45, 220), f"Extent of Physical Impairment: {pct}% (Benchmark Disability)", fill=(180, 20, 20), font=_get_font(15, bold=True))

    _draw_stamp(d, 420, 280, "DISTRICT MEDICAL\nBOARD TN", "OFFICIAL SEAL")
    _draw_watermark(d, w, h)
    img.save(out_path)


def generate_marksheet_image(out_path: Path, name: str, reg_no: str, dob: str, marks: Dict[str, int]):
    w, h = 680, 560
    img = Image.new("RGB", (w, h), (255, 255, 255))
    d = ImageDraw.Draw(img)

    d.rectangle([15, 15, w - 15, h - 15], outline=(20, 50, 110), width=3)
    d.text((120, 35), "GOVERNMENT OF TAMIL NADU", fill=(20, 50, 110), font=_get_font(18, bold=True))
    d.text((90, 62), "DIRECTORATE OF GOVERNMENT EXAMINATIONS, CHENNAI", fill=(60, 60, 60), font=_get_font(13))
    d.text((170, 88), "HIGHER SECONDARY EXAMINATION (CLASS 12)", fill=(160, 30, 30), font=_get_font(14, bold=True))

    d.text((45, 125), f"Register No: {reg_no}", fill=(20, 20, 20), font=_get_font(14, bold=True))
    d.text((360, 125), f"Date of Birth: {dob}", fill=(20, 20, 20), font=_get_font(14, bold=True))
    d.text((45, 155), f"Name of Candidate: {name}", fill=(20, 20, 20), font=_get_font(15, bold=True))

    # Subject Table
    y = 195
    d.rectangle([45, y, w - 45, y + 28], fill=(230, 240, 255), outline=(120, 120, 120))
    d.text((60, y + 6), "SUBJECT", fill=(20, 20, 20), font=_get_font(12, bold=True))
    d.text((320, y + 6), "MAX MARKS", fill=(20, 20, 20), font=_get_font(12, bold=True))
    d.text((460, y + 6), "MARKS OBTAINED", fill=(20, 20, 20), font=_get_font(12, bold=True))

    total = 0
    for sub, mk in marks.items():
        y += 28
        d.rectangle([45, y, w - 45, y + 28], outline=(180, 180, 180))
        d.text((60, y + 6), sub, fill=(30, 30, 30), font=_get_font(13))
        d.text((350, y + 6), "100", fill=(50, 50, 50), font=_get_font(13))
        d.text((500, y + 6), str(mk), fill=(10, 10, 10), font=_get_font(14, bold=True))
        total += mk

    y += 28
    d.rectangle([45, y, w - 45, y + 30], fill=(245, 245, 245), outline=(100, 100, 100))
    d.text((60, y + 7), "TOTAL MARKS", fill=(20, 20, 20), font=_get_font(13, bold=True))
    d.text((500, y + 7), str(total), fill=(160, 20, 20), font=_get_font(15, bold=True))

    d.text((45, y + 42), "RESULT: PASS", fill=(20, 120, 30), font=_get_font(14, bold=True))

    _draw_stamp(d, 460, y + 40, "DGE TAMIL NADU\nSECRETARY", "GOVT EMBOSS")
    _draw_watermark(d, w, h)
    img.save(out_path)


def generate_portrait_photo(out_path: Path, gender: str = "Female"):
    """Generates standard passport-style portrait photo with face-like geometry."""
    w, h = 360, 480
    img = Image.new("RGB", (w, h), (230, 240, 250))
    d = ImageDraw.Draw(img)

    # Torso/Shirt
    shirt_color = (40, 80, 150) if gender == "Male" else (160, 40, 70)
    d.ellipse([60, 310, 300, 560], fill=shirt_color)

    # Head & Neck
    skin = (235, 195, 165)
    d.rectangle([155, 260, 205, 330], fill=skin)
    d.ellipse([110, 110, 250, 280], fill=skin)

    # Hair
    hair_color = (30, 25, 25)
    if gender == "Female":
        d.ellipse([100, 85, 260, 220], fill=hair_color)
        d.ellipse([115, 115, 245, 275], fill=skin)
    else:
        d.ellipse([105, 80, 255, 180], fill=hair_color)

    # Eyes & Eyebrows
    d.ellipse([140, 175, 160, 190], fill=(255, 255, 255))
    d.ellipse([147, 178, 155, 187], fill=(40, 30, 30))
    d.ellipse([200, 175, 220, 190], fill=(255, 255, 255))
    d.ellipse([207, 178, 215, 187], fill=(40, 30, 30))

    # Smile
    d.arc([160, 220, 200, 245], start=0, end=180, fill=(160, 60, 60), width=2)

    img.save(out_path, "JPEG", quality=92)


def generate_all_ngo_dossiers():
    """Generates 6 distinct Maatram Foundation test dossiers."""
    applications = [
        # Case 1: Bhavani M - Deserving Rural Daily Wage Family (Clean Match, Priority Scholarship)
        {
            "id": "APP-MTM-001",
            "name": "Bhavani M",
            "dob": "15/09/2007",
            "gender": "Female",
            "father_name": "Murugesan P",
            "aadhaar_no": "8472 9104 3821",
            "income": 42000,
            "income_words": "Forty Two Thousand",
            "card_no": "33/W/0491823",
            "card_type": "AAY",
            "community": "MBC",
            "subcaste": "Vanniyar",
            "parent_status": "Both Parents Alive (Agricultural Coolie)",
            "school": "GOVERNMENT HIGHER SECONDARY SCHOOL, TIRUVALLUR",
            "marks": {"Tamil": 88, "English": 84, "Physics": 86, "Chemistry": 82, "Mathematics": 90, "Biology": 92},
            "has_death_cert": False,
            "has_disability": False,
            "scenario": "Priority Clean Match (AAY Card, Rural Daily Wage, High Academic Merit)",
        },
        # Case 2: Murugan S - Deserving Single Mother Household (Orphan/Father Deceased, Priority)
        {
            "id": "APP-MTM-002",
            "name": "Murugan S",
            "dob": "22/11/2006",
            "gender": "Male",
            "father_name": "Sundaram K",
            "aadhaar_no": "7391 8402 1954",
            "income": 54000,
            "income_words": "Fifty Four Thousand",
            "card_no": "12/G/0819234",
            "card_type": "PHH",
            "community": "SC",
            "subcaste": "Adi Dravidar",
            "parent_status": "Single Mother (Father Deceased)",
            "school": "ARIGNAR ANNA GOVT BOYS HR SEC SCHOOL, VELLORE",
            "marks": {"Tamil": 78, "English": 80, "Physics": 82, "Chemistry": 79, "Mathematics": 85, "Computer Science": 91},
            "has_death_cert": True,
            "death_dod": "14/06/2021",
            "death_reg": "D-2021/08/0412",
            "has_disability": False,
            "scenario": "Orphan / Single Mother Verified (Authentic Death Certificate & Low Income)",
        },
        # Case 3: Dinesh K - Hardship Contradiction (Claimed Father Deceased but Income Cert shows Father active earner)
        {
            "id": "APP-MTM-003",
            "name": "Dinesh K",
            "dob": "10/05/2006",
            "gender": "Male",
            "father_name": "Kumaravel M",
            "aadhaar_no": "9182 7364 5501",
            "income": 280000,
            "income_words": "Two Lakhs Eighty Thousand",
            "card_no": "24/H/0192847",
            "card_type": "NPHH",
            "community": "BC",
            "subcaste": "Yadava",
            "parent_status": "Father Deceased (Claimed Fee Waiver)",
            "school": "ST. JOSEPH HIGHER SECONDARY SCHOOL, CHENNAI",
            "marks": {"Tamil": 65, "English": 70, "Physics": 68, "Chemistry": 72, "Mathematics": 66, "Computer Science": 75},
            "has_death_cert": False,
            "has_disability": False,
            "scenario": "Severe Conflict: Claimed Single Parent, but Income Cert shows living earner earning Rs 2.8L",
        },
        # Case 4: Deepika R - Minor Phone Photo Variation (Name initial ordering, genuine student)
        {
            "id": "APP-MTM-004",
            "name": "Deepika R",
            "dob": "18/03/2007",
            "gender": "Female",
            "father_name": "Rajan C",
            "aadhaar_no": "6201 9482 1133",
            "income": 60000,
            "income_words": "Sixty Thousand",
            "card_no": "33/A/0928371",
            "card_type": "PHH",
            "community": "MBC",
            "subcaste": "Ambalakarar",
            "parent_status": "Both Parents Alive (Weaver Household)",
            "school": "MUNICIPAL GIRLS HIGHER SECONDARY SCHOOL, SALEM",
            "marks": {"Tamil": 92, "English": 88, "Physics": 85, "Chemistry": 86, "Mathematics": 89, "Biology": 90},
            "has_death_cert": False,
            "has_disability": False,
            "scenario": "Name Variant across documents (R. Deepika vs Deepika Rajan) - Detective Match",
        },
        # Case 5: Anandhi P - Special Reservation Candidate (Locomotor Disability, Verified)
        {
            "id": "APP-MTM-005",
            "name": "Anandhi P",
            "dob": "04/09/2006",
            "gender": "Female",
            "father_name": "Perumal S",
            "aadhaar_no": "5192 8374 9912",
            "income": 48000,
            "income_words": "Forty Eight Thousand",
            "card_no": "19/K/0394821",
            "card_type": "AAY",
            "community": "SC",
            "subcaste": "Arunthathiyar",
            "parent_status": "Both Parents Alive (Disabled Father)",
            "school": "GOVERNMENT MODEL HIGHER SECONDARY SCHOOL, MADURAI",
            "marks": {"Tamil": 90, "English": 85, "Physics": 80, "Chemistry": 82, "Mathematics": 88, "Biology": 85},
            "has_death_cert": False,
            "has_disability": True,
            "disability_type": "Locomotor Disability",
            "disability_pct": 65,
            "scenario": "Special Disability Reservation (65% Benchmark Disability, AAY Card)",
        },
        # Case 6: Ganesh V - Incomplete & Ineligible (Missing TC, Income above ceiling)
        {
            "id": "APP-MTM-006",
            "name": "Ganesh V",
            "dob": "14/01/2006",
            "gender": "Male",
            "father_name": "Venkatesan R",
            "aadhaar_no": "4491 8273 0192",
            "income": 220000,
            "income_words": "Two Lakhs Twenty Thousand",
            "card_no": "04/L/0987123",
            "card_type": "NPHH",
            "community": "OC",
            "subcaste": "General",
            "parent_status": "Both Parents Alive",
            "school": "SRI RAMAKRISHNA HIGHER SECONDARY SCHOOL, COIMBATORE",
            "marks": {"Tamil": 70, "English": 68, "Physics": 72, "Chemistry": 71, "Mathematics": 65, "Computer Science": 74},
            "has_death_cert": False,
            "has_disability": False,
            "missing_tc": True,
            "scenario": "Income exceeds NGO ceiling (Rs 2.2L), Missing Transfer Certificate",
        },
    ]

    records = []

    for app in applications:
        app_id = app["id"]
        app_dir = OUTPUT_DIR / app_id
        app_dir.mkdir(parents=True, exist_ok=True)

        name = app["name"]
        dob = app["dob"]
        gender = app["gender"]
        father = app["father_name"]

        # 1. Marksheet
        ms_path = app_dir / "marksheet.png"
        generate_marksheet_image(ms_path, name, f"REG-{app_id[-3:]}89", dob, app["marks"])

        # 2. Photo
        ph_path = app_dir / "photo.jpg"
        generate_portrait_photo(ph_path, gender)

        # 3. Aadhaar
        aad_path = app_dir / "aadhaar.png"
        generate_aadhaar_card(aad_path, name, dob, gender, app["aadhaar_no"], father)

        # 4. Income Certificate
        inc_path = app_dir / "income_certificate.png"
        generate_income_certificate(
            inc_path,
            f"TN-REV/{app_id[-3:]}921",
            name,
            father,
            app["income"],
            app["income_words"],
        )

        # 5. Ration Card
        rat_path = app_dir / "ration_card.png"
        members = [father, f"Tmt. {father.split()[0]} (Mother)", name, "Sibling"]
        generate_ration_card(rat_path, app["card_no"], app["card_type"], father, members)

        # 6. Community Certificate
        comm_path = app_dir / "community_certificate.png"
        generate_community_cert(comm_path, f"COMM-{app_id[-3:]}41", name, father, app["community"], app["subcaste"])

        # 7. Transfer Certificate (unless intentionally omitted)
        tc_path = None
        if not app.get("missing_tc", False):
            tc_path = app_dir / "transfer_certificate.png"
            generate_transfer_cert(tc_path, name, dob, f"ADM-{app_id[-3:]}12", app["school"])

        # 8. Death Certificate (if applicable)
        death_path = None
        if app.get("has_death_cert", False):
            death_path = app_dir / "death_certificate.png"
            generate_death_cert(death_path, app["death_reg"], father, app["death_dod"])

        # 9. Disability Certificate (if applicable)
        dis_path = None
        if app.get("has_disability", False):
            dis_path = app_dir / "disability_certificate.png"
            generate_disability_cert(dis_path, f"TN-DIS-{app_id[-3:]}99", name, app["disability_type"], app["disability_pct"])

        # Save metadata json
        meta = {
            "application_id": app_id,
            "name": name,
            "dob": dob,
            "gender": gender,
            "father_name": father,
            "annual_income": app["income"],
            "parent_status": app["parent_status"],
            "community": app["community"],
            "has_disability": app.get("has_disability", False),
            "scenario": app["scenario"],
            "subject_marks": app["marks"],
            "marksheet_file": str(ms_path.relative_to(BASE_DIR)),
            "photo_file": str(ph_path.relative_to(BASE_DIR)),
            "aadhaar_file": str(aad_path.relative_to(BASE_DIR)),
            "income_file": str(inc_path.relative_to(BASE_DIR)),
            "ration_file": str(rat_path.relative_to(BASE_DIR)),
            "community_file": str(comm_path.relative_to(BASE_DIR)),
            "tc_file": str(tc_path.relative_to(BASE_DIR)) if tc_path else None,
            "death_file": str(death_path.relative_to(BASE_DIR)) if death_path else None,
            "disability_file": str(dis_path.relative_to(BASE_DIR)) if dis_path else None,
        }
        with open(app_dir / "dossier_meta.json", "w", encoding="utf-8") as f:
            json.dump(meta, f, indent=2)

        records.append({
            "application_id": app_id,
            "candidate_name": name,
            "parent_status": app["parent_status"],
            "annual_income": app["income"],
            "community": app["community"],
            "scenario": app["scenario"],
            "meta_json_path": str((app_dir / "dossier_meta.json").relative_to(BASE_DIR)),
        })

    # Write summary CSV
    with open(INDEX_CSV, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["application_id", "candidate_name", "parent_status", "annual_income", "community", "scenario", "meta_json_path"])
        writer.writeheader()
        writer.writerows(records)

    print(f"Successfully generated {len(applications)} complete NGO dossiers in {OUTPUT_DIR}")


if __name__ == "__main__":
    generate_all_ngo_dossiers()
