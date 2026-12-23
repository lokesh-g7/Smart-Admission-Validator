# MH26-01 · Maatram Foundation · Admission Document Verification Desk
> **Maatram Foundation · Software Track · Internal Verification Desk**  
> *Deterministic, 100% Classical Computer Vision & OCR — Zero Generative AI / LLMs*

---

## 📌 Executive Summary

**Maatram Foundation · Admission Document Verification Desk** is a classical, zero-GenAI document verification and cross-corroboration system built for NGO admission officers. It evaluates full student scholarship dossiers in a structured **3-Step Desk** workflow:

1. **Step 1 — Intake Dossier**: Accepts applicant details (plus **New Student** auto-incremented roll IDs like `APP-MTM-007`) and the complete admission document bundle (10 upload slots):
   1. **Class 10 / 12 Mark Sheet** (`png`, `jpg`, `jpeg`, `pdf`, `docx`, `doc`, `txt`) — validates all extracted subject marks against the **Maatram ≥ 50% norm** (including TN HSC Theory + Practical + Internal + Total tables, CBSE marks/grades, and Anna University GPA/arrears).
   2. **Passport-Size Photo** (`png`, `jpg`, `jpeg`) — validates format, dimensions, aspect ratio, exposure, sharpness, and face centering.
   3. **Aadhaar Card** (`png`, `jpg`, `jpeg`, `pdf`) — decodes QR & OCR, normalizes Date of Birth across formats (`DD/MM/YYYY`, `DD-MM-YYYY`, `12th June 2007`, `YOB`), and runs **age-tolerant Aadhaar-vs-Passport face comparison**.
   4. **Income Certificate** (`png`, `jpg`, `jpeg`, `pdf`) — extracts income in figures and words with native PDF text first, then upscaled multi-pass OCR for low-resolution images; compares **manually entered annual income vs. certificate income** and checks the **Maatram ₹1,20,000/year ceiling**.
   5. **Ration / Smart Card** (`png`, `jpg`, `jpeg`, `pdf`) — identifies `AAY` (Antyodaya), `PHH`, or `NPHH` household priority.
   6. **Community Certificate** (`png`, `jpg`, `jpeg`, `pdf`) — extracts category (`MBC`, `BC`, `BCM`, `OBC`, `SC`, `SCA`, `ST`, `OC`) and certificate details.
   7. **Transfer Certificate (TC)** (`png`, `jpg`, `jpeg`, `pdf`) — supports both Tamil Nadu and **Migrant / Other-State TCs**.
   8. **Death Certificate** (`png`, `jpg`, `jpeg`, `pdf`, optional) — supports orphan / single-parent hardship verification.
   9. **Disability Certificate** (`png`, `jpg`, `jpeg`, `pdf`, optional) — verifies the ≥ 40% benchmark disability threshold when provided.
   10. **Applicant Statement — Financial & Family Condition** (`pdf`, `docx`, `txt`, **optional**) — extracts the applicant's written statement and matches scholarship keywords as a **positive-only** scholarship consideration. It never lowers trust score, never adds conflicts, and never rejects a candidate.
2. **Step 2 — Cross-Verification Matrix**: Renders a clean, responsive 5-column comparison table (`Subject / Field`, `Entered / Claimed`, `Uploaded Proof`, `Details`, `Verdict`) with plain-sentence conflict and hardship summaries. Uploaded files always take precedence over pre-loaded sample files.
3. **Step 3 — Maatram Trustworthiness Index & Officer Actions**: Displays a consistent Trustworthiness Score (`0–100%`), Risk Tier (`LOW`, `MEDIUM`, `HIGH`), **Community Category** badge, **Maatram Admission Checklist** (`Marks ≥ 50%`, `Photo Integrity`, `DOB Clearance`, `Income & QR Norm`), **Scholarship Consideration** card, passport photo checks, and officer actions (**Approve for Scholarship**, **Schedule Home Visit**, **Request Re-upload**, **Reject Application**).
4. **Verification Queue & Audit Trail**: Logs all decisions in SQLite (`data/review_queue.db`), supports filtering/searching and record deletion, and automatically removes **Approved** or **Rejected** students from the left sidebar queue.
5. **Maatram Admission Analytics**: Displays intake KPIs (total applications, economically eligible, single-parent/orphan) with income distribution and community representation charts.
6. **Verification Rules & Policy**: Documents the detective verification methodology and Maatram threshold norms directly in the app.

---

## 🏛️ Architecture Pipeline

```mermaid
flowchart TD
    subgraph Input["1. Applicant Inputs (10 Upload Slots)"]
        A1["Mark Sheet\n(PNG/JPG/PDF/DOCX/DOC/TXT)"]
        A2["Profile Photo\n(JPEG/PNG)"]
        A3["Supporting Certificates\nAadhaar, Income, Ration,\nCommunity, TC, Death, Disability"]
        A4["Optional Applicant Statement\n(PDF / DOCX / TXT)"]
        A5["Typed Applicant Form Data\n(Name / DOB / Income / Community)"]
    end

    subgraph MarkPipeline["2. Mark Sheet Validation Pipeline"]
        B1["Native PDF Text Layer\n(PyMuPDF, layout-aware rows)"]
        B2["Image / Scanned PDF Path\n(Deskew, Denoise, Otsu / Adaptive, Upscale)"]
        B3["Tesseract OCR Engine\n(PSM 6 & 4)"]
        B4["Format Auto-Detection\n(TN Board / CBSE / Anna University)"]
        B5["Board Parsers\n(Tables, Subjects, Totals, Grades, GPA)"]
        B6["Data Consistency Engine\n(Figures vs Words, Totals, Arrears)"]
        B7["Deterministic Comparator\n(RapidFuzz + Digit Normalization)"]
    end

    subgraph DocPipeline["3. Document Parsers"]
        C1["Aadhaar QR & OCR\n(DOB / Name / Number)"]
        C2["Income Certificate\n(Text Layer -> Upscaled OCR)"]
        C3["Ration / Community / TC /\nDeath / Disability Parsers"]
        C4["Applicant Statement Parser\n(All-page PDF Text -> OCR fallback,\nDOCX/TXT + Keyword Library)"]
    end

    subgraph PhotoPipeline["4. Photo Quality Engine"]
        P1["Magic Bytes, EXIF, Dimensions,\n3:4 Aspect Ratio, Brightness,\nContrast, Exposure, Sharpness"]
        P2["Haar Cascade Face Detector\n(Count & Centering)"]
        P3["Aadhaar vs Passport\nFace Comparison"]
    end

    subgraph Decision["5. Trust Engine & Output"]
        D1["Cross-Document Corroboration\n(Identity, DOB, Income, Hardship)"]
        D2["Conflict Penalties -> Trust Score\nDerived Risk Tier (LOW/MEDIUM/HIGH)"]
        D3["Positive-Only Scholarship Signal\n(Never alters trust or eligibility)"]
        D4["3-Step Verification Desk\n+ Queue / Analytics / Rules Tabs"]
    end

    A1 --> B1 --> B6
    A1 --> B2 --> B3 --> B4 --> B5 --> B6 --> B7
    A2 --> P1 --> P2 --> P3
    A3 --> C1
    A3 --> C2
    A3 --> C3
    A4 --> C4
    A5 --> B7
    B7 --> D1
    P3 --> D1
    C1 --> D1
    C2 --> D1
    C3 --> D1
    C4 --> D3
    D1 --> D2 --> D3 --> D4
```

---

## 📋 Supported Formats & Extraction

| Format / Document | Detection / Extraction Strategy | Consistency / Output |
|---|---|---|
| **Tamil Nadu State Board**<br>*(SSLC Class 10 & HSC Class 12)* | Native PDF text layer with spatial row grouping first; OCR fallback for images/scanned PDFs. Parses TN HSC subject table rows, register number, name, DOB, theory/practical/internal/total marks, and combined 11th+12th sheets. | Sum of marks = printed total; figures vs words check; marks in 0..100; subject minimum ≥ 50%. |
| **CBSE**<br>*(Class 10 & Class 12)* | Subject code, title, marks in figures & words, positional grades (`A1..E2`). Native text layer or OCR. | Figures vs words; candidate number filtering; grade confusion mapping. |
| **Anna University**<br>*(Semester Grade Sheet)* | Course codes (e.g., `MA3354`, `CS3351`), credits, letter grades (`O`, `A+`, `A`, `B+`, `B`, `C`, `U`, `RA`). | GPA recomputation from credits × grade points; arrear detection (`U`/`RA`). |
| **Aadhaar Card** | QR decoding + OCR / native PDF text; name and DOB normalization; face comparison with passport photo. | Identity corroboration and age-tolerant photo similarity. |
| **Income Certificate** | Native PDF text layer first; OCR upscaling and multi-pass preprocessing for small images; Indian-number-word parsing and `Rs. .../annum` patterns. | Manual income vs. certificate income; Maatram ₹1,20,000/year ceiling check. |
| **Ration / Community / Transfer / Death / Disability Certificates** | Native PDF text layer + image/PDF OCR fallback; certificate number, category, relationship and benchmark fields. | Ration priority (`AAY`/`PHH`/`NPHH`), community category, TC / death / ≥ 40% disability verification. |
| **Applicant Statement** | All-page PDF native text layer with OCR fallback for image-only PDFs; DOCX (OOXML) and TXT extraction; normalized keyword matching. | Positive-only scholarship keyword categories (never a conflict or penalty). |
| **Documents I/O** | Shared helpers load images/PDFs (PyMuPDF, no Poppler), extract PDF layout rows, DOCX/TXT/legacy DOC text, and detect usable native text before OCR. | Prevents wasted OCR on text-based PDFs and gives accurate table extraction. |

---

## 🛡️ Hard Constraints & Zero-GenAI Guarantee

> **CRITICAL COMPLIANCE NOTICE**:  
> This system uses **strictly classical computer vision and deterministic rule engines**.  
> **NO Generative AI, LLMs, or Cloud AI APIs are used anywhere in the core validation pipeline.**

- **OCR**: Pytesseract (Tesseract v5 engine) with Line/Word bbox tokenization and OCR upscaling for low-resolution documents
- **PDF Extraction**: PyMuPDF (`fitz`) — 100% self-contained, **zero Poppler dependency**; native text layer is preferred before OCR
- **DOCX / TXT**: Built-in OOXML XML parsing and encoding-aware text extraction (no external office suite)
- **Computer Vision**: OpenCV (`cv2`) & Pillow (`PIL`)
- **Fuzzy Matching**: RapidFuzz string metric tokenization
- **Face Detection**: OpenCV Haar Feature-based Cascade (`haarcascade_frontalface_default.xml`)
- **PDF Generation**: fpdf2 with pure programmatic styling and table layout
- **Storage**: SQLite via `review_queue.py`

---

## ⚖️ Trust Score & Risk Tier Logic

The trust engine (`validators/trust_engine.py`) starts from a base score of **100** and applies an explicit penalty for every detected conflict, so a dossier can never display `100%` trust alongside an unresolved conflict.

| Conflict severity | Examples | Penalty |
|---|---|---|
| **Critical** | Claimed hardship contradiction (e.g., deceased parent shown as active earner), income ceiling exceeded | −35 |
| **Identity / Eligibility / Missing proof** | Name/DOB/community/income mismatch, marks consistency errors or below-50% subjects, missing required certificate for a claimed hardship | −20 |
| **Minor advisory** | Profile-photo quality/centering issue, unreadable/low-resolution photo | −10 |
| **Unclassified fallback** | Any other conflict | −20 |

Score is clamped to `5..100`. Risk tier is derived consistently from score plus critical overrides:

| Risk Tier | Condition |
|---|---|
| **LOW** | Score **≥ 85** with no critical contradiction / affluent-income override |
| **MEDIUM** | Score **60–84.9** |
| **HIGH** | Critical contradiction, annual income **> ₹2,50,000**, or score **< 60** |

Recommended actions follow the tier and conflict type: **Approve for Scholarship**, **Schedule Home Investigation & Clarify with Student**, **Request Document Re-upload**, or **Reject or Require Comprehensive In-Person Audit**. Minor photo advisories keep the dossier in **LOW** risk with a small score deduction, keeping the trust percentage and risk tier consistent.

---

## 🎓 Applicant Statement — Positive-Only Scholarship Consideration

The 10th upload slot accepts an optional **Applicant Statement — Financial & Family Condition** in `pdf`, `docx`, or `txt`.

- **Extraction**: Native text layer across all PDF pages first; image-only PDFs fall back to OCR. DOCX paragraphs and TXT text are read directly. Uploaded statements are used from the actual uploaded bytes, never from sample data.
- **Matching**: Keyword matching is case-insensitive and tolerant of punctuation, hyphen/slash/whitespace variants, and percentage phrasing (`75%`, `75%+`, `75% or above`, etc.).
- **Categories**: `Family Status`, `Gender`, `Education`, `Financial`, `Academics`, `Attitude`, `Ambition`, `Flexibility`, `Social`, `Potential`, and `Other Scholarship Indicators` (leadership, community service, extracurriculars, innovation, communication, social responsibility, etc.).
- **Coverage**: Includes all provided scholarship keywords plus synonyms/variants and additional indicators (e.g., orphan, single parent, girl student, first-generation learner/college student/graduate, economically backward, low family income, daily-wage/unemployed parent, 75%+/85%+, academic excellence, self-motivated, positive attitude, determination, learning potential, career aspiration, family upliftment, willingness/flexibility to relocate anywhere in Tamil Nadu, underprivileged background, government/aided school, willingness to change, does not give excuses).
- **Extensible library**: Add new keywords/rules at runtime with `register_keyword_rule(category, label, phrases)` in `validators/documents/applicant_statement.py`.
- **Positive-only guarantee**: The statement is never appended to `conflicts_detected`, never lowers `trust_score`, never changes `risk_tier`, and never changes `recommended_action`. Missing, unreadable, or zero-keyword statements are neutral and never cause rejection.
- **Scholarship signal in the UI**:
  - When trust is **> 80%** and risk tier is **LOW** (no overriding findings), matched evidence is promoted strongly: `Strong`/`Moderate` keyword bands show **High** consideration; `Limited` shows **Moderate**.
  - When trust is **≤ 80%** or findings exist, matches are shown as **Context Only** (informational) and do not override verification issues.
  - The **Result & Verification Output** column displays matched categories and exact keyword terms in a **Scholarship Consideration (Optional Applicant Statement)** card with a positive-only disclaimer.
  - When matches exist, a positive **Applicant Statement (Scholarship Context)** row is also shown in the comparison matrix.

---

## 🖥️ Responsive 3-Step Desk Layout

The Admission Verification tab uses a responsive three-column layout with proportions `[3, 6.2, 3.2]`: Intake Dossier, Core Feature comparison matrix (widest), and Result & Verification Output.

- Columns use `min-width: 0` so opening the sidebar never causes columns to overlap or clip.
- The evidence table is contained in a horizontal-scroll wrapper with `table-layout: fixed`, wrapping cells, explicit surface colors for readability in light/dark themes, and a dedicated **Verdict** column (`16%` width) whose status badges never wrap or shrink into clipped text.
- The trustworthiness banner uses responsive font sizing and safe text wrapping.

---

## 🚀 Quick Start (Windows 10/11 PowerShell)

### Automated Setup
Clone or navigate to the directory and run:
```powershell
# 1. Automated Virtual Environment & Dependency Installation
.\setup.ps1

# 2. Launch the Streamlit Interactive Application
.\run.ps1
```

### Manual Commands
```powershell
# Create virtual environment
python -m venv .venv
.\.venv\Scripts\Activate.ps1

# Install dependencies
pip install -r requirements.txt

# Generate synthetic marksheets/photos benchmark data
python data_gen/generate.py

# Generate synthetic NGO admission dossiers
python data_gen/generate_ngo_dossiers.py

# Run test suite
python -m pytest tests/ -q

# Run evaluation benchmark
python evaluate.py

# Launch Streamlit app
streamlit run app.py
```

---

### Deploy to Streamlit Community Cloud

This project is a Streamlit app; deploy it with Streamlit Community Cloud rather than a Python serverless host such as Vercel.

1. Push the repository to GitHub.
2. In [Streamlit Community Cloud](https://share.streamlit.io/), choose **Create app** and connect the GitHub repository.
3. Select the `main` branch and set the app file path to `app.py` (repository root), then deploy.

Cloud installs Python dependencies from `requirements.txt` and system packages from `packages.txt`. The latter installs Tesseract OCR for mark-sheet and certificate validation.

## 🔍 Tesseract OCR Auto-Detection Hierarchy

On Windows, the application auto-detects Tesseract in this strict order:
1. `TESSERACT_CMD` environment variable
2. `shutil.which("tesseract")` (system `PATH`)
3. `C:\Program Files\Tesseract-OCR\tesseract.exe`
4. `C:\Program Files (x86)\Tesseract-OCR\tesseract.exe`
5. Fallback path configured in `config.yaml`

If Tesseract is not found, the app displays a clear guidance banner while continuing to support photo validation, manual review, and analytics.

---

## 🖥️ Streamlit Tab Application Guide

The app exposes 4 top-level tabs:

| Tab | Feature | Description |
|---|---|---|
| **🔍 Admission Verification (3-Step Desk)** | Single Dossier Cross-Verification | Select a synthetic dossier or create a New Student, upload actual documents across 10 slots (including the optional Applicant Statement), run **Verify Admission Dossier**, and review the 5-column evidence matrix, trust score/risk tier, checklist, scholarship consideration card, photo checks, and officer decision actions. Decisions are written to the audit queue. |
| **📋 Verification Queue & Audit Trail** | SQLite Exception Triage | Filter logged records by status (`Pending`, `Approved for Scholarship`, `Home Investigation Scheduled`, `Re-upload Requested`, `Rejected`), priority, or search by candidate/ID. View officer comments/timestamps and delete records (available only in this tab). |
| **📊 Maatram Admission Analytics** | Intake Analytics Dashboard | KPI cards for total applications, income-eligible applicants, and single-parent/orphan applicants, plus Plotly income histogram (with ₹1.2L limit line) and community representation pie chart. |
| **⚙️ Verification Rules & Policy** | Policy Reference | Explains the detective verification methodology, hardship proof rules, income ceiling, disability threshold, and decision hierarchy. |

---

## 🧪 Test Suite

The test suite currently contains **57 tests** across the following files:

```powershell
python -m pytest tests/ -q
```

- `tests/test_comparator.py`: Digit confusion normalization, grade normalization, words-to-number parsing, numeric/grade/identity comparison.
- `tests/test_detector.py`: Format detection scoring for TN Board, CBSE, Anna Univ, and manual overrides.
- `tests/test_parsers.py`: Board-specific table parsing and subject alias mapping.
- `tests/test_anna_univ_gpa.py`: Deterministic GPA calculation, arrear flagging, course code normalization.
- `tests/test_photo.py`: Magic bytes, dimension check, aspect ratio, blur detection, face centering.
- `tests/test_security.py`: Input safety and parser robustness checks.
- `tests/test_e2e.py`: Complete pipeline integration across TN Board, CBSE, and Anna University with PDF report generation and SQLite review queue.
- `tests/test_trust_engine.py`: Cross-document trust engine checks, income/marks/identity conflicts, and risk logic.
- `tests/test_uploaded_document_regressions.py`: Regression tests for real uploaded PDF/image documents, native PDF text extraction, TN Board table-row parsing, community certificate parsing, and upscaled income OCR.
- `tests/test_applicant_statement.py`: Applicant statement extraction (TXT/DOCX/PDF, multi-page PDF), keyword categories/extensibility, positive-only trust/risk invariance, scholarship signal behaviour, photo-conflict score consistency, and `APP-MTM-001` LOW-risk consistency.

> The full suite takes roughly 1–2 minutes on a typical machine because several regression tests exercise OCR on real image/PDF documents.

---

## 📁 Repository Structure

```text
MTM- Smart Admission Document Validation/
├── config.yaml                         # Validation thresholds, board profiles, aliases, weights
├── rules.py                            # Singleton configuration manager and accessors
├── reporting.py                        # Table generation, JSON/CSV export, styled PDF via fpdf2
├── review_queue.py                     # SQLite exception triage queue with audit trail
├── evaluate.py                         # Benchmark runner across synthetic ground truth
├── app.py                              # Streamlit verification desk (4 tabs, responsive 3-column layout)
├── setup.ps1                           # Automated Windows PowerShell environment installer
├── run.ps1                             # Automated Streamlit launcher
├── requirements.txt                    # Python package dependencies
├── packages.txt                        # System packages (Tesseract OCR + OpenCV libs for cloud deploy)
├── README.md                           # Project documentation
├── .streamlit/
│   └── config.toml                     # Streamlit server/theme configuration
├── validators/
│   ├── comparator.py                   # Deterministic field comparison (RapidFuzz, digit fix)
│   ├── document_io.py                  # Shared PDF/DOCX/TXT/image loading and native text/PDF layout helpers
│   ├── marksheet.py                    # Preprocessing, native-PDF/OCR dispatch, bbox annotations
│   ├── photo.py                        # Photometric checks, Laplacian blur, Haar cascade face, face comparison
│   ├── tesseract_utils.py              # Auto-detection hierarchy, line/word tokenization
│   ├── trust_engine.py                 # Cross-document corroboration, conflict penalties, risk tiers, scholarship signal
│   ├── documents/
│   │   ├── aadhaar.py                  # Aadhaar QR/OCR parser (name, DOB, number)
│   │   ├── income_cert.py              # Income certificate parser (words/figures, upscaled OCR)
│   │   ├── ration_card.py              # Ration / Smart Card parser (AAY/PHH/NPHH)
│   │   ├── certificates.py             # Community, Transfer, Death, Disability certificate parsers
│   │   └── applicant_statement.py      # Optional statement extraction + extensible keyword library
│   └── formats/
│       ├── base.py                     # Base normalization, number-words mapping, aliases
│       ├── detector.py                 # Keyword scoring engine for format detection
│       ├── tn_board.py                 # Tamil Nadu SSLC & HSC parser
│       ├── cbse.py                     # CBSE Class 10 & 12 parser
│       └── anna_univ.py                # Anna University semester grade sheet parser
├── data_gen/
│   ├── generate.py                     # Synthetic generator: marksheets, photos, ground truth
│   └── generate_ngo_dossiers.py        # Synthetic NGO dossier generator (APP-MTM-* packets)
├── sample_data/
│   ├── ground_truth.csv                # Benchmark labels
│   ├── ngo_applications.csv            # NGO dossier index used by the app
│   ├── marksheets/                     # Synthetic mark sheet images
│   ├── photos/                         # Synthetic applicant photos
│   └── ngo_dossiers/                   # Pre-loaded NGO dossier packets + dossier_meta.json
├── reports/
│   └── accuracy_report.json            # Generated evaluation benchmark report
├── data/
│   └── review_queue.db                 # SQLite queue/audit database (created/updated at runtime)
└── tests/
    ├── test_comparator.py
    ├── test_detector.py
    ├── test_parsers.py
    ├── test_anna_univ_gpa.py
    ├── test_photo.py
    ├── test_security.py
    ├── test_e2e.py
    ├── test_trust_engine.py
    ├── test_uploaded_document_regressions.py
    └── test_applicant_statement.py
```
