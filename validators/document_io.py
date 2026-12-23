"""
Shared document I/O helpers for classical (zero-GenAI) document parsing.

Loads raster images and PDFs into OpenCV BGR arrays, and extracts plain text
from DOCX / DOC / TXT files so text-based mark sheets can still be OCR-parsed.
"""

from __future__ import annotations

import io
import re
import statistics
import xml.etree.ElementTree as ET
import zipfile
from pathlib import Path
from typing import TYPE_CHECKING, List, Optional, Tuple, Union

import cv2
import fitz  # PyMuPDF
import numpy as np
from PIL import Image, ImageDraw, ImageFont

if TYPE_CHECKING:
    from validators.tesseract_utils import OCRLine, OCRWord

_IMAGE_MAGICS = (
    b"\xff\xd8\xff",  # JPEG
    b"\x89PNG\r\n\x1a\n",  # PNG
    b"GIF87a",
    b"GIF89a",
    b"II*\x00",  # TIFF little-endian
    b"MM\x00*",  # TIFF big-endian
    b"BM",  # BMP
    b"RIFF",  # WEBP
)

# Lines that appear in PDF digital-signature stamps and do not represent document content.
_PDF_SIGNATURE_NOISE = re.compile(
    r"(digitally\s+signed|signature\s+not\s+verified|^\s*date\s*:|^\s*ds\s*:|"
    r"^\s*reason\s*:|^\s*location\s*:|powered\s+by\s+tcpdf|https?://)",
    re.IGNORECASE,
)


def _read_source(source: Union[bytes, str, Path]) -> Tuple[bytes, str]:
    if isinstance(source, (str, Path)):
        p = Path(source)
        return p.read_bytes(), p.suffix.lower()
    return bytes(source), ""


def load_bgr_image(source: Union[bytes, str, Path, np.ndarray]) -> Optional[np.ndarray]:
    """Loads an image or first PDF page as an OpenCV BGR array. Returns None if unreadable."""
    if isinstance(source, np.ndarray):
        return source

    try:
        raw, _suffix = _read_source(source)
    except Exception:
        return None

    if not raw:
        return None

    # PDF: render page 0 with PyMuPDF (no Poppler dependency)
    if raw.startswith(b"%PDF"):
        doc = None
        try:
            doc = fitz.open(stream=raw, filetype="pdf")
            if len(doc) == 0:
                return None
            pix = doc[0].get_pixmap(matrix=fitz.Matrix(2.0, 2.0))
            arr = np.frombuffer(pix.samples, dtype=np.uint8).reshape(pix.height, pix.width, pix.n)
            if pix.n == 4:
                return cv2.cvtColor(arr, cv2.COLOR_RGBA2BGR)
            if pix.n == 3:
                return cv2.cvtColor(arr, cv2.COLOR_RGB2BGR)
            return cv2.cvtColor(arr, cv2.COLOR_GRAY2BGR)
        except Exception:
            return None
        finally:
            if doc is not None:
                try:
                    doc.close()
                except Exception:
                    pass

    arr = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_COLOR)
    if arr is not None:
        return arr

    # Fallback: let Pillow decode less common image encodings
    try:
        img = Image.open(io.BytesIO(raw)).convert("RGB")
        return cv2.cvtColor(np.array(img), cv2.COLOR_RGB2BGR)
    except Exception:
        return None


def extract_pdf_layout(
    source: Union[bytes, str, Path], scale: float = 2.0
) -> Tuple[str, List["OCRLine"], List["OCRWord"]]:
    """
    Extracts the embedded text layer from PDF page 0 with spatial coordinates.

    Text-based PDFs (e.g. DigiLocker marksheets, e-certificates) carry clean text
    and word positions that are far more accurate than rasterising + OCR. Word
    boxes are scaled to match a PyMuPDF render at `scale` so overlays line up.

    Returns ("", [], []) for non-PDFs, scanned PDFs without a text layer, or errors.
    """
    try:
        raw, _suffix = _read_source(source)
    except Exception:
        return "", [], []
    if not raw.startswith(b"%PDF"):
        return "", [], []

    doc = None
    try:
        doc = fitz.open(stream=raw, filetype="pdf")
        if len(doc) == 0:
            return "", [], []
        page = doc[0]
        raw_words = page.get_text("words")
        items = []
        for w in raw_words:
            text = " ".join(str(w[4]).split())
            if not text:
                continue
            x0, y0, x1, y1 = float(w[0]), float(w[1]), float(w[2]), float(w[3])
            if x1 <= x0 or y1 <= y0:
                continue
            items.append(
                {
                    "t": text,
                    "l": x0,
                    "t0": y0,
                    "r": x1,
                    "b": y1,
                    "cy": (y0 + y1) / 2.0,
                }
            )
        if not items:
            return "", [], []

        heights = [max(1.0, it["b"] - it["t0"]) for it in items]
        median_h = statistics.median(heights)
        # Group words into visual rows: tolerance stays well below line spacing.
        tol = max(2.0, min(median_h * 0.8, 18.0))

        items.sort(key=lambda it: (it["cy"], it["l"]))
        rows: List[dict] = []
        for it in items:
            placed = False
            it_h = max(1.0, it["b"] - it["t0"])
            for row in reversed(rows[-4:]):
                row_h = max(1.0, row["bottom"] - row["top"])
                overlap = min(it["b"], row["bottom"]) - max(it["t0"], row["top"])
                same_band = (
                    abs(it["cy"] - row["anchor"]) <= tol
                    or (overlap > 0 and overlap >= 0.25 * min(it_h, row_h))
                )
                if same_band:
                    row["items"].append(it)
                    row["top"] = min(row["top"], it["t0"])
                    row["bottom"] = max(row["bottom"], it["b"])
                    placed = True
                    break
            if not placed:
                rows.append(
                    {
                        "anchor": it["cy"],
                        "top": it["t0"],
                        "bottom": it["b"],
                        "items": [it],
                    }
                )

        from validators.tesseract_utils import OCRLine, OCRWord

        lines: List[OCRLine] = []
        all_words: List[OCRWord] = []
        for row in sorted(
            rows, key=lambda r: (r["top"], min(i["l"] for i in r["items"]))
        ):
            row_items = sorted(row["items"], key=lambda i: (i["l"], i["t0"]))
            ocr_words = [
                OCRWord(
                    text=it["t"],
                    left=int(round(it["l"] * scale)),
                    top=int(round(it["t0"] * scale)),
                    width=max(1, int(round((it["r"] - it["l"]) * scale))),
                    height=max(1, int(round((it["b"] - it["t0"]) * scale))),
                    confidence=99.0,
                )
                for it in row_items
            ]
            if not ocr_words:
                continue
            line_text = " ".join(w.text for w in ocr_words).strip()
            if not line_text:
                continue
            lines.append(
                OCRLine(
                    words=ocr_words,
                    text=line_text,
                    left=min(w.left for w in ocr_words),
                    top=min(w.top for w in ocr_words),
                    right=max(w.right for w in ocr_words),
                    bottom=max(w.bottom for w in ocr_words),
                    avg_confidence=99.0,
                )
            )
            all_words.extend(ocr_words)

        full_text = "\n".join(line.text for line in lines)
        return full_text, lines, all_words
    except Exception:
        return "", [], []
    finally:
        if doc is not None:
            try:
                doc.close()
            except Exception:
                pass


def is_native_text_usable(text: str) -> bool:
    """
    Returns True when embedded document text has real content (not just a PDF
    digital-signature stamp or a couple of stray words).
    """
    if not text or not text.strip():
        return False
    kept: List[str] = []
    for line in text.splitlines():
        s = line.strip()
        if not s:
            continue
        if _PDF_SIGNATURE_NOISE.search(s):
            continue
        kept.append(s)
    usable = " ".join(kept)
    alnum = sum(1 for ch in usable if ch.isalnum())
    words = len(usable.split())
    return alnum >= 60 and words >= 10


def extract_native_text(source: Union[bytes, str, Path]) -> str:
    """
    Returns the embedded text layer of a PDF/DOCX/TXT document without OCR.
    Returns "" for raster images, scanned PDFs, or when extraction fails.
    """
    try:
        raw, suffix = _read_source(source)
    except Exception:
        return ""
    if not raw:
        return ""
    if raw.startswith(b"%PDF"):
        text, _lines, _words = extract_pdf_layout(source)
        return text
    if any(raw.startswith(m) for m in _IMAGE_MAGICS):
        return ""
    if suffix in (".png", ".jpg", ".jpeg", ".gif", ".bmp", ".tif", ".tiff", ".webp", ".heic"):
        return ""
    return extract_text_from_document(source)


def extract_text_from_document(source: Union[bytes, str, Path]) -> str:
    """
    Extracts readable text from PDF, DOCX (OOXML), plain text, or legacy DOC/binary files.
    Returns an empty string when no usable text can be extracted.
    """
    try:
        raw, _suffix = _read_source(source)
    except Exception:
        return ""

    if not raw:
        return ""

    # Raster images are not text documents (prevents binary garbage decoding).
    if any(raw.startswith(m) for m in _IMAGE_MAGICS):
        return ""

    # PDF with an embedded text layer
    if raw.startswith(b"%PDF"):
        text, _lines, _words = extract_pdf_layout(raw)
        return text

    # DOCX (OOXML zip)
    if raw.startswith(b"PK\x03\x04"):
        try:
            with zipfile.ZipFile(io.BytesIO(raw)) as zf:
                if "word/document.xml" in zf.namelist():
                    xml_bytes = zf.read("word/document.xml")
                    root = ET.fromstring(xml_bytes)
                    w_ns = "{http://schemas.openxmlformats.org/wordprocessingml/2006/main}"
                    paragraphs = []
                    for para in root.iter(f"{w_ns}p"):
                        runs = [t.text for t in para.iter(f"{w_ns}t") if t.text]
                        if runs:
                            paragraphs.append("".join(runs))
                    if paragraphs:
                        return "\n".join(paragraphs)
        except Exception:
            pass

    # Plain text / UTF-16 / legacy binary DOC
    for enc in ("utf-8", "utf-16", "latin-1"):
        try:
            text = raw.decode(enc)
        except Exception:
            continue
        printable = sum(1 for ch in text[:4000] if ch.isprintable() or ch in "\r\n\t")
        if text.strip() and printable / max(1, len(text[:4000])) >= 0.80:
            return text

    # Fallback for binary .doc: keep readable ASCII runs
    text = raw.decode("latin-1", errors="ignore")
    chunks = re.findall(r"[ -~\t]{4,}", text)
    return "\n".join(c.strip() for c in chunks if len(c.strip()) >= 4)


def _get_render_font(size: int) -> ImageFont.ImageFont:
    for name in ("arial.ttf", "calibri.ttf", "times.ttf"):
        font_path = Path("C:/Windows/Fonts") / name
        if font_path.exists():
            try:
                return ImageFont.truetype(str(font_path), size)
            except Exception:
                pass
    try:
        return ImageFont.load_default(size=size)
    except Exception:
        return ImageFont.load_default()


def render_text_to_image(
    text: str,
    width: int = 1654,
    height: int = 2338,
    font_size: int = 32,
) -> Image.Image:
    """Renders extracted text onto a plain white page so the standard OCR pipeline can parse it."""
    img = Image.new("RGB", (width, height), (255, 255, 255))
    draw = ImageDraw.Draw(img)
    font = _get_render_font(font_size)
    margin = 60
    line_height = int(font_size * 1.5)
    max_text_width = width - 2 * margin
    y = margin

    for raw_line in text.splitlines():
        line = raw_line.strip()
        if not line:
            y += line_height // 2
            continue

        # Wrap long lines so they fit inside the rendered page
        words = line.split()
        current = ""
        wrapped = []
        for word in words:
            candidate = f"{current} {word}".strip()
            try:
                line_width = draw.textlength(candidate, font=font)
            except Exception:
                line_width = len(candidate) * font_size * 0.55
            if line_width <= max_text_width or not current:
                current = candidate
            else:
                wrapped.append(current)
                current = word
        if current:
            wrapped.append(current)

        for out_line in wrapped:
            if y + line_height > height - margin:
                return img
            draw.text((margin, y), out_line, fill=(15, 23, 42), font=font)
            y += line_height

    return img
