"""Template approach: every field sits at a known position on the referral form (Muster 6, 10.2019).

The form, cropped to its outer border, is scaled to twice a reference size; each field region is
cropped, thresholded on its own (Otsu), given a white margin and read with Tesseract as one line.
Fields that span several lines (Diagnose, Befund, Auftrag) are read line by line and joined.

The form is printed in red so that its labels and frames can be dropped for OCR: colour scans are read
from their red channel, where the red print turns almost white and only the black entries remain.
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Callable, Dict, Tuple

import numpy as np
from PIL import Image

REFERENCE_SIZE = (995, 707)  # width, height the regions below refer to
SCALE = 2  # fields are read at twice the reference size: Tesseract needs letters of some height
MARGIN = 10  # white pixels around each crop

# (x, y, width, height) at REFERENCE_SIZE; "Auftrag_2" = second line of field "Auftrag"
FIELD_REGIONS: Dict[str, Tuple[int, int, int, int]] = {
    "Krankenkasse": (46, 40, 376, 31),
    "Name": (55, 86, 260, 16),
    "Adresse": (55, 102, 300, 25),
    "PLZ und Ort": (47, 124, 370, 14),
    "Geburtsdatum": (311, 73, 125, 26),
    "Kostenträgerkennung": (46, 182, 128, 24),
    "Versichertennummer": (179, 182, 150, 24),
    "Betriebsstätten-Nr": (46, 221, 128, 25),
    "Arzt-Nr": (179, 221, 135, 25),
    "Datum": (315, 213, 105, 27),
    "Überweisung an": (530, 141, 419, 24),
    "Diagnose_1": (44, 296, 657, 29),
    "Diagnose_2": (44, 328, 657, 29),
    "Befund_1": (44, 397, 657, 29),
    "Befund_2": (44, 437, 657, 29),
    "Auftrag_1": (44, 496, 657, 29),
    "Auftrag_2": (44, 536, 657, 29),
    "Auftrag_3": (44, 576, 657, 29),
    "Auftrag_4": (44, 616, 657, 29),
}

# identifier fields: only these characters are kept (OCR often adds a stray "|" or space)
IDENTIFIER_FIELDS = {
    "Kostenträgerkennung": r"[^0-9]",
    "Betriebsstätten-Nr": r"[^0-9]",
    "Arzt-Nr": r"[^0-9]",
    "Versichertennummer": r"[^0-9A-Z]",
}

OCR = Callable[[Image.Image], str]


def tesseract_ocr(image: Image.Image) -> str:
    """Read one cropped field with Tesseract (German, one block of text)."""
    import pytesseract

    return pytesseract.image_to_string(image, lang="deu", config="--psm 7").strip()


def load_form(source: str | Path | Image.Image, scale: int = SCALE) -> Image.Image:
    """Open the scan (cropped to the form's outer border) as one channel at ``scale`` x the reference size.

    Colour scans use the red channel so the red form print drops out; greyscale scans stay as they are.
    """
    image = source if isinstance(source, Image.Image) else Image.open(source)
    if image.mode in ("RGB", "RGBA", "P", "CMYK"):
        image = image.convert("RGB").getchannel("R")
    else:
        image = image.convert("L")
    return image.resize((REFERENCE_SIZE[0] * scale, REFERENCE_SIZE[1] * scale), Image.LANCZOS)


def binarize(image: Image.Image, margin: int = MARGIN) -> Image.Image:
    """Black text on white with an Otsu threshold of this crop alone, plus a white margin."""
    import cv2

    _, bw = cv2.threshold(np.asarray(image), 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    bw = cv2.copyMakeBorder(bw, margin, margin, margin, margin, cv2.BORDER_CONSTANT, value=255)
    return Image.fromarray(bw)


def has_ink(image: Image.Image, dark: int = 128, share: float = 0.003) -> bool:
    """True if a crop holds writing: enough dark pixels. Empty lines are skipped instead of thresholded,
    because Otsu on a blank crop turns paper noise into black specks that Tesseract reads as letters."""
    return float((np.asarray(image) < dark).mean()) > share


def crop(image: Image.Image, region: Tuple[int, int, int, int], scale: int = 1) -> Image.Image:
    """Cut out a region given at the reference size from an image at ``scale`` x that size."""
    x, y, w, h = (v * scale for v in region)
    return image.crop((x, y, x + w, y + h))


def extract_fields(
    source: str | Path | Image.Image,
    regions: Dict[str, Tuple[int, int, int, int]] = FIELD_REGIONS,
    ocr: OCR = tesseract_ocr,
    threshold: bool = True,
) -> Dict[str, str]:
    """Return {field: text}. Multi-line fields are joined with a space; empty lines are skipped."""
    form = load_form(source)
    fields: Dict[str, str] = {}
    for name, region in regions.items():
        field = name.rsplit("_", 1)[0] if name.rsplit("_", 1)[-1].isdigit() else name
        piece = crop(form, region, scale=SCALE)
        if threshold and not has_ink(piece):
            text = ""
        else:
            text = " ".join(ocr(binarize(piece) if threshold else piece).split())
        if field in IDENTIFIER_FIELDS:
            text = re.sub(IDENTIFIER_FIELDS[field], "", text.upper())
        if text:
            fields[field] = f"{fields[field]} {text}" if fields.get(field) else text
        else:
            fields.setdefault(field, "")
    return fields
