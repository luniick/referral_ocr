"""Template approach: every field sits at a known position on the referral form (Muster 6).

The form is scaled to a reference size, each field region is cropped and read with Tesseract.
Fields that span several lines (Diagnose, Auftrag) are read line by line and joined.
"""

from __future__ import annotations

from pathlib import Path
from typing import Callable, Dict, Tuple

import numpy as np
from PIL import Image

REFERENCE_SIZE = (995, 707)  # width, height the regions below refer to

# (x, y, width, height) at REFERENCE_SIZE; "Name_2" = second line of field "Name"
FIELD_REGIONS: Dict[str, Tuple[int, int, int, int]] = {
    "Krankenkasse": (46, 40, 376, 31),
    "Name": (55, 86, 260, 16),
    "Adresse": (55, 102, 300, 25),
    "PLZ und Ort": (47, 124, 370, 14),
    "Geburtsdatum": (311, 73, 125, 26),
    "Datum": (315, 213, 125, 27),
    "Überweisung an": (530, 141, 419, 24),
    "Diagnose_1": (44, 296, 657, 29),
    "Diagnose_2": (44, 328, 657, 29),
    "Auftrag_1": (44, 496, 657, 29),
    "Auftrag_2": (44, 536, 657, 29),
    "Auftrag_3": (44, 576, 657, 29),
    "Auftrag_4": (44, 616, 657, 29),
}

OCR = Callable[[Image.Image], str]


def tesseract_ocr(image: Image.Image) -> str:
    """Read one cropped field with Tesseract (German, one block of text)."""
    import pytesseract

    return pytesseract.image_to_string(image, lang="deu", config="--psm 6").strip()


def load_form(source: str | Path | Image.Image) -> Image.Image:
    """Open the scan as greyscale (also RGBA or palette PNGs) at the reference size."""
    image = source if isinstance(source, Image.Image) else Image.open(source)
    return image.convert("L").resize(REFERENCE_SIZE)


def binarize(image: Image.Image) -> Image.Image:
    """Black text on white with an Otsu threshold; helps Tesseract on uneven scans."""
    import cv2

    _, bw = cv2.threshold(np.asarray(image), 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    return Image.fromarray(bw)


def crop(image: Image.Image, region: Tuple[int, int, int, int]) -> Image.Image:
    x, y, w, h = region
    return image.crop((x, y, x + w, y + h))


def extract_fields(
    source: str | Path | Image.Image,
    regions: Dict[str, Tuple[int, int, int, int]] = FIELD_REGIONS,
    ocr: OCR = tesseract_ocr,
    threshold: bool = True,
) -> Dict[str, str]:
    """Return {field: text}. Multi-line fields are joined with a space; empty lines are skipped."""
    form = load_form(source)
    if threshold:
        form = binarize(form)
    fields: Dict[str, str] = {}
    for name, region in regions.items():
        field = name.rsplit("_", 1)[0] if name.rsplit("_", 1)[-1].isdigit() else name
        text = " ".join(ocr(crop(form, region)).split())
        if text:
            fields[field] = f"{fields[field]} {text}" if fields.get(field) else text
        else:
            fields.setdefault(field, "")
    return fields
