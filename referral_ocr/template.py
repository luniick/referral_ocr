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


# Inner corners of the four black corner marks of the form, at REFERENCE_SIZE:
# the outer edges of the marks span (MARKS_BOX[0], MARKS_BOX[1]) to (MARKS_BOX[2], MARKS_BOX[3]).
MARKS_BOX = (14.8, 14.9, 978.8, 690.1)


def find_corner_marks(grey: Image.Image) -> Tuple[int, int, int, int] | None:
    """Find the four L-shaped black corner marks and return their outer bounding box (left, top, right,
    bottom) in pixels, or None if they are not all found (for example an image already cropped).

    A mark is a dark connected shape near one image corner, roughly as wide as tall and mostly empty
    inside its bounding box (an L, not a filled block or a line of text).
    """
    import cv2

    a = np.asarray(grey)
    height, width = a.shape
    count, _, stats, _ = cv2.connectedComponentsWithStats((a < 80).astype(np.uint8), connectivity=8)
    min_size = 0.012 * min(width, height)
    corners = {"tl": (0, 0), "tr": (width, 0), "bl": (0, height), "br": (width, height)}
    best: Dict[str, Tuple[float, Tuple[int, int, int, int]]] = {}
    for i in range(1, count):
        x, y, w, h, area = stats[i]
        if w < min_size or h < min_size or not 0.6 < w / h < 1.6 or area > 0.5 * w * h:
            continue
        box = (x, y, x + w, y + h)
        for name, (cx, cy) in corners.items():
            px = x if cx == 0 else x + w
            py = y if cy == 0 else y + h
            distance = abs(px - cx) + abs(py - cy)
            if distance < 0.25 * (width + height) and (name not in best or distance < best[name][0]):
                best[name] = (distance, box)
    if len(best) < 4:
        return None
    left = min(best["tl"][1][0], best["bl"][1][0])
    top = min(best["tl"][1][1], best["tr"][1][1])
    right = max(best["tr"][1][2], best["br"][1][2])
    bottom = max(best["bl"][1][3], best["br"][1][3])
    return left, top, right, bottom


def load_form(source: str | Path | Image.Image, scale: int = SCALE) -> Image.Image:
    """Open the scan as one channel, cropped to the form (via its corner marks) and scaled to ``scale`` x
    the reference size.

    Colour scans use the red channel so the red form print drops out; greyscale scans stay as they are.
    The corner marks are black, so they are found in both.
    """
    image = source if isinstance(source, Image.Image) else Image.open(source)
    if image.mode in ("RGB", "RGBA", "P", "CMYK"):
        rgb = image.convert("RGB")
        marks_view, channel = rgb.convert("L"), rgb.getchannel("R")
    else:
        marks_view = channel = image.convert("L")
    marks = find_corner_marks(marks_view)
    if marks is not None:
        channel = align_with(channel, marks)
    return channel.resize((REFERENCE_SIZE[0] * scale, REFERENCE_SIZE[1] * scale), Image.LANCZOS)


def align_with(image: Image.Image, marks: Tuple[int, int, int, int]) -> Image.Image:
    left, top, right, bottom = marks
    mx0, my0, mx1, my1 = MARKS_BOX
    per_x = (right - left) / (mx1 - mx0)  # image pixels per reference pixel
    per_y = (bottom - top) / (my1 - my0)
    box = (
        left - mx0 * per_x,
        top - my0 * per_y,
        right + (REFERENCE_SIZE[0] - mx1) * per_x,
        bottom + (REFERENCE_SIZE[1] - my1) * per_y,
    )
    return image.crop(tuple(int(round(v)) for v in box))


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
