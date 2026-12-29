"""Print invented entries onto a blank Muster 6 form, the way practice software prints a referral.

Real filled-in forms contain patient data, so tests and examples use a blank original with test entries:

    python -m referral_ocr.fill blank_form.png filled.png
"""

from __future__ import annotations

import sys

from PIL import Image, ImageDraw, ImageFont

from .template import FIELD_REGIONS, MARKS_BOX, find_corner_marks

TEST_ENTRIES = {
    "Krankenkasse": "AOK Bayern",
    "Name": "Mustermann, Erika",
    "Adresse": "Musterstraße 1",
    "PLZ und Ort": "80331 München",
    "Geburtsdatum": "12.03.1985",
    "Kostenträgerkennung": "108310400",
    "Versichertennummer": "A123456789",
    "Betriebsstätten-Nr": "123456700",
    "Arzt-Nr": "987654301",
    "Datum": "04.11.2024",
    "Überweisung an": "Chirurgie",
    "Diagnose_1": "Cholezystolithiasis",
    "Befund_1": "Sonographie: Gallensteine",
    "Auftrag_1": "Cholezystektomie",
}


def fill_form(blank: Image.Image, entries=TEST_ENTRIES, font_path: str = "DejaVuSans.ttf") -> Image.Image:
    """Return a copy of ``blank`` with ``entries`` written in black into their field regions.
    The form is located by its corner marks, so the blank may have margins and any resolution."""
    form = blank.convert("RGB")
    marks = find_corner_marks(form.convert("L"))
    if marks is None:
        raise ValueError("corner marks not found: is this a Muster 6 form?")
    left, top, right, bottom = marks
    mx0, my0, mx1, my1 = MARKS_BOX
    per_x, per_y = (right - left) / (mx1 - mx0), (bottom - top) / (my1 - my0)
    origin_x, origin_y = left - mx0 * per_x, top - my0 * per_y

    draw = ImageDraw.Draw(form)
    for name, text in entries.items():
        x, y, w, h = FIELD_REGIONS[name]
        size = max(10, min(18, h - 6))  # reference pixels; small lines get small print
        font = ImageFont.truetype(font_path, max(8, round(size * per_y)))
        draw.text((origin_x + (x + 4) * per_x, origin_y + (y + (h - size) / 2) * per_y), text, fill=(25, 25, 25), font=font)
    return form


if __name__ == "__main__":
    if len(sys.argv) != 3:
        sys.exit("usage: python -m referral_ocr.fill BLANK_FORM OUTPUT")
    fill_form(Image.open(sys.argv[1])).save(sys.argv[2])
