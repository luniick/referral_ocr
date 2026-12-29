"""Draw a synthetic, filled-in form with invented data at the template positions (for tests and demos).

It only places text where the template expects it; it is not a copy of the official form.
"""

from __future__ import annotations

from PIL import Image, ImageDraw, ImageFont

from .template import FIELD_REGIONS, REFERENCE_SIZE

SAMPLE_VALUES = {
    "Krankenkasse": "AOK Bayern",
    "Name": "Mustermann, Erika",
    "Adresse": "Musterstraße 1",
    "PLZ und Ort": "80331 München",
    "Geburtsdatum": "12.03.1985",
    "Datum": "04.11.2024",
    "Überweisung an": "Chirurgie",
    "Diagnose_1": "Cholezystolithiasis",
    "Auftrag_1": "Cholezystektomie",
}


def make_sample_form(values=SAMPLE_VALUES, font_path: str = "DejaVuSans.ttf") -> Image.Image:
    image = Image.new("L", REFERENCE_SIZE, 255)
    draw = ImageDraw.Draw(image)
    for name, (x, y, w, h) in FIELD_REGIONS.items():
        draw.rectangle((x - 2, y - 2, x + w + 2, y + h + 2), outline=200)
        if name in values:
            size = max(10, min(20, h - 4))
            draw.text((x + 3, y + (h - size) // 2 - 1), values[name], fill=0, font=ImageFont.truetype(font_path, size))
    return image


if __name__ == "__main__":
    make_sample_form().save("examples/sample_form.png")
