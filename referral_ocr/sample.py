"""Draw a synthetic, filled-in form with invented data at the template positions (for tests and demos).

Frames and labels are drawn in red like the real form, the entries in black. It only places text where
the template expects it; it is not a copy of the official form.
"""

from __future__ import annotations

from PIL import Image, ImageDraw, ImageFont

from .template import FIELD_REGIONS, REFERENCE_SIZE

RED = (220, 30, 30)
PAPER = (255, 250, 205)

SAMPLE_VALUES = {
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


def make_sample_form(values=SAMPLE_VALUES, font_path: str = "DejaVuSans.ttf") -> Image.Image:
    image = Image.new("RGB", REFERENCE_SIZE, PAPER)
    draw = ImageDraw.Draw(image)
    label_font = ImageFont.truetype(font_path, 9)
    for name, (x, y, w, h) in FIELD_REGIONS.items():
        draw.rectangle((x - 3, y - 3, x + w + 3, y + h + 3), outline=RED)
        draw.line((x + w - 6, y, x + w - 6, y + h), fill=RED)  # a red rule inside the field, as on the form
        if not name.endswith(tuple(f"_{i}" for i in range(2, 5))):
            draw.text((x, y - 13), name.split("_")[0], fill=RED, font=label_font)
        if name in values:
            size = max(10, min(18, h - 6))
            draw.text((x + 4, y + (h - size) // 2), values[name], fill=(20, 20, 20), font=ImageFont.truetype(font_path, size))
    return image


if __name__ == "__main__":
    make_sample_form().save("examples/sample_form.png")
