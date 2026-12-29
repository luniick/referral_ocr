"""Line approach: run a full-page OCR model and pick the fields out of the text lines.

The hackathon version used docTR with a published recognition model from the Hugging Face Hub. Identifiers
are found with regular expressions; free-text fields are taken from their line number on the form,
which only works for scans in the expected layout.
"""

from __future__ import annotations

import re
from typing import Dict, Iterable, List

DATE = re.compile(r"\b\d{2}\.\d{2}\.(?:\d{4}|\d{2})\b")  # 01.01.2024 or 01.01.24
POSTAL_CODE = re.compile(r"\b\d{5}\b")  # 80331
INSURANCE_NUMBER = re.compile(r"\b[A-Z]\d{9}\b")  # Krankenversichertennummer: A123456789
NINE_DIGITS = re.compile(r"\b\d{9}\b")  # Kostenträgerkennung (IK); also Betriebsstätten- and Arzt-Nr.

# line number -> field, for the layout of the forms we tested
LINE_FIELDS = {
    1: "Krankenkasse",
    12: "Name",
    17: "Adresse",
    22: "Überweisung an",
    41: "Diagnose",
    42: "Diagnose",
    45: "Auftrag",
}


def parse_lines(lines: Iterable[str], line_fields: Dict[int, str] = LINE_FIELDS) -> Dict[str, str]:
    """Extract fields from OCR text lines.

    - first date = Geburtsdatum, last date = Datum (date of the referral)
    - first nine-digit number = Kostenträgerkennung (it is printed above the doctor's numbers)
    """
    fields: Dict[str, str] = {}
    dates: List[str] = []
    for number, line in enumerate(lines):
        dates += DATE.findall(line)
        if "Postleitzahl" not in fields and (m := POSTAL_CODE.search(line)):
            fields["Postleitzahl"] = m.group()
        if "Versichertennummer" not in fields and (m := INSURANCE_NUMBER.search(line)):
            fields["Versichertennummer"] = m.group()
        if "Kostenträgerkennung" not in fields and (m := NINE_DIGITS.search(line)):
            fields["Kostenträgerkennung"] = m.group()
        if field := line_fields.get(number):
            text = line.strip()
            fields[field] = f"{fields[field]} {text}" if fields.get(field) else text
    if dates:
        fields["Geburtsdatum"] = dates[0]
        if len(dates) > 1:
            fields["Datum"] = dates[-1]
    return fields


def doctr_lines(image_path: str) -> List[str]:
    """Full-page OCR with docTR (optional dependency: pip install "python-doctr[torch]")."""
    from doctr.io import DocumentFile
    from doctr.models import from_hub, ocr_predictor

    recognition = from_hub("tilman-rassy/doctr-crnn-vgg16-bn-fascan-v1")
    model = ocr_predictor(det_arch="db_resnet50", reco_arch=recognition, pretrained=True)
    return model(DocumentFile.from_images([image_path])).render().split("\n")
