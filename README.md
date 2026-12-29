# Referral OCR — reading German medical referral forms

Prototype from the **Healthcare Hackathon Bavaria**, where our team won **second place**. It reads a scanned referral form (Überweisungsschein, Muster 6) and returns its fields as JSON, so a practice does not have to type them in.

![Muster 6 with test entries](examples/muster6_filled.png)

```bash
python -m referral_ocr examples/muster6_filled.png
```
```json
{
  "Krankenkasse": "AOK Bayern",
  "Geburtsdatum": "12.03.1985",
  "Kostenträgerkennung": "108310400",
  "Versichertennummer": "A123456789",
  "Überweisung an": "Chirurgie",
  "Diagnose": "Cholezystolithiasis",
  "Befund": "Sonographie: Gallensteine",
  "Auftrag": "Cholezystektomie",
  ...
}
```

The example is the official KBV specimen of Muster 6 (10.2014, "Verbindliches Muster", [PDF published by Universitätsklinikum Leipzig](https://www.uniklinikum-leipzig.de/einrichtungen/humangenetik/Freigegebene%20Dokumente/%C3%9Cberweisungsschein%206.pdf)) with invented test entries printed into its fields by `python -m referral_ocr.fill`, the way practice software prints a referral. Real filled-in forms contain patient data and are not included. All 14 entries are read exactly.

## How it works

Two approaches, chosen with `--method`:

| Method | How | Good for |
| --- | --- | --- |
| `template` (default) | Crop each of 19 field regions at its known position and read it with Tesseract as one line (details below). | Forms in the standard layout, scanned straight |
| `lines` | Full-page OCR with docTR and a published recognition model from the Hugging Face Hub (`tilman-rassy/doctr-crnn-vgg16-bn-fascan-v1`); identifiers are then found with regular expressions (dates, postal code, Kostenträgerkennung, Versichertennummer) and free-text fields by their line on the form. | Comparing a deep-learning OCR model with Tesseract |

**Template details.**
- *Alignment:* the four black corner marks of the form are found automatically, so the scan may have margins and any resolution; the form is cut out along them. An image without marks is taken as already cropped.
- *Red drop-out:* the form is printed in red so that machines can ignore it. Colour scans are read from their red channel, where the red labels and frames almost disappear and only the black entries remain.
- *Per field:* the form is scaled to twice the reference size, each crop gets its own Otsu threshold and a white margin, and blank lines are skipped before OCR (thresholding an empty line turns paper noise into fake letters).
- *Identifiers* (Kostenträgerkennung, Versichertennummer, Betriebsstätten-Nr, Arzt-Nr) keep only digits, plus the leading letter of the Versichertennummer.
- *Multi-line fields* (Diagnose, Befund, Auftrag) are read line by line and joined.
- Checked on the official KBV specimen (10.2014 layout, the example above: 14 of 14 fields) and on a printer's version of the 10.2019 layout (13 of 14; the miss: "Bayern" read as "Bayem"), both with invented entries.

**Spelling correction (optional, `--spellcheck`).** OCR often misreads medical terms ("Cholezystextomie"). The Diagnose and Auftrag fields can be sent to an LLM through any OpenAI-compatible API (default: NVIDIA's hosted Mistral-NeMo-Minitron 8B), which returns the corrected term. The key is read from `NVIDIA_API_KEY`.

## Setup

```bash
sudo apt install tesseract-ocr tesseract-ocr-deu
pip install -r requirements.txt
python -m referral_ocr form.jpg --out fields.json
NVIDIA_API_KEY=... python -m referral_ocr form.jpg --spellcheck
```

## Tests

```bash
pytest
```

18 tests: the identifier patterns, field regions and scaling, finding the corner marks, the red drop-out, skipping blank lines, joining multi-line fields, the spelling-answer parsing with a fake LLM client, and end-to-end runs of Tesseract on the example form, also placed on a larger page with margins.

## Limits

- Scans must be straight: the corner marks fix position and size, not rotation. Straightening slightly rotated scans with the same marks would be the next step.
- The `lines` method takes free-text fields from fixed line numbers and only works for forms laid out like the ones we tested.
- Health data: run it locally, and only send text to an external LLM if that is allowed for the documents you process.

## Tech

Python · Tesseract (pytesseract) · OpenCV · Pillow · docTR · OpenAI-compatible LLM API · pytest

## License

MIT (see `LICENSE`).
