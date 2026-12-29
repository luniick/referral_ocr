# Referral OCR — reading German medical referral forms

Prototype from the **Healthcare Hackathon Bavaria**, where our team won **second place**. It reads a scanned or photographed referral form (Überweisungsschein, Muster 6) and returns its fields as JSON, so a practice does not have to type them in.

```bash
python -m referral_ocr examples/sample_form.png
```
```json
{
  "Krankenkasse": "AOK Bayern",
  "Name": "Mustermann, Erika",
  "Geburtsdatum": "12.03.1985",
  "Überweisung an": "Chirurgie",
  "Diagnose": "Cholezystolithiasis",
  "Auftrag": "Cholezystektomie",
  ...
}
```

`examples/sample_form.png` is a synthetic form with invented data. No real patient documents are included.

## How it works

Two approaches, chosen with `--method`:

| Method | How | Good for |
| --- | --- | --- |
| `template` (default) | Scale the form to a reference size, binarise it (Otsu), crop each field at its known position and read it with Tesseract (German). Multi-line fields such as Diagnose and Auftrag are read line by line and joined. | Forms in the standard layout, scanned straight |
| `lines` | Full-page OCR with docTR and a published recognition model from the Hugging Face Hub (`tilman-rassy/doctr-crnn-vgg16-bn-fascan-v1`); identifiers are then found with regular expressions (dates, postal code, Kostenträgerkennung, Versichertennummer) and free-text fields by their line on the form. | Comparing a deep-learning OCR model with Tesseract |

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

12 tests: the identifier patterns, field regions and scaling, joining multi-line fields, the spelling-answer parsing with a fake LLM client, and one end-to-end run of Tesseract on the synthetic form.

## Limits

- The template positions assume the standard layout and a scan that is not rotated or cut off; aligning the scan to the template first (for example with feature matching) would be the next step.
- The `lines` method takes free-text fields from fixed line numbers and only works for forms laid out like the ones we tested.
- Health data: run it locally, and only send text to an external LLM if that is allowed for the documents you process.

## Tech

Python · Tesseract (pytesseract) · OpenCV · Pillow · docTR · OpenAI-compatible LLM API · pytest

## License

MIT (see `LICENSE`).
