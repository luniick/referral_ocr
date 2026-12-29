import shutil
from pathlib import Path

import pytest
from PIL import Image

from referral_ocr.fill import TEST_ENTRIES
from referral_ocr.lines import parse_lines
from referral_ocr.spelling import clean_answer, correct_term
from referral_ocr.template import FIELD_REGIONS, REFERENCE_SIZE, crop, extract_fields, find_corner_marks, load_form

# The official KBV specimen of Muster 6 with invented test entries (see referral_ocr/fill.py)
EXAMPLE = Path(__file__).parent.parent / "examples" / "muster6_filled.png"
needs_tesseract = pytest.mark.skipif(shutil.which("tesseract") is None, reason="Tesseract not installed")


def example():
    return Image.open(EXAMPLE)


def blank():
    return Image.new("RGB", REFERENCE_SIZE, (255, 255, 255))


# --- line approach -------------------------------------------------------------------------------

def test_parse_lines_finds_identifiers_and_dates():
    lines = ["Krankenkasse bzw. Kostenträger", "AOK Bayern 108310400", "Mustermann, Erika  geb. am 12.03.85",
             "A123456789", "80331 München", "Betriebsstätten-Nr. 123456789", "Datum 04.11.2024"]
    fields = parse_lines(lines, line_fields={1: "Krankenkasse"})
    assert fields["Kostenträgerkennung"] == "108310400"  # first nine-digit number, not the doctor's
    assert fields["Versichertennummer"] == "A123456789"
    assert fields["Postleitzahl"] == "80331"
    assert fields["Geburtsdatum"] == "12.03.85"
    assert fields["Datum"] == "04.11.2024"
    assert fields["Krankenkasse"] == "AOK Bayern 108310400"


def test_parse_lines_joins_multi_line_fields_and_handles_missing_values():
    fields = parse_lines(["a", "Diagnose Teil 1", "Teil 2"], line_fields={1: "Diagnose", 2: "Diagnose"})
    assert fields == {"Diagnose": "Diagnose Teil 1 Teil 2"}


def test_ten_digit_numbers_are_not_identifiers():
    assert parse_lines(["1234567890"], line_fields={}) == {}


# --- template approach ------------------------------------------------------------------------------

def test_regions_fit_inside_the_reference_form():
    width, height = REFERENCE_SIZE
    for name, (x, y, w, h) in FIELD_REGIONS.items():
        assert 0 <= x and 0 <= y and x + w <= width and y + h <= height, name


def test_forms_of_any_size_and_mode_are_scaled_to_reference():
    from PIL import Image

    form = load_form(Image.new("RGBA", (1750, 1240), (255, 255, 255, 255)))
    assert form.size == (2 * REFERENCE_SIZE[0], 2 * REFERENCE_SIZE[1]) and form.mode == "L"
    assert crop(form, (10, 20, 30, 40), scale=2).size == (60, 80)


def test_blank_lines_are_not_sent_to_ocr():
    calls = []
    fields = extract_fields(example(), regions={"Auftrag_4": (44, 616, 657, 29)}, ocr=lambda img: calls.append(1) or "| ~")
    assert fields == {"Auftrag": ""} and calls == []


def test_extract_fields_merges_lines_with_a_fake_ocr():
    regions = {"Name": (0, 0, 10, 10), "Auftrag_1": (0, 10, 10, 10), "Auftrag_2": (0, 20, 10, 10), "Datum": (0, 30, 10, 10)}
    answers = iter(["Erika  Mustermann\n", "Cholezystektomie", "ambulant", ""])
    fields = extract_fields(blank(), regions=regions, ocr=lambda img: next(answers), threshold=False)
    assert fields == {"Name": "Erika Mustermann", "Auftrag": "Cholezystektomie ambulant", "Datum": ""}


def test_corner_marks_are_found_on_the_original_and_on_a_page_with_margins():
    form = example()
    marks = find_corner_marks(form.convert("L"))
    assert marks is not None
    page = Image.new("RGB", (int(form.width * 1.5), int(form.height * 1.5)), (255, 255, 255))
    page.paste(form.resize((int(form.width * 1.2), int(form.height * 1.2))), (90, 120))  # larger scan, margins
    moved = find_corner_marks(page.convert("L"))
    expected = (90 + marks[0] * 1.2, 120 + marks[1] * 1.2, 90 + marks[2] * 1.2, 120 + marks[3] * 1.2)
    assert moved == pytest.approx(expected, abs=4)


def test_without_corner_marks_the_image_is_taken_as_cropped():
    assert find_corner_marks(Image.new("L", (995, 707), 255)) is None


@needs_tesseract
def test_tesseract_reads_a_form_placed_on_a_larger_page():
    form = example()
    page = Image.new("RGB", (int(form.width * 1.5), int(form.height * 1.5)), (255, 255, 255))
    page.paste(form.resize((int(form.width * 1.2), int(form.height * 1.2))), (90, 120))
    fields = extract_fields(page)
    assert fields["Versichertennummer"] == "A123456789"
    assert fields["Auftrag"] == "Cholezystektomie"


def test_red_form_print_drops_out_in_colour_scans():
    import numpy as np
    from PIL import Image

    form = Image.new("RGB", (100, 50), (255, 250, 205))
    form.paste((220, 30, 30), (0, 0, 100, 5))   # red rule
    form.paste((20, 20, 20), (0, 20, 100, 25))  # black entry
    channel = np.asarray(load_form(form, scale=1).resize((100, 50)))
    assert channel[2].mean() > 200 and channel[22].mean() < 60


def test_identifier_fields_keep_only_their_characters():
    regions = {"Kostenträgerkennung": (0, 0, 10, 10), "Versichertennummer": (0, 10, 10, 10)}
    answers = iter(["1083 10400 |", "a123456789."])
    fields = extract_fields(blank(), regions=regions, ocr=lambda img: next(answers), threshold=False)
    assert fields == {"Kostenträgerkennung": "108310400", "Versichertennummer": "A123456789"}


@needs_tesseract
def test_tesseract_reads_every_field_of_the_original_form():
    fields = extract_fields(example())
    expected = {name.split("_")[0]: text for name, text in TEST_ENTRIES.items()}
    assert {k: fields.get(k) for k in expected} == expected


# --- spelling correction -----------------------------------------------------------------------------

class FakeClient:
    def __init__(self, answer):
        self.answer, self.prompts = answer, []
        self.chat = self
        self.completions = self

    def create(self, model, messages, **kwargs):
        self.prompts.append(messages[0]["content"])
        from types import SimpleNamespace as NS

        return NS(choices=[NS(message=NS(content=self.answer))])


@pytest.mark.parametrize("answer, expected", [
    ('"Cholezystektomie"', "Cholezystektomie"),
    ("Cholezystektomie.\nThe word means ...", "Cholezystektomie"),
    ("„Cholezystektomie“", "Cholezystektomie"),
    ("", "Cholezystextomie"),
])
def test_clean_answer(answer, expected):
    assert clean_answer(answer, fallback="Cholezystextomie") == expected


def test_correct_term_uses_field_in_prompt_and_skips_empty_text():
    client = FakeClient('"Cholezystektomie"')
    assert correct_term("Cholezystextomie", "Auftrag", client=client) == "Cholezystektomie"
    assert "'Auftrag'" in client.prompts[0]
    assert correct_term("  ", "Auftrag", client=client) == "  "
    assert len(client.prompts) == 1
