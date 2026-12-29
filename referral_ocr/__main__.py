"""Command line: python -m referral_ocr form.jpg [--method template|lines] [--spellcheck] [--out data.json]"""

from __future__ import annotations

import argparse
import json
import sys

from .lines import doctr_lines, parse_lines
from .template import extract_fields

SPELLCHECK_FIELDS = ("Diagnose", "Auftrag")


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(prog="referral_ocr", description="Read the fields of a German referral form (Muster 6).")
    parser.add_argument("image")
    parser.add_argument("--method", choices=["template", "lines"], default="template")
    parser.add_argument("--spellcheck", action="store_true", help="correct Diagnose and Auftrag with an LLM (needs NVIDIA_API_KEY)")
    parser.add_argument("--out", help="write the fields to this JSON file")
    args = parser.parse_args(argv)

    fields = extract_fields(args.image) if args.method == "template" else parse_lines(doctr_lines(args.image))
    if args.spellcheck:
        from .spelling import correct_term, make_client

        client = make_client()
        for name in SPELLCHECK_FIELDS:
            if fields.get(name):
                fields[name] = correct_term(fields[name], name, client=client)

    text = json.dumps(fields, ensure_ascii=False, indent=2)
    if args.out:
        with open(args.out, "w", encoding="utf-8") as f:
            f.write(text + "\n")
    print(text)
    return 0


if __name__ == "__main__":
    sys.exit(main())
