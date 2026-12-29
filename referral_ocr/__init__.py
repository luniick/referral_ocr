"""Read the fields of German medical referral forms (Überweisungsschein, Muster 6) with OCR."""

from .lines import parse_lines
from .template import FIELD_REGIONS, extract_fields

__all__ = ["extract_fields", "parse_lines", "FIELD_REGIONS"]
