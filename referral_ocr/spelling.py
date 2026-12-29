"""Correct OCR errors in medical terms with an LLM (any OpenAI-compatible API).

Default: NVIDIA's hosted Mistral-NeMo-Minitron 8B. The key is read from NVIDIA_API_KEY.
"""

from __future__ import annotations

import os

DEFAULT_BASE_URL = "https://integrate.api.nvidia.com/v1"
DEFAULT_MODEL = "nvidia/mistral-nemo-minitron-8b-8k-instruct"

PROMPT = (
    "The following German word or phrase from the field '{field}' of a medical referral form was read "
    "by OCR and may contain recognition errors: {text}\n"
    "Reply with the correctly spelled German medical term only, without explanation and without translating."
)


def make_client(base_url: str = DEFAULT_BASE_URL, api_key: str | None = None):
    from openai import OpenAI

    key = api_key or os.environ.get("NVIDIA_API_KEY")
    if not key:
        raise RuntimeError("set NVIDIA_API_KEY (never put the key in the code)")
    return OpenAI(base_url=base_url, api_key=key)


def clean_answer(answer: str, fallback: str) -> str:
    """First line of the answer without quotes or a trailing full stop; the input if empty."""
    first = (answer or "").strip().splitlines()[0] if (answer or "").strip() else ""
    first = first.strip().strip("\"'„“”«»").rstrip(".").strip()
    return first or fallback


def correct_term(text: str, field: str, client=None, model: str = DEFAULT_MODEL) -> str:
    if not text.strip():
        return text
    client = client or make_client()
    response = client.chat.completions.create(
        model=model,
        messages=[{"role": "user", "content": PROMPT.format(field=field, text=text)}],
        temperature=0.2,
        max_tokens=64,
    )
    return clean_answer(response.choices[0].message.content, fallback=text)
