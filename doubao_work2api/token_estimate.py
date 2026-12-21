"""Lightweight token-count estimates for upstreams without official usage.

The upstream Doubao Work chat endpoint does not report token usage. Token
counts shown to clients therefore have to be estimated locally. UTF-8 byte
lengths are a safe upper bound for output budgets, but they overstate real
model tokens by roughly 4-5x for mixed Chinese/English prompts and made DSH's
context meter jump to ~221k tokens for a ~47k-token request.

The heuristic below is intentionally simple and dependency-free:
* ASCII characters average about four characters per token.
* Non-ASCII characters (mostly CJK here) average about 0.67 tokens each,
  roughly 0.6-0.7 tokens per Chinese character for DeepSeek-style tokenizers.

These numbers are estimates, not billing-grade counts; callers must still
mark the reported usage as estimated.
"""
from __future__ import annotations

import math

_ASCII_CHARS_PER_TOKEN = 4.0
_NON_ASCII_TOKENS_PER_CHAR = 2.0 / 3.0


def estimate_text_tokens(text: str) -> int:
    """Return a token estimate for *text* (0 for empty input)."""
    if not isinstance(text, str):
        raise TypeError("text must be a string")
    if not text:
        return 0
    ascii_chars = sum(1 for character in text if ord(character) < 128)
    non_ascii_chars = len(text) - ascii_chars
    estimate = (
        ascii_chars / _ASCII_CHARS_PER_TOKEN
        + non_ascii_chars * _NON_ASCII_TOKENS_PER_CHAR
    )
    return max(1, math.ceil(estimate))
