"""Deterministic text normalization shared by vocabulary and subcorpus stages."""

from __future__ import annotations

import re
import unicodedata

_WHITESPACE_RE = re.compile(r"\s+")
_QUOTE_TRANSLATION = str.maketrans("", "", "\"“”")


def normalize_text(value: object) -> str:
    """Normalize text for fuzzy lexical matching.

    This intentionally stays conservative: it trims, Unicode-normalizes,
    case-folds, and collapses whitespace. The subcorpus stage should apply the
    same function to document text before rapidfuzz-style matching.
    """

    if value is None:
        return ""
    text = unicodedata.normalize("NFKC", str(value))
    text = text.translate(_QUOTE_TRANSLATION)
    text = text.strip().casefold()
    return _WHITESPACE_RE.sub(" ", text)


def normalize_observed_form(value: object) -> str:
    """Clean a surface form while preserving its case for inspection."""

    if value is None:
        return ""
    text = unicodedata.normalize("NFKC", str(value)).strip()
    return _WHITESPACE_RE.sub(" ", text)


def remove_unmatched_parentheses(value: object) -> str:
    """Remove parenthesis characters that do not have a matching partner."""

    text = normalize_observed_form(value)
    open_positions: list[int] = []
    remove_positions: set[int] = set()

    for index, char in enumerate(text):
        if char == "(":
            open_positions.append(index)
        elif char == ")":
            if open_positions:
                open_positions.pop()
            else:
                remove_positions.add(index)

    remove_positions.update(open_positions)
    cleaned = "".join(char for index, char in enumerate(text) if index not in remove_positions)
    return normalize_observed_form(cleaned)


def strip_extraction_quotes(value: object) -> str:
    """Remove common quote wrappers produced by tuple extraction prompts."""

    text = normalize_observed_form(value)
    while len(text) >= 2 and text[0] == text[-1] and text[0] in {"'", '"'}:
        text = normalize_observed_form(text[1:-1])
    return normalize_observed_form(text.strip(" \t\r\n'\"“”‘’"))
