"""Shared English stopword helpers."""

from __future__ import annotations

from spacy.lang.en.stop_words import STOP_WORDS as SPACY_STOP_WORDS

from olmo2ir.normalization import normalize_text


STOPWORDS = frozenset(
    normalized
    for word in SPACY_STOP_WORDS
    if (normalized := normalize_text(word))
)
STOPWORD_SOURCE = "spacy.lang.en.stop_words.STOP_WORDS"
