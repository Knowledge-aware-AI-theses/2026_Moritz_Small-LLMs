from __future__ import annotations

import importlib.util
import sys
import unittest
from pathlib import Path

import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
BUILD_VOCABULARY = ROOT / "02_vocabulary" / "build_vocabulary.py"

spec = importlib.util.spec_from_file_location("build_vocabulary", BUILD_VOCABULARY)
build_vocabulary = importlib.util.module_from_spec(spec)
assert spec.loader is not None
sys.modules["build_vocabulary_spacy_tests"] = build_vocabulary
spec.loader.exec_module(build_vocabulary)


class FakeToken:
    def __init__(self, text: str) -> None:
        self.text = text
        self.lemma_ = {
            "addresses": "address",
            "describes": "describe",
            "established": "establish",
            "includes": "include",
        }.get(text, text)
        self.pos_ = "VERB" if text in {"addresses", "describes", "established", "includes"} else "NOUN"
        self.is_space = False
        self.is_punct = False


def fake_nlp(text: str) -> list[FakeToken]:
    return [FakeToken(token) for token in text.split()]


class SpacyVocabularyFilterTests(unittest.TestCase):
    def test_truncates_predicate_fragments(self) -> None:
        self.assertEqual(
            build_vocabulary.truncate_doc_at_predicate_fragment(
                "book of jeremiah addresses",
                fake_nlp("book of jeremiah addresses"),
            ),
            ("book of jeremiah", "addresses"),
        )
        self.assertEqual(
            build_vocabulary.truncate_doc_at_predicate_fragment(
                "achaemenid empire established",
                fake_nlp("achaemenid empire established"),
            ),
            ("achaemenid empire", "established"),
        )

    def test_filters_subsumed_terms_then_deduplicates(self) -> None:
        df = pd.DataFrame(
            [
                {
                    "search_normalized": "pergamon",
                    "search_entity": "pergamon",
                    "frequency": 1,
                    "source_query_entities": ["pergamon"],
                    "observed_forms": ["Pergamon"],
                    "shortened_source_entities": [],
                    "removed_suffix_entities": [],
                },
                {
                    "search_normalized": "pergamon altar",
                    "search_entity": "pergamon altar",
                    "frequency": 1,
                    "source_query_entities": ["pergamon altar"],
                    "observed_forms": ["Pergamon Altar"],
                    "shortened_source_entities": [],
                    "removed_suffix_entities": [],
                },
                {
                    "search_normalized": "temple",
                    "search_entity": "temple",
                    "frequency": 1,
                    "source_query_entities": ["temple"],
                    "observed_forms": ["Temple"],
                    "shortened_source_entities": [],
                    "removed_suffix_entities": [],
                },
                {
                    "search_normalized": "book of jeremiah addresses",
                    "search_entity": "book of jeremiah addresses",
                    "frequency": 1,
                    "source_query_entities": ["book of jeremiah addresses"],
                    "observed_forms": ["Book of Jeremiah addresses"],
                    "shortened_source_entities": [],
                    "removed_suffix_entities": [],
                },
                {
                    "search_normalized": "book of jeremiah",
                    "search_entity": "book of jeremiah",
                    "frequency": 1,
                    "source_query_entities": ["book of jeremiah"],
                    "observed_forms": ["Book of Jeremiah"],
                    "shortened_source_entities": [],
                    "removed_suffix_entities": [],
                },
            ]
        )

        filtered = build_vocabulary.filter_vocabulary(df, fake_nlp)
        terms = set(filtered["search_normalized"])

        self.assertEqual(terms, {"book of jeremiah", "pergamon", "temple"})
        jeremiah = filtered[filtered["search_normalized"] == "book of jeremiah"].iloc[0]
        self.assertEqual(jeremiah["frequency"], 2)
        self.assertIn("addresses", jeremiah["spacy_removed_predicates"])


if __name__ == "__main__":
    unittest.main()
