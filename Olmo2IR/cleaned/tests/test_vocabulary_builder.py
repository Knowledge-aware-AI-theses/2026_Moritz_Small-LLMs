from __future__ import annotations

import importlib.util
import json
import os
import sys
import tempfile
import unittest
from argparse import Namespace
from pathlib import Path

from olmo2ir.normalization import (
    normalize_text,
    remove_unmatched_parentheses,
    strip_extraction_quotes,
)

os.environ.setdefault("ARROW_USER_SIMD_LEVEL", "none")


ROOT = Path(__file__).resolve().parents[1]
BUILD_VOCABULARY = ROOT / "02_vocabulary" / "build_vocabulary.py"

spec = importlib.util.spec_from_file_location("build_vocabulary", BUILD_VOCABULARY)
build_vocabulary = importlib.util.module_from_spec(spec)
assert spec.loader is not None
sys.modules["build_vocabulary"] = build_vocabulary
spec.loader.exec_module(build_vocabulary)


class FakeToken:
    def __init__(self, text: str) -> None:
        self.text = text
        self.pos_ = {
            "of": "ADP",
            "the": "DET",
        }.get(text, "NOUN")
        self.is_space = False
        self.is_punct = False


def fake_nlp(text: str) -> list[FakeToken]:
    return [FakeToken(token) for token in text.split()]


class VocabularyBuilderTests(unittest.TestCase):
    def test_normalize_text_for_shared_matching(self) -> None:
        self.assertEqual(normalize_text("  The  Hanging Gardens  "), "the hanging gardens")

    def test_strip_extraction_quotes_handles_unbalanced_prompt_quotes(self) -> None:
        self.assertEqual(
            strip_extraction_quotes("'the \"Hanging Gardens of Babylon"),
            "the \"Hanging Gardens of Babylon",
        )

    def test_remove_unmatched_parentheses(self) -> None:
        self.assertEqual(remove_unmatched_parentheses("zara ("), "zara")
        self.assertEqual(remove_unmatched_parentheses("zara (person)"), "zara (person)")
        self.assertEqual(remove_unmatched_parentheses("zara )"), "zara")

    def test_only_linked_suffix_entities_are_shortened(self) -> None:
        self.assertEqual(
            build_vocabulary.shortened_entity(
                "the hanging gardens of babylon",
                {"babylon"},
                build_vocabulary.content_token_infos(fake_nlp("the hanging gardens of babylon")),
            ),
            ("the hanging gardens", "babylon"),
        )
        self.assertEqual(
            build_vocabulary.shortened_entity(
                "the hanging gardens",
                {"hanging gardens"},
                build_vocabulary.content_token_infos(fake_nlp("the hanging gardens")),
            ),
            ("the hanging gardens", None),
        )
        self.assertEqual(
            build_vocabulary.shortened_entity(
                "near east",
                {"east"},
                build_vocabulary.content_token_infos(fake_nlp("near east")),
            ),
            ("near east", None),
        )

    def test_suffix_shortening_uses_membership_lookup_not_entity_iteration(self) -> None:
        class MembershipOnlyEntities:
            def __contains__(self, item: str) -> bool:
                return item == "babylon"

            def __iter__(self):
                raise AssertionError("suffix shortening should not iterate over all entities")

        self.assertEqual(
            build_vocabulary.shortened_entity(
                "the hanging gardens of babylon",
                MembershipOnlyEntities(),
                build_vocabulary.content_token_infos(fake_nlp("the hanging gardens of babylon")),
            ),
            ("the hanging gardens", "babylon"),
        )

    def test_stopword_only_terms_are_not_used_for_subcorpus_vocab(self) -> None:
        self.assertIn("the", build_vocabulary.STOPWORDS)
        self.assertTrue(build_vocabulary.is_stopword_only("the"))
        self.assertTrue(build_vocabulary.is_stopword_only("of the"))
        self.assertFalse(build_vocabulary.is_stopword_only("the hanging gardens"))
        self.assertEqual(build_vocabulary.strip_leading_stopwords("the arabian peninsula"), "arabian peninsula")
        self.assertEqual(build_vocabulary.strip_trailing_fragments("book of daniel in the"), "book of daniel")
        self.assertEqual(
            build_vocabulary.strip_trailing_fragments(
                build_vocabulary.strip_leading_stopwords("the book of daniel in the")
            ),
            "book of daniel",
        )

    def test_build_query_entity_vocabulary_uses_only_query_entities(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            fact_path = Path(tmp) / "facts.jsonl"
            second_fact_path = Path(tmp) / "other_run.jsonl"
            records = [
                {
                    "query_entity": "The Hanging Gardens of Babylon (",
                    "sentence": "Babylon should not add another row",
                    "nes": ["Mesopotamia"],
                },
                {"query_entity": "Babylon", "sentence": "y", "nes": ["Tower of Babel"]},
                {"query_entity": "The", "sentence": "stopword entity"},
                {"query_entity": "The Arabian Peninsula", "sentence": "leading article"},
                {"query_entity": "The Book", "sentence": "leading stopword"},
                {"query_entity": "The Book of Daniel in the", "sentence": "trailing fragment"},
            ]
            fact_path.write_text(
                "".join(json.dumps(record) + "\n" for record in records),
                encoding="utf-8",
            )
            second_fact_path.write_text(
                json.dumps({"query_entity": "Babylon", "sentence": "duplicate from another run"}) + "\n",
                encoding="utf-8",
            )

            vocab = build_vocabulary.build_query_entity_vocabulary(
                [fact_path, second_fact_path],
                nlp=fake_nlp,
            )
            by_search = {row["search_normalized"]: row for row in vocab.to_dict(orient="records")}

        self.assertEqual(
            set(by_search),
            {"arabian peninsula", "babylon", "book", "book of daniel", "hanging gardens"},
        )
        self.assertEqual(by_search["babylon"]["frequency"], 2)
        self.assertEqual(
            by_search["hanging gardens"]["source_query_entities"],
            ["the hanging gardens of babylon"],
        )

    def test_missing_query_entity_column_fails_visibly(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            fact_path = Path(tmp) / "facts.jsonl"
            fact_path.write_text(json.dumps({"sentence": "missing entity"}) + "\n", encoding="utf-8")

            with self.assertRaisesRegex(ValueError, "query_entity"):
                build_vocabulary.build_query_entity_vocabulary([fact_path])

    def test_missing_input_file_fails_visibly(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaisesRegex(FileNotFoundError, "Fact JSONL input does not exist"):
                build_vocabulary.read_query_entities([Path(tmp) / "missing.jsonl"])

    def test_fact_inputs_can_discover_jsonl_files_from_directory(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            first = tmp_path / "first.jsonl"
            second = tmp_path / "second.jsonl"
            ignored = tmp_path / "notes.txt"
            first.write_text("{}\n", encoding="utf-8")
            second.write_text("{}\n", encoding="utf-8")
            ignored.write_text("ignore me\n", encoding="utf-8")

            paths = build_vocabulary.fact_inputs(
                Namespace(inputs=None, input_dir=str(tmp_path), input_glob="*.jsonl")
            )

        self.assertEqual(paths, [first, second])

    def test_fact_inputs_defaults_to_standard_input_data_dir(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            fact_path = tmp_path / "facts.jsonl"
            fact_path.write_text("{}\n", encoding="utf-8")
            original_default = build_vocabulary.DEFAULT_INPUT_DIR
            build_vocabulary.DEFAULT_INPUT_DIR = tmp_path
            try:
                paths = build_vocabulary.fact_inputs(
                    Namespace(inputs=None, input_dir=None, input_glob="*.jsonl")
                )
            finally:
                build_vocabulary.DEFAULT_INPUT_DIR = original_default

        self.assertEqual(paths, [fact_path])


if __name__ == "__main__":
    unittest.main()
