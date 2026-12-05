from __future__ import annotations

import importlib.util
import json
import sys
import tempfile
import unittest
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
FILTER_COMMON_VOCABULARY = ROOT / "02_vocabulary" / "filter_common_vocabulary.py"

spec = importlib.util.spec_from_file_location("filter_common_vocabulary", FILTER_COMMON_VOCABULARY)
filter_common_vocabulary = importlib.util.module_from_spec(spec)
assert spec.loader is not None
sys.modules["filter_common_vocabulary"] = filter_common_vocabulary
spec.loader.exec_module(filter_common_vocabulary)


class CommonVocabularyFilterTests(unittest.TestCase):
    def test_frequency_filter_keeps_rows_inspectable(self) -> None:
        scores = {
            "book": 5.6,
            "babylon": 3.4,
            "new york": 5.7,
            "new": 6.0,
            "york": 5.1,
            "the": 7.7,
        }
        rows = [
            {"search_normalized": "book", "keep_for_subcorpus": True},
            {"search_normalized": "babylon", "keep_for_subcorpus": True},
            {"search_normalized": "new york", "keep_for_subcorpus": True},
            {"search_normalized": "the", "keep_for_subcorpus": False},
        ]

        annotated = list(
            filter_common_vocabulary.annotate_records(
                rows,
                scorer=lambda term: scores.get(term, 0.0),
                zipf_threshold=5.0,
            )
        )
        by_term = {row["search_normalized"]: row for row in annotated}

        self.assertTrue(by_term["book"]["frequency_filter_removed"])
        self.assertEqual(by_term["book"]["post_filter_search_normalized"], "")
        self.assertFalse(by_term["book"]["keep_after_frequency_filter"])
        self.assertFalse(by_term["babylon"]["frequency_filter_removed"])
        self.assertEqual(by_term["babylon"]["post_filter_search_normalized"], "babylon")
        self.assertTrue(by_term["babylon"]["keep_after_frequency_filter"])
        self.assertFalse(by_term["new york"]["frequency_filter_removed"])
        self.assertEqual(by_term["new york"]["wordfreq_max_token_zipf"], 6.0)
        self.assertFalse(by_term["the"]["keep_after_frequency_filter"])

    def test_multi_token_filter_is_explicit(self) -> None:
        row = {"search_normalized": "new york", "keep_for_subcorpus": True}

        annotated = filter_common_vocabulary.annotate_record(
            row,
            scorer=lambda term: 5.5,
            zipf_threshold=5.0,
            filter_multi_token=True,
        )

        self.assertTrue(annotated["frequency_filter_removed"])
        self.assertEqual(annotated["post_filter_search_normalized"], "")

    def test_jsonl_round_trip_and_malformed_failure(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            input_path = tmp_path / "vocab.jsonl"
            output_path = tmp_path / "filtered.jsonl"
            input_path.write_text(
                json.dumps({"search_normalized": "book", "keep_for_subcorpus": True}) + "\n",
                encoding="utf-8",
            )

            count = filter_common_vocabulary.write_jsonl(
                filter_common_vocabulary.annotate_records(
                    filter_common_vocabulary.read_jsonl(input_path),
                    scorer=lambda term: 6.0,
                    zipf_threshold=5.0,
                ),
                output_path,
            )

            self.assertEqual(count, 1)
            written = json.loads(output_path.read_text(encoding="utf-8"))
            self.assertTrue(written["frequency_filter_removed"])

            bad_path = tmp_path / "bad.jsonl"
            bad_path.write_text("{bad json}\n", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "Malformed JSON"):
                list(filter_common_vocabulary.read_jsonl(bad_path))


if __name__ == "__main__":
    unittest.main()
