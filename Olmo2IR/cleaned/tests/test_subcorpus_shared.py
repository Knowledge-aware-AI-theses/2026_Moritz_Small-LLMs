from __future__ import annotations

import gzip
import importlib.util
import json
import sys
import tempfile
import unittest
from pathlib import Path

from olmo2ir.pipeline_utils import load_vocabulary_terms, split_sentences


ROOT = Path(__file__).resolve().parents[1]
TOPIC_SYNTACTIC_FILTER = ROOT / "03_subcorpus" / "topic_syntactic_filter.py"

spec = importlib.util.spec_from_file_location("topic_syntactic_filter", TOPIC_SYNTACTIC_FILTER)
topic_syntactic_filter = importlib.util.module_from_spec(spec)
assert spec.loader is not None
sys.modules["topic_syntactic_filter"] = topic_syntactic_filter
spec.loader.exec_module(topic_syntactic_filter)


class SubcorpusSharedTests(unittest.TestCase):
    def require_parquet_stack(self) -> None:
        try:
            import pyarrow  # noqa: F401
        except ImportError:
            self.skipTest("pyarrow is required for subcorpus integration tests")

    def test_boundary_matcher_does_not_match_inside_words(self) -> None:
        matcher = topic_syntactic_filter.BoundaryMatcher(["east"])
        self.assertEqual(dict(matcher.matches("beast")), {})
        self.assertEqual(dict(matcher.matches("east.")), {"east": 1})
        self.assertEqual(dict(matcher.matches("near east coast")), {"east": 1})

    def test_split_sentences_keeps_offsets(self) -> None:
        text = " First sentence. Second sentence!"
        spans = split_sentences(text)
        self.assertEqual(spans[0], (1, 16, "First sentence."))
        self.assertEqual(spans[1], (17, 33, "Second sentence!"))

    def test_load_vocabulary_terms_prefers_frequency_filtered_schema(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            vocab_path = Path(tmpdir) / "query_entities_frequency_filtered.jsonl"
            vocab_path.write_text(
                "\n".join(
                    [
                        json.dumps(
                            {
                                "search_normalized": "book",
                                "post_filter_search_normalized": "",
                                "keep_after_frequency_filter": False,
                            }
                        ),
                        json.dumps(
                            {
                                "search_normalized": "babylon",
                                "post_filter_search_normalized": "babylon",
                                "keep_after_frequency_filter": True,
                            }
                        ),
                        json.dumps(
                            {
                                "search_normalized": "west",
                                "post_filter_search_normalized": "",
                                "keep_for_subcorpus": True,
                                "keep_after_frequency_filter": False,
                            }
                        ),
                    ]
                )
                + "\n",
                encoding="utf-8",
            )

            self.assertEqual(load_vocabulary_terms(vocab_path), ["babylon"])

    def test_load_vocabulary_terms_still_accepts_base_schema(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            vocab_path = Path(tmpdir) / "query_entities.jsonl"
            vocab_path.write_text(
                "\n".join(
                    [
                        json.dumps({"search_normalized": "babylon", "keep_for_subcorpus": True}),
                        json.dumps({"search_normalized": "the", "keep_for_subcorpus": False}),
                    ]
                )
                + "\n",
                encoding="utf-8",
            )

            self.assertEqual(load_vocabulary_terms(vocab_path), ["babylon"])

    def test_topic_syntactic_process_shard_writes_unified_schema_columns(self) -> None:
        self.require_parquet_stack()
        import pyarrow.parquet as pq

        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            input_root = root / "input"
            output_dir = root / "output"
            shard = input_root / "data" / "wiki" / "tiny.json.gz"
            shard.parent.mkdir(parents=True)
            with gzip.open(shard, "wt", encoding="utf-8") as f:
                f.write(
                    json.dumps(
                        {
                            "id": "source-1",
                            "metadata": {"url": "https://example.test/babylon"},
                            "text": "Babylon rose. This sentence has no entity.",
                        }
                    )
                    + "\n"
                )

            topic_map = root / "topics.json"
            topic_map.write_text(json.dumps({"history": ["babylon"]}), encoding="utf-8")
            config = {
                "input_root": str(input_root),
                "output_dir": str(output_dir),
                "fasttext_model": None,
                "keyword_topic_map": str(topic_map),
                "top_k": 1,
                "min_score": 0.0,
                "rows_per_file": 100,
                "max_docs_per_shard": None,
            }
            mapping = {
                "wiki": {
                    "split": "train",
                    "text_column": "text",
                    "source_doc_id_column": "id",
                    "metadata_columns": "id,metadata",
                }
            }
            topic_syntactic_filter.init_worker(config, mapping, ["history"], ["babylon"])
            summary = topic_syntactic_filter.process_shard(str(shard))

            self.assertEqual(summary["status"], "complete")
            self.assertEqual(summary["topic_retained"], 1)
            self.assertEqual(summary["docs_matched"], 1)

            document_path = next((output_dir / "documents").glob("*.parquet"))
            sentence_path = next((output_dir / "sentences").glob("*.parquet"))
            document_rows = pq.read_table(document_path).to_pylist()
            sentence_rows = pq.read_table(sentence_path).to_pylist()

            self.assertEqual(document_rows[0]["retention_path"], "topic_lexical")
            self.assertEqual(document_rows[0]["target_topics"], ["history"])
            self.assertIn("source-1", document_rows[0]["metadata_json"])
            self.assertEqual(document_rows[0]["match_counts"], '{"babylon": 1}')
            self.assertEqual(document_rows[0]["match_counts_json"], '{"babylon": 1}')
            self.assertIn("match_counts", sentence_rows[0])
            self.assertIn("match_counts_json", sentence_rows[0])


if __name__ == "__main__":
    unittest.main()
