from __future__ import annotations

import importlib.util
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np


ROOT = Path(__file__).resolve().parents[1]


def load_module(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Could not load {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


build_index = load_module("tracing_build_index", ROOT / "04_index" / "build_index.py")
build_semantic_index = load_module(
    "tracing_build_semantic_index",
    ROOT / "04_index" / "build_semantic_index.py",
)
precompute_tfidf = load_module(
    "tracing_precompute_tfidf",
    ROOT / "05_tracing" / "precompute_tfidf_representations.py",
)
precompute_kgram = load_module(
    "tracing_precompute_kgram",
    ROOT / "05_tracing" / "precompute_kgram_representations.py",
)
precompute_semantic = load_module(
    "tracing_precompute_semantic",
    ROOT / "05_tracing" / "precompute_semantic_representations.py",
)
lexical_search = load_module("lexical_search", ROOT / "05_tracing" / "lexical_search.py")
trace_direct = load_module("tracing_trace_direct", ROOT / "05_tracing" / "trace_direct.py")
trace_fuzzy = load_module("tracing_trace_fuzzy", ROOT / "05_tracing" / "trace_fuzzy.py")
trace_semantic = load_module("tracing_trace_semantic", ROOT / "05_tracing" / "trace_semantic.py")
create_evaluation_jsonl = load_module(
    "tracing_create_evaluation_jsonl",
    ROOT / "05_tracing" / "create_evaluation_jsonl.py",
)
tracing_common = sys.modules["tracing_common"]


def write_parquet(rows: list[dict[str, object]], path: Path) -> None:
    import pyarrow as pa
    import pyarrow.parquet as pq

    path.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(pa.Table.from_pylist(rows), path, compression="zstd")


def read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


class TracingTests(unittest.TestCase):
    def test_candidate_selection_cutoff_fraction(self) -> None:
        self.assertEqual(lexical_search.candidate_count_for_fraction(0, 1.0), 0)
        self.assertEqual(lexical_search.candidate_count_for_fraction(10, 0.0), 0)
        self.assertEqual(lexical_search.candidate_count_for_fraction(10, 0.1), 1)
        self.assertEqual(lexical_search.candidate_count_for_fraction(149, 0.1), 15)
        self.assertEqual(lexical_search.candidate_count_for_fraction(149, 1.0), 149)
        with self.assertRaises(ValueError):
            lexical_search.candidate_count_for_fraction(10, -0.1)

    def test_resolved_term_counts_can_ignore_kgram_scores_for_bm25(self) -> None:
        matches = [
            {"matched_term": "babylon", "query_tf": 1, "score": 0.5},
            {"matched_term": "garden", "query_tf": 2, "score": 0.25},
        ]

        self.assertEqual(
            lexical_search.resolved_term_counts(matches),
            {"babylon": 0.5, "garden": 0.5},
        )
        self.assertEqual(
            lexical_search.resolved_term_counts(matches, weight_by_score=False),
            {"babylon": 1.0, "garden": 2.0},
        )

    def test_query_context_derives_source_dataset_for_legacy_rows(self) -> None:
        context = tracing_common.query_context(
            {
                "query_sentence_id": "qs_1",
                "query_text": "Babylon gardens were ancient.",
                "query_entity": "Babylon",
                "source_file": "02_vocabulary/topicClassificationInputData/expRelDet7B.jsonl",
                "source_record_line": 12,
                "source_record_index": 11,
                "source_sentence_index": 3,
                "sentence_sha256": "abc",
            }
        )

        self.assertEqual(context["source_dataset"], "expRelDet7B")

    def test_query_term_counts_can_drop_spacy_stopwords(self) -> None:
        raw_counts = tracing_common.query_term_counts("The Babylon gardens were ancient.")
        filtered_counts = tracing_common.query_term_counts(
            "The Babylon gardens were ancient.",
            drop_stopwords=True,
        )

        self.assertIn("were", raw_counts)
        self.assertEqual(filtered_counts, {"babylon": 1, "gardens": 1, "ancient": 1})

    def test_candidate_metadata_joins_qualify_doc_id(self) -> None:
        with mock.patch.object(
            lexical_search,
            "relation_exists",
            side_effect=lambda _con, relation: relation in {"sentences", "document_provenance"},
        ):
            _sentence_select, sentence_join, _provenance_select, provenance_join = (
                lexical_search.candidate_metadata_sql(object())
            )

        self.assertEqual(sentence_join, "LEFT JOIN sentences s ON scored.sentence_id = s.sentence_id")
        self.assertEqual(provenance_join, "LEFT JOIN document_provenance dp ON scored.doc_id = dp.doc_id")

    def test_evaluation_jsonl_preserves_fact_rows_with_top_three_matches(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            facts_dir = root / "facts"
            trace_dir = root / "traces"
            output_file = root / "evaluation.jsonl"
            facts_dir.mkdir()
            trace_dir.mkdir()
            facts_path = facts_dir / "facts.jsonl"
            facts_path.write_text(
                json.dumps(
                    {
                        "query_entity": "Babylon",
                        "depth": 0,
                        "sentence": "Babylon gardens were ancient.",
                        "triples": [{"subject": "babylon", "predicate": "had", "object": "gardens"}],
                    }
                )
                + "\n"
                + json.dumps(
                    {
                        "query_entity": "Nineveh",
                        "depth": 1,
                        "sentences": [
                            "Nineveh was an Assyrian city.",
                            "Nineveh had city walls.",
                        ],
                        "metadata": {"source": "synthetic"},
                    }
                )
                + "\n",
                encoding="utf-8",
            )
            query_rows, _stats = tracing_common.load_query_sentences([facts_path])
            query_ids = [row["query_sentence_id"] for row in query_rows]

            direct_rows = []
            sparse_rows = []
            for query_number, query_id in enumerate(query_ids, start=1):
                direct_rows.append(
                    {
                        "query_sentence_id": query_id,
                        "matches": {
                            "direct": [
                                {
                                    "rank": rank,
                                    "score": 10.0 - rank,
                                    "candidate_sentence_id": f"d{query_number}-{rank}",
                                    "candidate_sentence_text": f"direct match {query_number}-{rank}",
                                    "candidate_doc_id": f"doc-{rank}",
                                }
                                for rank in range(1, 5)
                            ]
                        },
                    }
                )
                sparse_rows.append(
                    {
                        "query_sentence_id": query_id,
                        "matches": {
                            "sparse_kgram": [
                                {
                                    "rank": 1,
                                    "score": 3.0,
                                    "candidate_sentence_id": f"s{query_number}-1",
                                    "candidate_sentence_text": f"sparse match {query_number}-1",
                                }
                            ]
                        },
                    }
                )
            (trace_dir / "direct_sentence_traces.jsonl").write_text(
                "\n".join(json.dumps(row) for row in direct_rows) + "\n",
                encoding="utf-8",
            )
            (trace_dir / "sparse_kgram_sentence_traces.jsonl").write_text(
                "\n".join(json.dumps(row) for row in sparse_rows) + "\n",
                encoding="utf-8",
            )

            with mock.patch.object(
                sys,
                "argv",
                [
                    "create_evaluation_jsonl.py",
                    "--input-dir",
                    str(facts_dir),
                    "--trace",
                    str(trace_dir / "direct_sentence_traces.jsonl"),
                    "--trace",
                    str(trace_dir / "sparse_kgram_sentence_traces.jsonl"),
                    "--output-file",
                    str(output_file),
                ],
            ):
                create_evaluation_jsonl.main()

            rows = read_jsonl(output_file)
            self.assertEqual(len(rows), 3)
            self.assertEqual(rows[0]["query_entity"], "Babylon")
            self.assertEqual(rows[0]["triples"][0]["predicate"], "had")
            self.assertEqual(rows[1]["sentence"], "Nineveh was an Assyrian city.")
            self.assertEqual(rows[1]["source_sentence_index"], 0)
            self.assertEqual(set(rows[0]["top_matches_by_method"]), {"direct", "sparse_kgram"})
            self.assertEqual(len(rows[0]["top_matches_by_method"]["direct"]), 3)
            self.assertEqual(
                rows[0]["top_matches_by_method"]["direct"][0]["sentence"],
                "direct match 1-1",
            )
            self.assertEqual(
                rows[2]["top_matches_by_method"]["sparse_kgram"][0]["sentence"],
                "sparse match 3-1",
            )
            manifest = json.loads(
                output_file.with_suffix(output_file.suffix + ".manifest.json").read_text(
                    encoding="utf-8"
                )
            )
            self.assertEqual(manifest["methods"], ["direct", "sparse_kgram"])
            self.assertEqual(manifest["output_rows"], 3)

    def require_parquet_stack(self) -> None:
        try:
            import duckdb  # noqa: F401
            import pyarrow  # noqa: F401
        except ImportError:
            self.skipTest("duckdb and pyarrow are required for tracing integration tests")

    def test_precomputes_and_traces_each_method_separately(self) -> None:
        self.require_parquet_stack()

        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            subcorpus_dir = root / "subcorpus"
            index_dir = root / "index"
            semantic_dir = index_dir / "semantic_sentence_index"
            tfidf_dir = root / "tfidf"
            kgram_dir = root / "kgram"
            semantic_rep_dir = root / "semantic_reps"
            direct_trace_dir = root / "direct_trace"
            direct_cache_dir = root / "direct_cache"
            fuzzy_trace_dir = root / "fuzzy_trace"
            semantic_trace_dir = root / "semantic_trace"
            facts_dir = root / "facts"
            facts_dir.mkdir()

            write_parquet(
                [
                    {
                        "doc_id": "d1",
                        "text": "Babylon gardens were ancient.",
                        "subset": "wiki",
                        "source_doc_id": "wiki-1",
                        "retention_path": "lexical",
                    },
                    {
                        "doc_id": "d2",
                        "text": "Python code runs.",
                        "subset": "wiki",
                        "source_doc_id": "wiki-2",
                        "retention_path": "semantic_rescue",
                    },
                    {
                        "doc_id": "d3",
                        "text": "Babylon legends persisted.",
                        "subset": "wiki",
                        "source_doc_id": "wiki-3",
                        "retention_path": "lexical",
                    },
                ],
                subcorpus_dir / "documents" / "part-000.parquet",
            )
            write_parquet(
                [
                    {
                        "sentence_id": "s1",
                        "doc_id": "d1",
                        "sentence_index": 0,
                        "sentence_text": "Babylon gardens were ancient.",
                    },
                    {
                        "sentence_id": "s2",
                        "doc_id": "d2",
                        "sentence_index": 0,
                        "sentence_text": "Python code runs.",
                    },
                    {
                        "sentence_id": "s3",
                        "doc_id": "d3",
                        "sentence_index": 0,
                        "sentence_text": "Babylon legends persisted.",
                    },
                ],
                subcorpus_dir / "sentences" / "part-000.parquet",
            )
            write_parquet(
                [
                    {"term": "babylon", "sentence_id": "s1", "doc_id": "d1", "tf": 1},
                    {"term": "gardens", "sentence_id": "s1", "doc_id": "d1", "tf": 1},
                    {"term": "were", "sentence_id": "s1", "doc_id": "d1", "tf": 1},
                    {"term": "ancient", "sentence_id": "s1", "doc_id": "d1", "tf": 1},
                    {"term": "python", "sentence_id": "s2", "doc_id": "d2", "tf": 1},
                    {"term": "code", "sentence_id": "s2", "doc_id": "d2", "tf": 1},
                    {"term": "runs", "sentence_id": "s2", "doc_id": "d2", "tf": 1},
                    {"term": "babylon", "sentence_id": "s3", "doc_id": "d3", "tf": 1},
                    {"term": "legends", "sentence_id": "s3", "doc_id": "d3", "tf": 1},
                    {"term": "persisted", "sentence_id": "s3", "doc_id": "d3", "tf": 1},
                ],
                subcorpus_dir / "sentence_postings" / "part-000.parquet",
            )

            build_index.build_index(
                subcorpus_dirs=[subcorpus_dir],
                output_dir=index_dir,
                duckdb_path=index_dir / "index.duckdb",
                partition_count=2,
                duckdb_threads=1,
            )
            with mock.patch.object(
                sys,
                "argv",
                [
                    "build_semantic_index.py",
                    "--index",
                    str(index_dir),
                    "--output-dir",
                    str(semantic_dir),
                    "--hash-dim",
                    "16",
                    "--batch-size",
                    "1",
                    "--duckdb-threads",
                    "1",
                ],
            ):
                build_semantic_index.main()

            (facts_dir / "facts.jsonl").write_text(
                json.dumps(
                    {
                        "query_entity": "Babylon",
                        "depth": 0,
                        "facts": "- This bullet block should not become a tracing query.",
                        "sentences": [
                            "Babylon gardens were ancient.",
                            "Bablyon legends persisted.",
                        ],
                    }
                )
                + "\n",
                encoding="utf-8",
            )

            with mock.patch.object(
                sys,
                "argv",
                [
                    "precompute_tfidf_representations.py",
                    "--input-dir",
                    str(facts_dir),
                    "--output-dir",
                    str(tfidf_dir),
                ],
            ):
                precompute_tfidf.main()
            with mock.patch.object(
                sys,
                "argv",
                [
                    "precompute_kgram_representations.py",
                    "--input-dir",
                    str(facts_dir),
                    "--output-dir",
                    str(kgram_dir),
                ],
            ):
                precompute_kgram.main()
            with mock.patch.object(
                sys,
                "argv",
                [
                    "precompute_semantic_representations.py",
                    "--input-dir",
                    str(facts_dir),
                    "--hash-dim",
                    "16",
                    "--output-dir",
                    str(semantic_rep_dir),
                    "--batch-size",
                    "1",
                ],
            ):
                precompute_semantic.main()

            with mock.patch.object(
                sys,
                "argv",
                [
                    "trace_direct.py",
                    "--index",
                    str(index_dir),
                    "--representations-dir",
                    str(kgram_dir),
                    "--output-dir",
                    str(direct_trace_dir),
                    "--top-k",
                    "1",
                    "--duckdb-threads",
                    "1",
                    "--memory-limit",
                    "1GB",
                    "--cache-index",
                    "all",
                    "--cache-dir",
                    str(direct_cache_dir),
                    "--query-batch-size",
                    "2",
                ],
            ):
                trace_direct.main()
            with mock.patch.object(
                sys,
                "argv",
                [
                    "trace_fuzzy.py",
                    "--index",
                    str(index_dir),
                    "--representations-dir",
                    str(kgram_dir),
                    "--output-dir",
                    str(fuzzy_trace_dir),
                    "--top-k",
                    "1",
                    "--duckdb-threads",
                    "1",
                    "--memory-limit",
                    "1GB",
                ],
            ):
                trace_fuzzy.main()
            with mock.patch.object(
                sys,
                "argv",
                [
                    "trace_semantic.py",
                    "--semantic-index",
                    str(semantic_dir),
                    "--index",
                    str(index_dir),
                    "--representations-dir",
                    str(semantic_rep_dir),
                    "--output-dir",
                    str(semantic_trace_dir),
                    "--top-k",
                    "1",
                    "--score-chunk-size",
                    "1",
                    "--query-batch-size",
                    "2",
                    "--score-backend",
                    "numpy",
                    "--duckdb-threads",
                    "1",
                    "--memory-limit",
                    "1GB",
                ],
            ):
                trace_semantic.main()

            query_rows = read_jsonl(tfidf_dir / "query_sentences.jsonl")
            self.assertEqual(
                [row["query_text"] for row in query_rows],
                ["Babylon gardens were ancient.", "Bablyon legends persisted."],
            )
            self.assertTrue(all("vector_index" not in row for row in query_rows))

            kgram_query_rows = read_jsonl(kgram_dir / "query_sentences.jsonl")
            self.assertTrue(all("vector_index" not in row for row in kgram_query_rows))

            tfidf_rows = read_jsonl(tfidf_dir / "tfidf_representations.jsonl")
            self.assertEqual(len(tfidf_rows), 2)
            self.assertIn("babylon", tfidf_rows[0]["term_counts"])
            self.assertNotIn("were", tfidf_rows[0]["term_counts"])
            self.assertEqual(tfidf_rows[0]["token_count"], 3)

            kgram_rows = read_jsonl(kgram_dir / "kgram_representations.jsonl")
            self.assertNotIn("were", kgram_rows[0]["term_counts"])
            self.assertTrue(kgram_rows[0]["term_kgrams"])
            self.assertNotIn("resolved_query_terms", kgram_rows[1])
            self.assertNotIn("fuzzy_matches", kgram_rows[1])

            vectors = np.load(semantic_rep_dir / "query_vectors.npy")
            self.assertEqual(vectors.shape, (2, 16))
            semantic_query_rows = read_jsonl(semantic_rep_dir / "query_sentences.jsonl")
            self.assertEqual([row["vector_index"] for row in semantic_query_rows], [0, 1])

            direct_candidates = read_jsonl(direct_trace_dir / "direct_candidate_hits.jsonl")
            self.assertEqual({row["method"] for row in direct_candidates}, {"direct"})
            self.assertEqual(direct_candidates[0]["source_dataset"], "facts")
            self.assertEqual(direct_candidates[0]["source_file"], str((facts_dir / "facts.jsonl").resolve()))
            self.assertEqual(direct_candidates[0]["source_file_absolute"], str((facts_dir / "facts.jsonl").resolve()))
            self.assertEqual(direct_candidates[0]["source_record_line"], 1)
            self.assertEqual(direct_candidates[0]["source_sentence_index"], 0)
            self.assertEqual(direct_candidates[0]["candidate_sentence_id"], "s1")
            self.assertEqual(direct_candidates[0]["candidate_retention_path"], "lexical")
            typo_direct_hit = next(
                row for row in direct_candidates if row["query_text"] == "Bablyon legends persisted."
            )
            self.assertIn("babylon", typo_direct_hit["candidate_matched_terms"])

            fuzzy_candidates = read_jsonl(fuzzy_trace_dir / "fuzzy_candidate_hits.jsonl")
            self.assertEqual({row["method"] for row in fuzzy_candidates}, {"fuzzy"})
            self.assertTrue(
                any(
                    row["query_text"] == "Bablyon legends persisted."
                    and row["candidate_sentence_id"] == "s3"
                    for row in fuzzy_candidates
                )
            )

            semantic_candidates = read_jsonl(semantic_trace_dir / "semantic_candidate_hits.jsonl")
            self.assertEqual({row["method"] for row in semantic_candidates}, {"semantic"})
            self.assertEqual(semantic_candidates[0]["source_dataset"], "facts")

            direct_traces = read_jsonl(direct_trace_dir / "direct_sentence_traces.jsonl")
            fuzzy_traces = read_jsonl(fuzzy_trace_dir / "fuzzy_sentence_traces.jsonl")
            semantic_traces = read_jsonl(semantic_trace_dir / "semantic_sentence_traces.jsonl")
            self.assertEqual(len(direct_traces), 2)
            self.assertEqual(set(direct_traces[0]["matches"]), {"direct"})
            self.assertEqual(set(fuzzy_traces[0]["matches"]), {"fuzzy"})
            self.assertEqual(set(semantic_traces[0]["matches"]), {"semantic"})
            self.assertEqual(direct_traces[0]["matches"]["direct"][0]["candidate_sentence_id"], "s1")

            semantic_manifest = json.loads((semantic_rep_dir / "manifest.json").read_text(encoding="utf-8"))
            self.assertEqual(semantic_manifest["input_stats"]["query_sentences"], 2)
            self.assertEqual(semantic_manifest["vector_model"], "hash-dim-16")
            tfidf_manifest = json.loads((tfidf_dir / "manifest.json").read_text(encoding="utf-8"))
            kgram_manifest = json.loads((kgram_dir / "manifest.json").read_text(encoding="utf-8"))
            self.assertTrue(tfidf_manifest["stopword_filter"]["enabled"])
            self.assertTrue(kgram_manifest["stopword_filter"]["enabled"])
            direct_manifest = json.loads((direct_trace_dir / "manifest.json").read_text(encoding="utf-8"))
            fuzzy_manifest = json.loads((fuzzy_trace_dir / "manifest.json").read_text(encoding="utf-8"))
            semantic_trace_manifest = json.loads((semantic_trace_dir / "manifest.json").read_text(encoding="utf-8"))
            self.assertEqual(direct_manifest["duckdb_settings"]["memory_limit"], "1GB")
            self.assertEqual(direct_manifest["cache_index"]["posting_cache_relation"], "postings")
            self.assertEqual(direct_manifest["cache_index"]["posting_cache_layout"], "partitioned_duckdb_table")
            self.assertFalse(direct_manifest["bm25"]["cache_bm25_postings"])
            self.assertEqual(direct_manifest["query_batch_size"], 2)
            self.assertEqual(fuzzy_manifest["duckdb_settings"]["memory_limit"], "1GB")
            self.assertEqual(semantic_trace_manifest["duckdb_settings"]["memory_limit"], "1GB")
            self.assertEqual(semantic_trace_manifest["query_batch_size"], 2)
            self.assertEqual(semantic_trace_manifest["resolved_scorer"]["backend"], "numpy")


if __name__ == "__main__":
    unittest.main()
