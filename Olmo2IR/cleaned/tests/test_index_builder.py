from __future__ import annotations

import importlib.util
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock


ROOT = Path(__file__).resolve().parents[1]
BUILD_INDEX = ROOT / "04_index" / "build_index.py"
BUILD_SEMANTIC_INDEX = ROOT / "04_index" / "build_semantic_index.py"
CREATE_STOPWORD_FILTERED_CATALOG = ROOT / "04_index" / "create_stopword_filtered_catalog.py"

spec = importlib.util.spec_from_file_location("build_index", BUILD_INDEX)
build_index = importlib.util.module_from_spec(spec)
assert spec.loader is not None
sys.modules["build_index"] = build_index
spec.loader.exec_module(build_index)

semantic_spec = importlib.util.spec_from_file_location("build_semantic_index", BUILD_SEMANTIC_INDEX)
build_semantic_index = importlib.util.module_from_spec(semantic_spec)
assert semantic_spec.loader is not None
sys.modules["build_semantic_index"] = build_semantic_index
semantic_spec.loader.exec_module(build_semantic_index)

stopword_catalog_spec = importlib.util.spec_from_file_location(
    "create_stopword_filtered_catalog",
    CREATE_STOPWORD_FILTERED_CATALOG,
)
create_stopword_filtered_catalog = importlib.util.module_from_spec(stopword_catalog_spec)
assert stopword_catalog_spec.loader is not None
sys.modules["create_stopword_filtered_catalog"] = create_stopword_filtered_catalog
stopword_catalog_spec.loader.exec_module(create_stopword_filtered_catalog)


def write_parquet(rows: list[dict[str, object]], path: Path) -> None:
    import pyarrow as pa
    import pyarrow.parquet as pq

    path.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(pa.Table.from_pylist(rows), path, compression="zstd")


class IndexBuilderTests(unittest.TestCase):
    def require_parquet_stack(self) -> None:
        try:
            import duckdb  # noqa: F401
            import pyarrow  # noqa: F401
        except ImportError:
            self.skipTest("duckdb and pyarrow are required for index integration tests")

    def test_builds_partitioned_index_and_catalog(self) -> None:
        self.require_parquet_stack()
        import duckdb

        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            subcorpus_dir = root / "subcorpus"
            output_dir = root / "index"
            duckdb_path = output_dir / "index.duckdb"

            write_parquet(
                [
                    {"doc_id": "d1", "text": "Babylon gardens.", "subset": "wiki"},
                    {"doc_id": "d2", "text": "Babylon code.", "subset": "wiki"},
                ],
                subcorpus_dir / "documents" / "part-000.parquet",
            )
            write_parquet(
                [
                    {
                        "sentence_id": "s1",
                        "doc_id": "d1",
                        "sentence_index": 0,
                        "sentence_text": "Babylon gardens.",
                    },
                    {
                        "sentence_id": "s2",
                        "doc_id": "d2",
                        "sentence_index": 0,
                        "sentence_text": "Babylon code.",
                    },
                ],
                subcorpus_dir / "sentences" / "part-000.parquet",
            )
            write_parquet(
                [
                    {"term": "babylon", "sentence_id": "s1", "doc_id": "d1", "tf": 2},
                    {"term": "gardens", "sentence_id": "s1", "doc_id": "d1", "tf": 1},
                    {"term": "babylon", "sentence_id": "s2", "doc_id": "d2", "tf": 1},
                    {"term": "code", "sentence_id": "s2", "doc_id": "d2", "tf": 1},
                ],
                subcorpus_dir / "sentence_postings" / "part-000.parquet",
            )

            manifest = build_index.build_index(
                subcorpus_dirs=[subcorpus_dir],
                output_dir=output_dir,
                duckdb_path=duckdb_path,
                partition_count=4,
                duckdb_threads=1,
            )

            self.assertEqual(manifest["stats"]["vocabulary_size"], 3)
            self.assertEqual(manifest["stats"]["posting_rows"], 4)
            self.assertEqual(manifest["stats"]["indexed_sentence_count"], 2)
            self.assertGreater(manifest["stats"]["term_kgram_rows"], 0)
            self.assertTrue((output_dir / "lexicon.jsonl").exists())
            self.assertTrue((output_dir / "term_kgrams.parquet").exists())
            self.assertTrue(list((output_dir / "postings").glob("partition_id=*/postings.parquet")))

            con = duckdb.connect(str(duckdb_path), read_only=True)
            babylon = con.execute(
                """
                SELECT collection_frequency, sentence_frequency, document_frequency, bm25_idf
                FROM lexicon
                WHERE term = 'babylon'
                """
            ).fetchone()
            self.assertEqual(babylon[:3], (3, 2, 2))
            self.assertGreaterEqual(babylon[3], 0.0)

            sentence_lengths = dict(
                con.execute(
                    "SELECT sentence_id, token_count FROM sentence_stats ORDER BY sentence_id"
                ).fetchall()
            )
            self.assertEqual(sentence_lengths, {"s1": 3, "s2": 2})

            scored_rows = con.execute(
                """
                SELECT p.sentence_id, p.tf, l.bm25_idf
                FROM postings p
                JOIN lexicon l USING (term)
                WHERE p.term = 'gardens'
                """
            ).fetchall()
            self.assertEqual(scored_rows, [("s1", 1, scored_rows[0][2])])

            kgrams = con.execute(
                """
                SELECT term
                FROM term_kgrams
                WHERE gram = 'bab'
                ORDER BY term
                """
            ).fetchall()
            self.assertIn(("babylon",), kgrams)

            provenance = con.execute(
                """
                SELECT subset, retention_path
                FROM document_provenance
                WHERE doc_id = 'd1'
                """
            ).fetchone()
            self.assertEqual(provenance, ("wiki", "lexical"))

            con.close()

    def test_rerun_skips_completed_raw_chunks(self) -> None:
        self.require_parquet_stack()

        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            subcorpus_dir = root / "subcorpus"
            output_dir = root / "index"
            write_parquet(
                [{"sentence_id": "s1", "doc_id": "d1", "sentence_text": "Babylon."}],
                subcorpus_dir / "sentences" / "part-000.parquet",
            )
            write_parquet(
                [{"doc_id": "d1", "text": "Babylon."}],
                subcorpus_dir / "documents" / "part-000.parquet",
            )
            write_parquet(
                [{"term": "babylon", "sentence_id": "s1", "doc_id": "d1", "tf": 1}],
                subcorpus_dir / "sentence_postings" / "part-000.parquet",
            )

            build_index.build_index(
                subcorpus_dirs=[subcorpus_dir],
                output_dir=output_dir,
                duckdb_path=output_dir / "index.duckdb",
                partition_count=2,
                duckdb_threads=1,
            )
            second = build_index.build_index(
                subcorpus_dirs=[subcorpus_dir],
                output_dir=output_dir,
                duckdb_path=output_dir / "index.duckdb",
                partition_count=2,
                duckdb_threads=1,
            )

            self.assertEqual(second["raw_posting_files_skipped"], 1)
            self.assertEqual(second["final_artifacts"]["collection_counts"]["status"], "skipped_complete")
            self.assertEqual(second["final_artifacts"]["sentence_stats"]["status"], "skipped_complete")
            self.assertEqual(second["final_artifacts"]["lexicon"]["status"], "skipped_complete")
            self.assertEqual(second["final_artifacts"]["term_kgrams"]["status"], "skipped_complete")
            self.assertEqual(second["final_artifacts"]["duckdb_catalog"]["status"], "skipped_complete")

    def test_optional_final_artifacts_can_be_skipped(self) -> None:
        self.require_parquet_stack()

        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            subcorpus_dir = root / "subcorpus"
            output_dir = root / "index"
            write_parquet(
                [{"sentence_id": "s1", "doc_id": "d1", "sentence_text": "Babylon."}],
                subcorpus_dir / "sentences" / "part-000.parquet",
            )
            write_parquet(
                [{"doc_id": "d1", "text": "Babylon."}],
                subcorpus_dir / "documents" / "part-000.parquet",
            )
            write_parquet(
                [{"term": "babylon", "sentence_id": "s1", "doc_id": "d1", "tf": 1}],
                subcorpus_dir / "sentence_postings" / "part-000.parquet",
            )

            manifest = build_index.build_index(
                subcorpus_dirs=[subcorpus_dir],
                output_dir=output_dir,
                duckdb_path=output_dir / "index.duckdb",
                partition_count=2,
                duckdb_threads=1,
                skip_lexicon_jsonl=True,
                skip_document_stats=True,
            )

            self.assertIsNone(manifest["lexicon_jsonl"])
            self.assertIsNone(manifest["document_stats"])
            self.assertFalse((output_dir / "lexicon.jsonl").exists())
            self.assertFalse((output_dir / "document_stats.parquet").exists())
            self.assertTrue((output_dir / "lexicon.parquet").exists())
            self.assertTrue((output_dir / "sentence_stats.parquet").exists())
            self.assertTrue((output_dir / "term_kgrams.parquet").exists())

    def test_stopword_filtered_catalog_reuses_index_parquet(self) -> None:
        self.require_parquet_stack()
        import duckdb

        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            subcorpus_dir = root / "subcorpus"
            output_dir = root / "index"
            source_duckdb = output_dir / "index.duckdb"
            filtered_duckdb = output_dir / "index_stopword_filtered.duckdb"

            write_parquet(
                [
                    {"doc_id": "d1", "text": "The Babylon gardens.", "subset": "wiki"},
                    {"doc_id": "d2", "text": "The.", "subset": "wiki"},
                    {"doc_id": "d3", "text": "Python code.", "subset": "wiki"},
                ],
                subcorpus_dir / "documents" / "part-000.parquet",
            )
            write_parquet(
                [
                    {
                        "sentence_id": "s1",
                        "doc_id": "d1",
                        "sentence_index": 0,
                        "sentence_text": "The Babylon gardens.",
                    },
                    {
                        "sentence_id": "s2",
                        "doc_id": "d2",
                        "sentence_index": 0,
                        "sentence_text": "The.",
                    },
                    {
                        "sentence_id": "s3",
                        "doc_id": "d3",
                        "sentence_index": 0,
                        "sentence_text": "Python code.",
                    },
                ],
                subcorpus_dir / "sentences" / "part-000.parquet",
            )
            write_parquet(
                [
                    {"term": "the", "sentence_id": "s1", "doc_id": "d1", "tf": 1},
                    {"term": "babylon", "sentence_id": "s1", "doc_id": "d1", "tf": 1},
                    {"term": "gardens", "sentence_id": "s1", "doc_id": "d1", "tf": 1},
                    {"term": "the", "sentence_id": "s2", "doc_id": "d2", "tf": 1},
                    {"term": "python", "sentence_id": "s3", "doc_id": "d3", "tf": 1},
                    {"term": "code", "sentence_id": "s3", "doc_id": "d3", "tf": 1},
                ],
                subcorpus_dir / "sentence_postings" / "part-000.parquet",
            )
            build_index.build_index(
                subcorpus_dirs=[subcorpus_dir],
                output_dir=output_dir,
                duckdb_path=source_duckdb,
                partition_count=2,
                duckdb_threads=1,
            )

            manifest = create_stopword_filtered_catalog.create_stopword_filtered_catalog(
                index_dir=output_dir,
                source_duckdb=source_duckdb,
                output_duckdb=filtered_duckdb,
                duckdb_threads=1,
            )

            self.assertEqual(manifest["stats"]["vocabulary_size"], 4)
            self.assertEqual(manifest["stats"]["posting_rows"], 4)
            self.assertEqual(manifest["stats"]["indexed_sentence_count"], 2)
            self.assertTrue((filtered_duckdb.with_suffix(".duckdb.manifest.json")).exists())

            con = duckdb.connect(str(filtered_duckdb), read_only=True)
            terms = [
                row[0]
                for row in con.execute("SELECT term FROM lexicon ORDER BY term").fetchall()
            ]
            self.assertEqual(terms, ["babylon", "code", "gardens", "python"])
            self.assertEqual(
                con.execute("SELECT COUNT(*) FROM postings WHERE term = 'the'").fetchone()[0],
                0,
            )
            sentence_lengths = dict(
                con.execute(
                    "SELECT sentence_id, token_count FROM sentence_stats ORDER BY sentence_id"
                ).fetchall()
            )
            self.assertEqual(sentence_lengths, {"s1": 2, "s3": 2})
            stats = con.execute(
                """
                SELECT vocabulary_size, posting_rows, indexed_sentence_count,
                       average_indexed_sentence_length, stopword_filter_enabled
                FROM collection_stats
                """
            ).fetchone()
            self.assertEqual(stats, (4, 4, 2, 2.0, True))
            provenance = con.execute(
                "SELECT subset, retention_path FROM document_provenance WHERE doc_id = 'd1'"
            ).fetchone()
            self.assertEqual(provenance, ("wiki", "lexical"))
            con.close()

    def test_builds_hash_semantic_sentence_index(self) -> None:
        self.require_parquet_stack()

        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            subcorpus_dir = root / "subcorpus"
            output_dir = root / "index"
            semantic_dir = output_dir / "semantic"
            write_parquet(
                [{"doc_id": "d1", "text": "Babylon gardens."}, {"doc_id": "d2", "text": "Python code."}],
                subcorpus_dir / "documents" / "part-000.parquet",
            )
            write_parquet(
                [
                    {
                        "sentence_id": "s1",
                        "doc_id": "d1",
                        "sentence_index": 0,
                        "sentence_text": "Babylon gardens.",
                    },
                    {
                        "sentence_id": "s2",
                        "doc_id": "d2",
                        "sentence_index": 0,
                        "sentence_text": "Python code.",
                    },
                ],
                subcorpus_dir / "sentences" / "part-000.parquet",
            )
            write_parquet(
                [
                    {"term": "babylon", "sentence_id": "s1", "doc_id": "d1", "tf": 1},
                    {"term": "gardens", "sentence_id": "s1", "doc_id": "d1", "tf": 1},
                    {"term": "python", "sentence_id": "s2", "doc_id": "d2", "tf": 1},
                    {"term": "code", "sentence_id": "s2", "doc_id": "d2", "tf": 1},
                ],
                subcorpus_dir / "sentence_postings" / "part-000.parquet",
            )
            build_index.build_index(
                subcorpus_dirs=[subcorpus_dir],
                output_dir=output_dir,
                duckdb_path=output_dir / "index.duckdb",
                partition_count=2,
                duckdb_threads=1,
            )

            with mock.patch.object(
                sys,
                "argv",
                [
                    "build_semantic_index.py",
                    "--index",
                    str(output_dir),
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

            self.assertTrue((semantic_dir / "sentence_vectors.npy").exists())
            self.assertTrue((semantic_dir / "sentence_vector_metadata.parquet").exists())
            manifest = json.loads((semantic_dir / "manifest.json").read_text(encoding="utf-8"))
            self.assertEqual(manifest["vector_count"], 2)
            self.assertEqual(manifest["vector_model"], "hash-dim-16")


if __name__ == "__main__":
    unittest.main()
