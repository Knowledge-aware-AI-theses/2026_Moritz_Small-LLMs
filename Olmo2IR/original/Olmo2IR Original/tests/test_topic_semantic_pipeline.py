from __future__ import annotations

import gzip
import hashlib
import importlib.util
import json
import subprocess
import sys
import tempfile
import threading
import unittest
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parents[1]


class TopicSemanticPipelineTests(unittest.TestCase):
    def require_parquet_stack(self) -> None:
        try:
            import pyarrow.parquet  # noqa: F401
        except ImportError:
            self.skipTest("pyarrow is required for staged pipeline tests")

    def require_sklearn(self) -> None:
        try:
            import sklearn  # noqa: F401
        except ImportError:
            self.skipTest("scikit-learn is required for k-means codebook tests")

    def run_script(self, *args: str) -> None:
        subprocess.run([sys.executable, *args], cwd=ROOT, check=True)

    def run_script_result(self, *args: str) -> subprocess.CompletedProcess[str]:
        return subprocess.run(
            [sys.executable, *args],
            cwd=ROOT,
            check=False,
            text=True,
            capture_output=True,
        )

    def parquet_rows(self, directory: Path) -> list[dict]:
        import pyarrow.parquet as pq

        rows = []
        for path in sorted(directory.glob("*.parquet")):
            rows.extend(pq.read_table(path).to_pylist())
        return rows

    def load_topic_filter_module(self):
        module_name = "topic_syntactic_filter_under_test"
        spec = importlib.util.spec_from_file_location(
            module_name,
            ROOT / "03_subcorpus" / "topic_syntactic_filter.py",
        )
        if spec is None or spec.loader is None:
            raise RuntimeError("Could not load topic_syntactic_filter.py")
        module = importlib.util.module_from_spec(spec)
        sys.modules[module_name] = module
        spec.loader.exec_module(module)
        return module

    def load_semantic_rescue_module(self):
        module_name = "semantic_rescue_under_test"
        spec = importlib.util.spec_from_file_location(
            module_name,
            ROOT / "03_subcorpus" / "semantic_rescue.py",
        )
        if spec is None or spec.loader is None:
            raise RuntimeError("Could not load semantic_rescue.py")
        module = importlib.util.module_from_spec(spec)
        sys.modules[module_name] = module
        spec.loader.exec_module(module)
        return module

    def test_facts_topic_collection_reads_facts_field_as_context_block(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            facts = root / "facts"
            facts.mkdir()
            fact_path = facts / "crawl.jsonl"
            fact_path.write_text(
                json.dumps(
                    {
                        "query_entity": "Babylon",
                        "depth": 0,
                        "facts": "- Babylon gardens were an ancient wonder.\n- The city appears in historical records.",
                        "sentences": ["Football scores should not drive this topic artifact."],
                    }
                )
                + "\n",
                encoding="utf-8",
            )
            topic_map = root / "topics.json"
            topic_map.write_text(
                json.dumps({"ancient": ["ancient", "gardens"], "sports": ["football"]}),
                encoding="utf-8",
            )

            topic_out = root / "facts_topic_outputs"
            self.run_script(
                "02_vocabulary/create_facts_topic_collection.py",
                "--input-dir",
                str(facts),
                "--output-dir",
                str(topic_out),
                "--keyword-topic-map",
                str(topic_map),
                "--top-k",
                "3",
            )

            topic_collection = json.loads((topic_out / "topic_collection_k3.json").read_text())
            self.assertEqual(topic_collection["source_field"], "facts")
            self.assertEqual(topic_collection["fact_block_count"], 1)
            self.assertEqual(topic_collection["top_k"], 3)
            self.assertEqual(topic_collection["topics"], [{"topic": "ancient", "count": 1}])
            topic_facts = [
                json.loads(line)
                for line in (topic_out / "topic_facts_k3.jsonl").read_text(encoding="utf-8").splitlines()
            ]
            self.assertEqual(topic_facts[0]["source_field"], "facts")
            self.assertEqual(topic_facts[0]["query_entity"], "Babylon")
            self.assertIn("historical records", topic_facts[0]["text"])
            self.assertFalse((topic_out / "topic_collection.json").exists())
            self.assertFalse((topic_out / "topic_facts.jsonl").exists())

    def test_topic_syntactic_filter_uses_limited_target_signature_and_doc_top_k_intersection(self) -> None:
        self.require_parquet_stack()

        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            topic_collection_dir = root / "topic_collection"
            topic_collection_dir.mkdir()
            topic_collection = topic_collection_dir / "topic_collection_k2.json"
            topic_collection.write_text(
                json.dumps(
                    {
                        "topics": [
                            {"topic": "history", "count": 10},
                            {"topic": "sports", "count": 9},
                        ]
                    }
                ),
                encoding="utf-8",
            )
            topic_map = root / "topics.json"
            topic_map.write_text(
                json.dumps(
                    {
                        "sports": ["football"],
                        "history": ["ancient", "gardens"],
                        "science": ["physics"],
                    }
                ),
                encoding="utf-8",
            )
            vocab = root / "query_entities_frequency_filtered.jsonl"
            vocab.write_text(
                json.dumps(
                    {
                        "search_normalized": "babylon",
                        "post_filter_search_normalized": "babylon",
                        "keep_after_frequency_filter": True,
                    }
                )
                + "\n",
                encoding="utf-8",
            )
            input_root = root / "corpus"
            shard = input_root / "data" / "wiki" / "wiki-0000.json.gz"
            shard.parent.mkdir(parents=True)
            with gzip.open(shard, "wt", encoding="utf-8") as f:
                f.write(
                    json.dumps(
                        {
                            "id": "second-topic-match",
                            "text": "Football news mentions ancient Babylon.",
                        }
                    )
                    + "\n"
                )
                f.write(
                    json.dumps(
                        {
                            "id": "no-target-topic",
                            "text": "Football news mentions Babylon.",
                        }
                    )
                    + "\n"
                )

            lexical_out = root / "lexical"
            self.run_script(
                "03_subcorpus/topic_syntactic_filter.py",
                "--input-root",
                str(input_root),
                "--topic-collection",
                str(topic_collection_dir),
                "--vocabulary",
                str(vocab),
                "--output-dir",
                str(lexical_out),
                "--keyword-topic-map",
                str(topic_map),
                "--max-target-topics",
                "1",
                "--top-k",
                "2",
                "--workers",
                "1",
            )

            matched = self.parquet_rows(lexical_out / "documents")
            rejected = self.parquet_rows(lexical_out / "topic_rejected_documents")
            self.assertEqual([row["source_doc_id"] for row in matched], ["second-topic-match"])
            self.assertEqual(matched[0]["topic_labels"], ["sports", "history"])
            self.assertEqual(matched[0]["target_topics"], ["history"])
            self.assertEqual([row["source_doc_id"] for row in rejected], ["no-target-topic"])
            run_manifest = json.loads((lexical_out / "manifests" / "run.json").read_text())
            self.assertEqual(run_manifest["topic_collection"], str(topic_collection.resolve()))
            self.assertEqual(run_manifest["target_topics"], ["history"])
            self.assertEqual(
                run_manifest["target_topic_selection"],
                {"available_topics": 2, "max_target_topics": 1, "selected_topics": 1},
            )

    def test_topic_syntactic_filter_accepts_input_manifest_with_stable_checkpoints(self) -> None:
        self.require_parquet_stack()

        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            topic_collection = root / "topic_collection_k1.json"
            topic_collection.write_text(
                json.dumps({"topics": [{"topic": "history", "count": 1}]}),
                encoding="utf-8",
            )
            topic_map = root / "topics.json"
            topic_map.write_text(
                json.dumps({"history": ["ancient", "gardens"]}),
                encoding="utf-8",
            )
            vocab = root / "query_entities_frequency_filtered.jsonl"
            vocab.write_text(
                json.dumps(
                    {
                        "search_normalized": "babylon",
                        "post_filter_search_normalized": "babylon",
                        "keep_after_frequency_filter": True,
                    }
                )
                + "\n",
                encoding="utf-8",
            )
            input_root = root / "corpus"
            shard0 = input_root / "data" / "wiki" / "wiki-0000.json.gz"
            shard1 = input_root / "data" / "wiki" / "wiki-0001.json.gz"
            shard0.parent.mkdir(parents=True)
            with gzip.open(shard0, "wt", encoding="utf-8") as f:
                f.write(json.dumps({"id": "not-listed", "text": "Ancient Babylon gardens."}) + "\n")
            with gzip.open(shard1, "wt", encoding="utf-8") as f:
                f.write(json.dumps({"id": "listed-0", "text": "Ancient Babylon gardens."}) + "\n")
                f.write(json.dumps({"id": "listed-1", "text": "Ancient Babylon gardens again."}) + "\n")

            manifest = root / "input_shards.txt"
            manifest.write_text("data/wiki/wiki-0001.json.gz\n", encoding="utf-8")
            lexical_out = root / "lexical"
            self.run_script(
                "03_subcorpus/topic_syntactic_filter.py",
                "--input-root",
                str(input_root),
                "--input-manifest",
                str(manifest),
                "--topic-collection",
                str(topic_collection),
                "--vocabulary",
                str(vocab),
                "--output-dir",
                str(lexical_out),
                "--keyword-topic-map",
                str(topic_map),
                "--workers",
                "2",
                "--docs-per-task",
                "1",
            )

            matched = self.parquet_rows(lexical_out / "documents")
            self.assertEqual([row["source_doc_id"] for row in matched], ["listed-0", "listed-1"])
            run_manifest = json.loads((lexical_out / "manifests" / "run.json").read_text())
            started_manifest = json.loads((lexical_out / "manifests" / "run.started.json").read_text())
            self.assertEqual(run_manifest["input_selection"]["mode"], "explicit")
            self.assertEqual(run_manifest["input_selection"]["input_shards"], ["data/wiki/wiki-0001.json.gz"])
            self.assertEqual(run_manifest["shards_total"], 1)
            self.assertEqual(run_manifest["docs_per_task"], 1)
            self.assertEqual(run_manifest["parallelism_mode"], "shard")
            self.assertEqual(started_manifest["status"], "running")
            self.assertEqual(started_manifest["shards_pending"], 1)
            shard_key = hashlib.sha1("data/wiki/wiki-0001.json.gz".encode("utf-8")).hexdigest()[:16]
            self.assertTrue((lexical_out / "checkpoints" / f"{shard_key}.complete.json").exists())

    def test_topic_syntactic_filter_can_submit_whole_shards_to_workers(self) -> None:
        class CountingExecutor(ThreadPoolExecutor):
            def __init__(self) -> None:
                super().__init__(max_workers=2)
                self.submit_count = 0

            def submit(self, *args, **kwargs):
                self.submit_count += 1
                return super().submit(*args, **kwargs)

        module = self.load_topic_filter_module()
        original_process_shard = module.process_shard
        try:
            module.process_shard = lambda shard_text: {
                "status": "complete",
                "shard_relpath": Path(shard_text).name,
            }
            with CountingExecutor() as executor:
                summaries = module.process_shards_one_per_worker(
                    ["/tmp/wiki-0000.json.gz", "/tmp/wiki-0001.json.gz"],
                    executor=executor,
                )
                submit_count = executor.submit_count
        finally:
            module.process_shard = original_process_shard

        self.assertEqual(submit_count, 2)
        self.assertEqual(
            sorted(summary["shard_relpath"] for summary in summaries),
            ["wiki-0000.json.gz", "wiki-0001.json.gz"],
        )

    def test_semantic_rescue_assigns_at_most_one_worker_per_embedding_device(self) -> None:
        module = self.load_semantic_rescue_module()

        self.assertEqual(
            module.parse_embedding_devices(["0,cuda:1,cpu"]),
            ["cuda:0", "cuda:1", "cpu"],
        )
        self.assertEqual(
            module.effective_worker_count(
                requested_workers=8,
                pending_count=12,
                devices=["cuda:0", "cuda:1", "cuda:2"],
                hash_dim=None,
            ),
            3,
        )
        self.assertEqual(
            module.effective_worker_count(
                requested_workers=8,
                pending_count=12,
                devices=["cuda:0", "cuda:1", "cuda:2"],
                hash_dim=32,
            ),
            8,
        )

    def test_topic_syntactic_filter_splits_one_shard_into_worker_tasks(self) -> None:
        self.require_parquet_stack()

        class CountingExecutor(ThreadPoolExecutor):
            def __init__(self) -> None:
                super().__init__(max_workers=2)
                self.submit_count = 0

            def submit(self, *args, **kwargs):
                self.submit_count += 1
                return super().submit(*args, **kwargs)

        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            input_root = root / "corpus"
            shard = input_root / "data" / "wiki" / "wiki-0000.json.gz"
            shard.parent.mkdir(parents=True)
            with gzip.open(shard, "wt", encoding="utf-8") as f:
                for index in range(4):
                    f.write(
                        json.dumps(
                            {
                                "id": f"doc-{index}",
                                "text": f"Ancient Babylon gardens document {index}.",
                            }
                        )
                        + "\n"
                    )

            topic_map = root / "topics.json"
            topic_map.write_text(json.dumps({"history": ["ancient", "gardens"]}), encoding="utf-8")
            output_dir = root / "lexical"
            for dirname in (
                "documents",
                "unmatched_documents",
                "topic_rejected_documents",
                "sentences",
                "sentence_postings",
                "worker_vocab",
                "manifests",
                "checkpoints",
            ):
                (output_dir / dirname).mkdir(parents=True, exist_ok=True)

            module = self.load_topic_filter_module()
            shard_key = hashlib.sha1("data/wiki/wiki-0000.json.gz".encode("utf-8")).hexdigest()[:16]
            stale_paths = [
                output_dir / "documents" / f"{shard_key}-part-999999.parquet",
                output_dir / "sentences" / f"{shard_key}-part-999999.parquet",
            ]
            stale_vocab = output_dir / "worker_vocab" / f"{shard_key}.parquet"
            for path in stale_paths:
                path.write_text("stale incomplete output", encoding="utf-8")
            stale_vocab.write_text("stale incomplete output", encoding="utf-8")
            module.init_worker(
                {
                    "input_root": str(input_root),
                    "output_dir": str(output_dir),
                    "fasttext_model": None,
                    "keyword_topic_map": str(topic_map),
                    "top_k": 1,
                    "min_score": 0.0,
                    "rows_per_file": 2,
                    "docs_per_task": 1,
                    "progress_interval_seconds": 60.0,
                    "max_docs_per_shard": None,
                },
                {"wiki": {"text_column": "text", "split": "train"}},
                ["history"],
                ["babylon"],
            )
            with CountingExecutor() as executor:
                summary = module.process_shard(str(shard), executor=executor, workers=2)
                submit_count = executor.submit_count

            self.assertEqual(submit_count, 4)
            self.assertEqual(summary["docs_seen"], 4)
            self.assertEqual(summary["docs_matched"], 4)
            self.assertGreater(summary["output_parts"], 1)
            self.assertEqual(summary["stale_outputs_removed"], len(stale_paths) + 1)
            for path in stale_paths:
                self.assertFalse(path.exists())
            self.assertTrue(stale_vocab.exists())
            progress = json.loads((output_dir / "checkpoints" / f"{shard_key}.progress.json").read_text())
            self.assertEqual(progress["status"], "complete")
            self.assertEqual(progress["docs_seen"], 4)

    def test_topic_syntactic_filter_submits_next_shard_before_first_shard_completes(self) -> None:
        self.require_parquet_stack()

        class BoundaryExecutor(ThreadPoolExecutor):
            def __init__(self, blocked_rel: str, first_marker: Path) -> None:
                super().__init__(max_workers=4)
                self.blocked_rel = blocked_rel
                self.first_marker = first_marker
                self.release_blocked = threading.Event()
                self.submitted_relpaths: list[str] = []
                self.second_shard_submitted_before_first_complete = False

            def submit(self, fn, task):
                rel = str(task["shard_relpath"])
                self.submitted_relpaths.append(rel)
                if rel != self.blocked_rel and not self.first_marker.exists():
                    self.second_shard_submitted_before_first_complete = True
                if len(self.submitted_relpaths) >= 4:
                    self.release_blocked.set()

                def wrapped():
                    if rel == self.blocked_rel:
                        self.release_blocked.wait(timeout=5)
                    return fn(task)

                return super().submit(wrapped)

        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            input_root = root / "corpus"
            shard0 = input_root / "data" / "wiki" / "wiki-0000.json.gz"
            shard1 = input_root / "data" / "wiki" / "wiki-0001.json.gz"
            shard0.parent.mkdir(parents=True)
            for shard, prefix in ((shard0, "first"), (shard1, "second")):
                with gzip.open(shard, "wt", encoding="utf-8") as f:
                    for index in range(2):
                        f.write(
                            json.dumps(
                                {
                                    "id": f"{prefix}-{index}",
                                    "text": f"Ancient Babylon gardens {prefix} document {index}.",
                                }
                            )
                            + "\n"
                        )

            topic_map = root / "topics.json"
            topic_map.write_text(json.dumps({"history": ["ancient", "gardens"]}), encoding="utf-8")
            output_dir = root / "lexical"
            for dirname in (
                "documents",
                "unmatched_documents",
                "topic_rejected_documents",
                "sentences",
                "sentence_postings",
                "worker_vocab",
                "manifests",
                "checkpoints",
            ):
                (output_dir / dirname).mkdir(parents=True, exist_ok=True)

            module = self.load_topic_filter_module()
            module.init_worker(
                {
                    "input_root": str(input_root),
                    "output_dir": str(output_dir),
                    "fasttext_model": None,
                    "keyword_topic_map": str(topic_map),
                    "top_k": 1,
                    "min_score": 0.0,
                    "rows_per_file": 100,
                    "docs_per_task": 1,
                    "pending_tasks_per_worker": 4,
                    "progress_interval_seconds": 60.0,
                    "max_docs_per_shard": None,
                },
                {"wiki": {"text_column": "text", "split": "train"}},
                ["history"],
                ["babylon"],
            )
            shard0_rel = "data/wiki/wiki-0000.json.gz"
            shard0_key = hashlib.sha1(shard0_rel.encode("utf-8")).hexdigest()[:16]
            shard0_marker = output_dir / "checkpoints" / f"{shard0_key}.complete.json"
            with BoundaryExecutor(shard0_rel, shard0_marker) as executor:
                summaries = module.process_shards(
                    [str(shard0), str(shard1)],
                    executor=executor,
                    workers=2,
                )
                second_before_first_complete = executor.second_shard_submitted_before_first_complete

            self.assertTrue(second_before_first_complete)
            self.assertEqual([summary["status"] for summary in summaries], ["complete", "complete"])
            self.assertEqual(sum(summary["docs_seen"] for summary in summaries), 4)

    def test_topic_syntactic_filter_fails_when_no_shards_are_discovered(self) -> None:
        self.require_parquet_stack()

        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            topic_collection = root / "topic_collection_k1.json"
            topic_collection.write_text(
                json.dumps({"topics": [{"topic": "history", "count": 1}]}),
                encoding="utf-8",
            )
            topic_map = root / "topics.json"
            topic_map.write_text(json.dumps({"history": ["ancient"]}), encoding="utf-8")
            vocab = root / "query_entities_frequency_filtered.jsonl"
            vocab.write_text(
                json.dumps(
                    {
                        "search_normalized": "babylon",
                        "post_filter_search_normalized": "babylon",
                        "keep_after_frequency_filter": True,
                    }
                )
                + "\n",
                encoding="utf-8",
            )
            input_root = root / "empty_corpus"
            input_root.mkdir()

            result = self.run_script_result(
                "03_subcorpus/topic_syntactic_filter.py",
                "--input-root",
                str(input_root),
                "--topic-collection",
                str(topic_collection),
                "--vocabulary",
                str(vocab),
                "--output-dir",
                str(root / "lexical"),
                "--keyword-topic-map",
                str(topic_map),
                "--workers",
                "1",
            )

            self.assertNotEqual(result.returncode, 0)
            self.assertIn("No supported .json.gz corpus shards found below", result.stderr)

    def test_five_script_smoke_pipeline(self) -> None:
        self.require_parquet_stack()

        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            facts = root / "facts"
            facts.mkdir()
            fact_path = facts / "facts.jsonl"
            fact_path.write_text(
                json.dumps(
                    {
                        "query_entity": "Babylon",
                        "sentence": "Babylon gardens were an ancient wonder.",
                        "triples": [
                            {"subject": "babylon", "predicate": "has", "object": "gardens"}
                        ],
                    }
                )
                + "\n",
                encoding="utf-8",
            )
            topic_map = root / "topics.json"
            topic_map.write_text(
                json.dumps({"ancient": ["ancient", "gardens"], "sports": ["football"]}),
                encoding="utf-8",
            )
            vocab = root / "query_entities_frequency_filtered.jsonl"
            vocab.write_text(
                json.dumps(
                    {
                        "search_normalized": "babylon",
                        "post_filter_search_normalized": "babylon",
                        "keep_after_frequency_filter": True,
                    }
                )
                + "\n"
                + json.dumps(
                    {
                        "search_normalized": "sports",
                        "post_filter_search_normalized": "",
                        "keep_after_frequency_filter": False,
                    }
                )
                + "\n",
                encoding="utf-8",
            )
            input_root = root / "corpus"
            shard0 = input_root / "data" / "wiki" / "wiki-0000.json.gz"
            shard1 = input_root / "data" / "wiki" / "wiki-0001.json.gz"
            shard2 = input_root / "data" / "wiki" / "wiki-0002.json.gz"
            shard0.parent.mkdir(parents=True)
            with gzip.open(shard0, "wt", encoding="utf-8") as f:
                f.write(
                    json.dumps(
                        {
                            "id": "lexical",
                            "text": "Babylon gardens were famous. Another sentence.",
                            "metadata": {"url": "https://example.test/babylon"},
                        }
                    )
                    + "\n"
                )
            with gzip.open(shard1, "wt", encoding="utf-8") as f:
                f.write(
                    json.dumps(
                        {
                            "id": "semantic",
                            "text": "Ancient gardens were famous. No query entity here.",
                            "metadata": {"url": "https://example.test/gardens"},
                        }
                    )
                    + "\n"
                )
            with gzip.open(shard2, "wt", encoding="utf-8") as f:
                f.write(
                    json.dumps(
                        {
                            "id": "semantic-2",
                            "text": "Ancient wonder gardens appear in the record. No entity name.",
                            "metadata": {"url": "https://example.test/gardens-2"},
                        }
                    )
                    + "\n"
                )
                f.write(json.dumps({"id": "other", "text": "Football scores only."}) + "\n")

            topic_out = root / "topic_outputs"
            self.run_script(
                "02_vocabulary/create_topic_collection.py",
                "--input-dir",
                str(facts),
                "--output-dir",
                str(topic_out),
                "--keyword-topic-map",
                str(topic_map),
            )
            topic_collection = json.loads((topic_out / "topic_collection.json").read_text())
            self.assertEqual(topic_collection["topics"][0]["topic"], "ancient")

            sentence_embedding_out = root / "sentence_embeddings"
            self.run_script(
                "02_vocabulary/create_sentence_embeddings.py",
                "--input-dir",
                str(facts),
                "--output-dir",
                str(sentence_embedding_out),
                "--hash-dim",
                "32",
            )
            sentence_payload = np.load(sentence_embedding_out / "sentence_embeddings.npz", allow_pickle=False)
            self.assertEqual(set(sentence_payload.files), {"vectors"})
            self.assertEqual(sentence_payload["vectors"].shape, (1, 32))
            sentence_rows = [
                json.loads(line)
                for line in (sentence_embedding_out / "sentences.jsonl").read_text(encoding="utf-8").splitlines()
            ]
            self.assertEqual(sentence_rows, [{"text": "Babylon gardens were an ancient wonder.", "vector_index": 0}])

            codebook_out = root / "codebook"
            self.run_script(
                "02_vocabulary/create_codebook_vectors.py",
                "--sentence-embeddings",
                str(sentence_embedding_out / "sentence_embeddings.npz"),
                "--output-dir",
                str(codebook_out),
            )
            self.assertTrue((codebook_out / "codebook_vectors.npz").exists())
            self.assertTrue((codebook_out / "cluster_quality.jsonl").exists())
            self.assertFalse((codebook_out / "codebook_sources.jsonl").exists())
            codebook_payload = np.load(codebook_out / "codebook_vectors.npz", allow_pickle=False)
            self.assertEqual(set(codebook_payload.files), {"vectors"})
            self.assertEqual(codebook_payload["vectors"].shape, (1, 32))
            cluster_quality = [
                json.loads(line)
                for line in (codebook_out / "cluster_quality.jsonl").read_text(encoding="utf-8").splitlines()
            ]
            self.assertEqual(cluster_quality[0]["member_count"], 1)
            self.assertAlmostEqual(cluster_quality[0]["mean_cosine_to_centroid"], 1.0)
            codebook_manifest = json.loads((codebook_out / "manifest.json").read_text())
            self.assertEqual(codebook_manifest["clustering_method"], "bisecting_minibatch_kmeans")
            self.assertEqual(codebook_manifest["input_vector_count"], 1)
            self.assertEqual(codebook_manifest["auto_tune"]["stop_reason"], "input_vector_count_at_or_below_initial_clusters")
            self.assertEqual(codebook_manifest["cluster_cosine_summary"]["nonempty_cluster_count"], 1)
            self.assertNotIn("source_text_count", codebook_manifest)

            lexical_out = root / "lexical"
            self.run_script(
                "03_subcorpus/topic_syntactic_filter.py",
                "--input-root",
                str(input_root),
                "--topic-collection",
                str(topic_out / "topic_collection.json"),
                "--vocabulary",
                str(vocab),
                "--output-dir",
                str(lexical_out),
                "--keyword-topic-map",
                str(topic_map),
                "--workers",
                "2",
            )
            matched = self.parquet_rows(lexical_out / "documents")
            unmatched = self.parquet_rows(lexical_out / "unmatched_documents")
            topic_rejected = self.parquet_rows(lexical_out / "topic_rejected_documents")
            self.assertEqual(matched[0]["retention_path"], "topic_lexical")
            self.assertIn("ancient", matched[0]["topic_labels"])
            self.assertEqual({row["source_doc_id"] for row in unmatched}, {"semantic", "semantic-2"})
            self.assertEqual({row["source_doc_id"] for row in topic_rejected}, {"other"})

            rescue_out = root / "rescue"
            self.run_script(
                "03_subcorpus/semantic_rescue.py",
                "--lexical-output",
                str(lexical_out),
                "--codebook",
                str(codebook_out / "codebook_vectors.npz"),
                "--output-dir",
                str(rescue_out),
                "--hash-dim",
                "32",
                "--threshold",
                "-1.0",
                "--workers",
                "2",
            )
            rescued = self.parquet_rows(rescue_out / "documents")
            self.assertEqual({row["retention_path"] for row in rescued}, {"semantic_rescue"})
            self.assertEqual({row["source_doc_id"] for row in rescued}, {"semantic", "semantic-2"})
            rescue_manifest = json.loads((rescue_out / "manifests" / "run.json").read_text())
            self.assertEqual(
                rescue_manifest["input_document_filter"],
                "lexical_output/unmatched_documents/*.parquet with retention_path=topic_unmatched",
            )

    def test_auto_tuned_codebook_reports_stop_reason(self) -> None:
        self.require_sklearn()

        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            sentence_embedding_out = root / "sentence_embeddings"
            sentence_embedding_out.mkdir()
            vectors = np.array(
                [
                    [1.0, 0.0],
                    [0.98, 0.2],
                    [-1.0, 0.0],
                    [-0.98, -0.2],
                ],
                dtype=np.float32,
            )
            vectors = vectors / np.linalg.norm(vectors, axis=1, keepdims=True)
            np.savez_compressed(sentence_embedding_out / "sentence_embeddings.npz", vectors=vectors)
            (sentence_embedding_out / "manifest.json").write_text(
                json.dumps({"vector_model": "test-vectors", "input_files": ["synthetic"]}),
                encoding="utf-8",
            )

            codebook_out = root / "codebook"
            self.run_script(
                "02_vocabulary/create_codebook_vectors.py",
                "--sentence-embeddings",
                str(sentence_embedding_out / "sentence_embeddings.npz"),
                "--output-dir",
                str(codebook_out),
                "--codebook-size",
                "4",
                "--target-cluster-cosine",
                "0.95",
            )
            manifest = json.loads((codebook_out / "manifest.json").read_text(encoding="utf-8"))
            self.assertEqual(manifest["clustering_method"], "bisecting_minibatch_kmeans")
            self.assertEqual(manifest["auto_tune"]["stop_reason"], "target_reached")
            self.assertLessEqual(manifest["cluster_count"], 4)


if __name__ == "__main__":
    unittest.main()
