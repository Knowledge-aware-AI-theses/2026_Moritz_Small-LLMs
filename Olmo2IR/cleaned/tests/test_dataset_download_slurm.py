from __future__ import annotations

import unittest
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]


class DatasetDownloadSlurmTests(unittest.TestCase):
    def test_slurm_batch_scripts_specify_node_count(self) -> None:
        helper_scripts = {
            "hf_cache_env.sh",
            "weborganizer_fasttext_model.sh",
        }
        batch_scripts = [
            path
            for path in (ROOT / "slurm").glob("*.sh")
            if path.name not in helper_scripts
        ]

        self.assertTrue(batch_scripts)
        for path in batch_scripts:
            script = path.read_text(encoding="utf-8")
            self.assertIn("#SBATCH --nodes=1", script, path.name)
            self.assertIn("#SBATCH --ntasks=1", script, path.name)

    def test_hf_download_slurm_uses_cpu_partition_and_workspace_cache(self) -> None:
        script = (ROOT / "slurm" / "01_dataset_hf_download.sh").read_text(encoding="utf-8")
        cache_helper = (ROOT / "slurm" / "hf_cache_env.sh").read_text(encoding="utf-8")

        self.assertIn("#SBATCH --partition=romeo", script)
        self.assertIn('source "$PROJECT_ROOT/slurm/hf_cache_env.sh"', script)
        self.assertIn('OLMO2IR_WORKSPACE_ROOT="${OLMO2IR_WORKSPACE_ROOT:-$(cd "$PROJECT_ROOT/.." && pwd)}"', cache_helper)
        self.assertIn('export HF_HOME="${HF_HOME:-${OLMO2IR_WORKSPACE_ROOT}/_hf_home}"', cache_helper)
        self.assertIn('export HF_HUB_CACHE="${HF_HUB_CACHE:-${HF_HOME}/hub}"', cache_helper)
        self.assertIn('export HF_XET_CACHE="${HF_XET_CACHE:-${HF_HOME}/xet}"', cache_helper)
        self.assertIn('export SENTENCE_TRANSFORMERS_HOME="${SENTENCE_TRANSFORMERS_HOME:-${HF_HUB_CACHE}}"', cache_helper)
        self.assertIn('source "${OLMO2IR_VENV:-$PROJECT_ROOT/../.venv}/bin/activate"', script)
        self.assertIn('hf download "${DATASET_ID}"', script)
        self.assertIn('--include "data/${subset}/**"', script)
        self.assertIn('--local-dir "${OLMO2IR_DATA_ROOT}"', script)
        self.assertNotIn("#SBATCH --partition=alpha", script)
        self.assertNotIn("#SBATCH --partition=capella", script)
        self.assertNotIn("aria2", script)
        self.assertNotIn("dtwget", script)
        self.assertNotIn("python -m venv", script)
        self.assertNotIn("pip install", script)
        self.assertNotIn("hf --version", script)
        self.assertNotIn("partition=${SLURM_JOB_PARTITION", script)

    def test_hf_download_slurm_resolves_subset_policy(self) -> None:
        script = (ROOT / "slurm" / "01_dataset_hf_download.sh").read_text(encoding="utf-8")

        self.assertIn('POLICY_FILE="${OLMO2IR_SUBSET_POLICY_FILE:-01_dataset/subset_policy.csv}"', script)
        self.assertIn('POLICY_NAME="${OLMO2IR_SUBSET_POLICY_NAME:-ordinary_world_knowledge_initial}"', script)
        self.assertIn('SUBSETS="${OLMO2IR_SUBSETS:-}"', script)
        self.assertIn("awk -F,", script)
        self.assertIn("hf_download_run.tsv", script)

    def test_embedding_slurm_jobs_default_to_bge_small_and_workspace_cache(self) -> None:
        sentence_script = (ROOT / "slurm" / "02_sentence_embeddings.sh").read_text(encoding="utf-8")
        rescue_script = (ROOT / "slurm" / "03_semantic_rescue.sh").read_text(encoding="utf-8")

        for script in (sentence_script, rescue_script):
            self.assertIn('source "$PROJECT_ROOT/slurm/hf_cache_env.sh"', script)
            self.assertIn('OLMO2IR_EMBEDDING_MODEL:=BAAI/bge-small-en-v1.5', script)

        self.assertIn('OLMO2IR_SEMANTIC_THRESHOLD:=0.70', rescue_script)
        self.assertIn("#SBATCH --gres=gpu:4", rescue_script)
        self.assertIn("#SBATCH --cpus-per-task=1", rescue_script)
        self.assertIn("DEFAULT_SEMANTIC_WORKERS", rescue_script)
        self.assertIn("OLMO2IR_EMBEDDING_DEVICES", rescue_script)
        self.assertIn("--device", rescue_script)
        self.assertIn('OLMO2IR_MULTIPROCESSING_START_METHOD:-spawn', rescue_script)
        self.assertIn("--multiprocessing-start-method", rescue_script)

    def test_topic_slurm_jobs_resolve_fasttext_model_from_hf_cache(self) -> None:
        helper = (ROOT / "slurm" / "weborganizer_fasttext_model.sh").read_text(encoding="utf-8")
        topic_scripts = [
            ROOT / "slurm" / "02_topic_collection.sh",
            ROOT / "slurm" / "02_facts_topic_collection.sh",
            ROOT / "slurm" / "03_topic_syntactic_filter.sh",
        ]

        self.assertIn(
            "allenai/dolma3-fasttext-weborganizer-topic-classifier",
            helper,
        )
        self.assertIn("hf_hub_download", helper)
        self.assertIn('cache_dir=os.environ.get("HF_HUB_CACHE") or None', helper)
        self.assertIn("export OLMO2IR_WEBORGANIZER_FASTTEXT_MODEL", helper)

        for path in topic_scripts:
            script = path.read_text(encoding="utf-8")
            self.assertIn('source "$PROJECT_ROOT/slurm/hf_cache_env.sh"', script)
            self.assertIn('source "$PROJECT_ROOT/slurm/weborganizer_fasttext_model.sh"', script)
            self.assertNotIn(
                'OLMO2IR_WEBORGANIZER_FASTTEXT_MODEL:?Set OLMO2IR_WEBORGANIZER_FASTTEXT_MODEL',
                script,
            )

    def test_topic_syntactic_slurm_exposes_target_topic_limit(self) -> None:
        script = (ROOT / "slurm" / "03_topic_syntactic_filter.sh").read_text(encoding="utf-8")
        self.assertIn("OLMO2IR_TOPIC_COLLECTION:=02_vocabulary/outputs/facts_topic_collection", script)
        self.assertIn("OLMO2IR_TOPIC_TOP_K", script)
        self.assertIn("--top-k", script)
        self.assertIn("OLMO2IR_MAX_TARGET_TOPICS", script)
        self.assertIn("--max-target-topics", script)
        self.assertIn("OLMO2IR_INPUT_MANIFEST", script)
        self.assertIn("--input-manifest", script)
        self.assertIn('OLMO2IR_ROWS_PER_FILE:-5000', script)
        self.assertIn('OLMO2IR_DOCS_PER_TASK:-512', script)
        self.assertIn("--docs-per-task", script)
        self.assertIn('OLMO2IR_PENDING_TASKS_PER_WORKER:-4', script)
        self.assertIn("--pending-tasks-per-worker", script)
        self.assertIn('OLMO2IR_PROGRESS_INTERVAL_SECONDS:-60', script)
        self.assertIn("--progress-interval-seconds", script)
        self.assertIn("OLMO2IR_PARALLELISM_MODE", script)
        self.assertIn("--parallelism-mode", script)
        self.assertIn('OLMO2IR_MULTIPROCESSING_START_METHOD:-spawn', script)
        self.assertIn("--multiprocessing-start-method", script)

    def test_evaluation_jsonl_slurm_uses_trace_outputs_and_hydrates_text(self) -> None:
        script = (ROOT / "slurm" / "05_create_evaluation_jsonl.sh").read_text(encoding="utf-8")

        self.assertIn("#SBATCH --partition=romeo", script)
        self.assertIn("OLMO2IR_EVALUATION_TRACE_DIR:=05_tracing/outputs", script)
        self.assertIn("OLMO2IR_EVALUATION_TRACE_GLOB:=*_sentence_traces.jsonl", script)
        self.assertIn("OLMO2IR_EVALUATION_OUTPUT_FILE:=05_tracing/outputs/evaluation/top3_sentence_matches.jsonl", script)
        self.assertIn("OLMO2IR_EVALUATION_TOP_K:=3", script)
        self.assertIn("OLMO2IR_EVALUATION_INDEX:=$OLMO2IR_TRACE_INDEX", script)
        self.assertIn("05_tracing/create_evaluation_jsonl.py", script)
        self.assertIn("--trace-dir", script)
        self.assertIn("--trace-glob", script)
        self.assertIn("--output-file", script)


if __name__ == "__main__":
    unittest.main()
