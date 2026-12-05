#!/usr/bin/env bash
#SBATCH --job-name=olmo2ir-topic-syntax
#SBATCH --partition=romeo
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --time=01:00:00
#SBATCH --cpus-per-task=6
#SBATCH --mem=64G
#SBATCH --output=logs/%x-%j.out
#SBATCH --error=logs/%x-%j.err

set -euo pipefail

module load release/25.06
module load GCCcore/13.3.0
module load Python/3.12.3

PROJECT_ROOT="$(cd "${OLMO2IR_PROJECT_ROOT:-${SLURM_SUBMIT_DIR:-$PWD}}" && pwd)"
if [[ ! -d "$PROJECT_ROOT/03_subcorpus" || ! -d "$PROJECT_ROOT/slurm" ]]; then
  echo "Project root not found: $PROJECT_ROOT" >&2
  echo "Submit from the Olmo2IR repository root or set OLMO2IR_PROJECT_ROOT." >&2
  exit 1
fi

cd "$PROJECT_ROOT"
mkdir -p logs
source "$PROJECT_ROOT/slurm/hf_cache_env.sh"
source "${OLMO2IR_VENV:-$PROJECT_ROOT/../.venv}/bin/activate"
source "$PROJECT_ROOT/slurm/weborganizer_fasttext_model.sh"

: "${OLMO2IR_DATA_ROOT:?Set OLMO2IR_DATA_ROOT to the downloaded olmo-mix-1124 root.}"
: "${OLMO2IR_TOPIC_COLLECTION:=02_vocabulary/outputs/facts_topic_collection}"
: "${OLMO2IR_VOCABULARY:=02_vocabulary/outputs/query_entities_frequency_filtered.jsonl}"
: "${OLMO2IR_LEXICAL_SUBCORPUS_DIR:=03_subcorpus/outputs/topic_syntactic_filter}"
: "${OLMO2IR_TOPIC_SYNTACTIC_WORKERS:=${SLURM_CPUS_PER_TASK:-32}}"
: "${OLMO2IR_MAX_TARGET_TOPICS:=8}"

export OMP_NUM_THREADS="${OMP_NUM_THREADS:-1}"
export MKL_NUM_THREADS="${MKL_NUM_THREADS:-1}"
export OPENBLAS_NUM_THREADS="${OPENBLAS_NUM_THREADS:-1}"
export NUMEXPR_NUM_THREADS="${NUMEXPR_NUM_THREADS:-1}"

EXTRA_ARGS=()
if [[ -n "${OLMO2IR_SUBSET:-}" ]]; then
  EXTRA_ARGS+=(--subset "$OLMO2IR_SUBSET")
fi
if [[ -n "${OLMO2IR_MAX_DOCS_PER_SHARD:-}" ]]; then
  EXTRA_ARGS+=(--max-docs-per-shard "$OLMO2IR_MAX_DOCS_PER_SHARD")
fi
if [[ -n "${OLMO2IR_INPUT_SHARD:-}" ]]; then
  EXTRA_ARGS+=(--input-shard "$OLMO2IR_INPUT_SHARD")
fi
if [[ -n "${OLMO2IR_INPUT_MANIFEST:-}" ]]; then
  EXTRA_ARGS+=(--input-manifest "$OLMO2IR_INPUT_MANIFEST")
fi

python -u 03_subcorpus/topic_syntactic_filter.py \
  --input-root "$OLMO2IR_DATA_ROOT" \
  --topic-collection "$OLMO2IR_TOPIC_COLLECTION" \
  --vocabulary "$OLMO2IR_VOCABULARY" \
  --output-dir "$OLMO2IR_LEXICAL_SUBCORPUS_DIR" \
  --fasttext-model "$OLMO2IR_WEBORGANIZER_FASTTEXT_MODEL" \
  --top-k "${OLMO2IR_TOPIC_TOP_K:-2}" \
  --max-target-topics "$OLMO2IR_MAX_TARGET_TOPICS" \
  --min-score "${OLMO2IR_TOPIC_MIN_SCORE:-0.0}" \
  --rows-per-file "${OLMO2IR_ROWS_PER_FILE:-5000}" \
  --docs-per-task "${OLMO2IR_DOCS_PER_TASK:-512}" \
  --pending-tasks-per-worker "${OLMO2IR_PENDING_TASKS_PER_WORKER:-4}" \
  --progress-interval-seconds "${OLMO2IR_PROGRESS_INTERVAL_SECONDS:-60}" \
  --workers "$OLMO2IR_TOPIC_SYNTACTIC_WORKERS" \
  --parallelism-mode "${OLMO2IR_PARALLELISM_MODE:-batch}" \
  --multiprocessing-start-method "${OLMO2IR_MULTIPROCESSING_START_METHOD:-spawn}" \
  "${EXTRA_ARGS[@]}"
