#!/usr/bin/env bash
#SBATCH --job-name=olmo2ir-index
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --time=24:00:00
#SBATCH --cpus-per-task=16
#SBATCH --mem=256G
#SBATCH --output=logs/%x-%j.out
#SBATCH --error=logs/%x-%j.err

set -euo pipefail

module load release/25.06
module load GCCcore/13.3.0
module load Python/3.12.3

PROJECT_ROOT="$(cd "${OLMO2IR_PROJECT_ROOT:-${SLURM_SUBMIT_DIR:-$PWD}}" && pwd)"
if [[ ! -d "$PROJECT_ROOT/04_index" || ! -d "$PROJECT_ROOT/slurm" ]]; then
  echo "Project root not found: $PROJECT_ROOT" >&2
  echo "Submit from the Olmo2IR repository root or set OLMO2IR_PROJECT_ROOT." >&2
  exit 1
fi

cd "$PROJECT_ROOT"
mkdir -p logs
source "${OLMO2IR_VENV:-$PROJECT_ROOT/../.venv}/bin/activate"

: "${OLMO2IR_LEXICAL_SUBCORPUS_DIR:=03_subcorpus/outputs/topic_syntactic_filter}"
: "${OLMO2IR_SEMANTIC_RESCUE_DIR:=03_subcorpus/outputs/semantic_rescue}"
: "${OLMO2IR_INDEX_DIR:=04_index/outputs}"

SUBCORPUS_ARGS=(--subcorpus "$OLMO2IR_LEXICAL_SUBCORPUS_DIR")
if [[ "${OLMO2IR_INCLUDE_SEMANTIC_RESCUE:-}" == "1" ]]; then
  SUBCORPUS_ARGS+=(--subcorpus "$OLMO2IR_SEMANTIC_RESCUE_DIR")
elif [[ -d "$OLMO2IR_SEMANTIC_RESCUE_DIR/sentence_postings" ]]; then
  SUBCORPUS_ARGS+=(--subcorpus "$OLMO2IR_SEMANTIC_RESCUE_DIR")
fi

EXTRA_ARGS=()
if [[ "${OLMO2IR_INDEX_FINALIZE_ONLY:-0}" == "1" ]]; then
  EXTRA_ARGS+=(--finalize-only)
fi
if [[ "${OLMO2IR_SKIP_INDEX_LEXICON_JSONL:-1}" == "1" ]]; then
  EXTRA_ARGS+=(--skip-lexicon-jsonl)
fi
if [[ "${OLMO2IR_SKIP_INDEX_DOCUMENT_STATS:-1}" == "1" ]]; then
  EXTRA_ARGS+=(--skip-document-stats)
fi

echo "[slurm:04_index] start $(date -Iseconds)"
echo "[slurm:04_index] project_root=$PROJECT_ROOT"
echo "[slurm:04_index] output_dir=$OLMO2IR_INDEX_DIR"
echo "[slurm:04_index] partitions=${OLMO2IR_INDEX_PARTITIONS:-64}"
echo "[slurm:04_index] duckdb_threads=${SLURM_CPUS_PER_TASK:-16}"
echo "[slurm:04_index] memory_limit=${OLMO2IR_DUCKDB_MEMORY_LIMIT:-220GB}"
echo "[slurm:04_index] extra_args=${EXTRA_ARGS[*]:-(none)}"
printf '[slurm:04_index] subcorpus_args=%q ' "${SUBCORPUS_ARGS[@]}"
printf '\n'

python -u 04_index/build_index.py \
  "${SUBCORPUS_ARGS[@]}" \
  --output-dir "$OLMO2IR_INDEX_DIR" \
  --partitions "${OLMO2IR_INDEX_PARTITIONS:-64}" \
  --duckdb-threads "${SLURM_CPUS_PER_TASK:-16}" \
  --memory-limit "${OLMO2IR_DUCKDB_MEMORY_LIMIT:-220GB}" \
  "${EXTRA_ARGS[@]}"

echo "[slurm:04_index] done $(date -Iseconds)"
