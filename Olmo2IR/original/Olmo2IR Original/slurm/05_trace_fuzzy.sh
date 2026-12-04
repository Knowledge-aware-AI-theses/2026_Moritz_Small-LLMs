#!/usr/bin/env bash
# CPU job: submit on Romeo.
#SBATCH --job-name=olmo2ir-trace-fuz
#SBATCH --partition=romeo
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --time=08:00:00
#SBATCH --cpus-per-task=16
#SBATCH --mem=256G
#SBATCH --output=logs/%x-%j.out
#SBATCH --error=logs/%x-%j.err

set -euo pipefail

module load release/25.06
module load GCCcore/13.3.0
module load Python/3.12.3

PROJECT_ROOT="$(cd "${OLMO2IR_PROJECT_ROOT:-${SLURM_SUBMIT_DIR:-$PWD}}" && pwd)"
if [[ ! -d "$PROJECT_ROOT/05_tracing" || ! -d "$PROJECT_ROOT/slurm" ]]; then
  echo "Project root not found: $PROJECT_ROOT" >&2
  echo "Submit from the Olmo2IR repository root or set OLMO2IR_PROJECT_ROOT." >&2
  exit 1
fi

cd "$PROJECT_ROOT"
mkdir -p logs
source "${OLMO2IR_VENV:-$PROJECT_ROOT/../.venv}/bin/activate"

: "${OLMO2IR_INDEX_DIR:=04_index/outputs}"
: "${OLMO2IR_TRACE_INDEX:=$OLMO2IR_INDEX_DIR/index_stopword_filtered.duckdb}"
: "${OLMO2IR_KGRAM_REPRESENTATIONS_DIR:=05_tracing/outputs/kgram_representations}"
: "${OLMO2IR_FUZZY_TRACING_DIR:=05_tracing/outputs/fuzzy_traces}"
: "${OLMO2IR_TRACE_TOP_K:=100}"
: "${OLMO2IR_TRACE_DUCKDB_MEMORY_LIMIT:=200GB}"
: "${OLMO2IR_TRACE_CACHE_INDEX:=all}"
: "${OLMO2IR_TRACE_PROGRESS_EVERY:=10}"
: "${OLMO2IR_TRACE_TIMING_EVERY:=1}"

export OMP_NUM_THREADS="${OMP_NUM_THREADS:-${SLURM_CPUS_PER_TASK:-16}}"
export MKL_NUM_THREADS="${MKL_NUM_THREADS:-$OMP_NUM_THREADS}"
export OPENBLAS_NUM_THREADS="${OPENBLAS_NUM_THREADS:-$OMP_NUM_THREADS}"
export NUMEXPR_NUM_THREADS="${NUMEXPR_NUM_THREADS:-$OMP_NUM_THREADS}"

echo "[slurm:05_trace_fuzzy] trace_index=$OLMO2IR_TRACE_INDEX"
echo "[slurm:05_trace_fuzzy] representations=$OLMO2IR_KGRAM_REPRESENTATIONS_DIR"
echo "[slurm:05_trace_fuzzy] output_dir=$OLMO2IR_FUZZY_TRACING_DIR"
echo "[slurm:05_trace_fuzzy] cache_index=$OLMO2IR_TRACE_CACHE_INDEX"
echo "[slurm:05_trace_fuzzy] cache_dir=${OLMO2IR_TRACE_CACHE_DIR:-auto}"
echo "[slurm:05_trace_fuzzy] timing_every=$OLMO2IR_TRACE_TIMING_EVERY"

python -u 05_tracing/trace_fuzzy.py \
  --index "$OLMO2IR_TRACE_INDEX" \
  --representations-dir "$OLMO2IR_KGRAM_REPRESENTATIONS_DIR" \
  --output-dir "$OLMO2IR_FUZZY_TRACING_DIR" \
  --top-k "$OLMO2IR_TRACE_TOP_K" \
  --candidate-score-mode "${OLMO2IR_FUZZY_CANDIDATE_SCORE_MODE:-jaccard}" \
  --candidate-selection-mode "${OLMO2IR_FUZZY_CANDIDATE_SELECTION_MODE:-best}" \
  --candidate-selection-cutoff "${OLMO2IR_FUZZY_CANDIDATE_SELECTION_CUTOFF:-1.0}" \
  --sentence-score-mode "${OLMO2IR_FUZZY_SENTENCE_SCORE_MODE:-jaccard}" \
  --min-fuzzy-term-length "${OLMO2IR_MIN_FUZZY_TERM_LENGTH:-1}" \
  --max-edit-distance "${OLMO2IR_MAX_EDIT_DISTANCE:-2}" \
  --duckdb-threads "${SLURM_CPUS_PER_TASK:-16}" \
  --memory-limit "$OLMO2IR_TRACE_DUCKDB_MEMORY_LIMIT" \
  --cache-index "$OLMO2IR_TRACE_CACHE_INDEX" \
  --progress-every "$OLMO2IR_TRACE_PROGRESS_EVERY" \
  --timing-every "$OLMO2IR_TRACE_TIMING_EVERY"
