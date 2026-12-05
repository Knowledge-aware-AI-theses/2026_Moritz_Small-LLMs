#!/usr/bin/env bash
# Sparse exact TF-IDF job: CPU impact-ordered retrieval.
#SBATCH --job-name=olmo2ir-sparse-tfidf
#SBATCH --partition=romeo
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --time=08:00:00
#SBATCH --cpus-per-task=128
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
: "${OLMO2IR_TFIDF_REPRESENTATIONS_DIR:=05_tracing/outputs/sent_tfidf_representations}"
: "${OLMO2IR_SPARSE_TFIDF_REPRESENTATIONS:=$OLMO2IR_TFIDF_REPRESENTATIONS_DIR/tfidf_representations.jsonl}"
: "${OLMO2IR_SPARSE_TFIDF_TRACING_DIR:=05_tracing/outputs/raw_sentences_sparse_tfidf_traces}"
: "${OLMO2IR_SPARSE_CACHE_DIR:=05_tracing/outputs/sparse_retrieval_cache/tfidf_stopword_filtered}"
: "${OLMO2IR_TRACE_TOP_K:=100}"
: "${OLMO2IR_SPARSE_QUERY_BATCH_SIZE:=1024}"
: "${OLMO2IR_SPARSE_SCORE_WORKERS:=${SLURM_CPUS_PER_TASK:-1}}"
: "${OLMO2IR_SPARSE_IMPACT_CHECK_EVERY:=1024}"
: "${OLMO2IR_SPARSE_PROGRESS_EVERY:=100}"
: "${OLMO2IR_SPARSE_TIMING_EVERY:=64}"
: "${OLMO2IR_SPARSE_CACHE_WORKERS:=${SLURM_CPUS_PER_TASK:-1}}"

EXTRA_ARGS=()
if [[ "${OLMO2IR_TRACE_RESUME:-0}" == "1" ]]; then
  EXTRA_ARGS+=(--resume)
fi
if [[ "${OLMO2IR_SPARSE_REBUILD_CACHE:-0}" == "1" ]]; then
  EXTRA_ARGS+=(--rebuild-sparse-cache)
fi

export OMP_NUM_THREADS="${OMP_NUM_THREADS:-1}"
export MKL_NUM_THREADS="${MKL_NUM_THREADS:-1}"
export OPENBLAS_NUM_THREADS="${OPENBLAS_NUM_THREADS:-1}"
export NUMEXPR_NUM_THREADS="${NUMEXPR_NUM_THREADS:-1}"
export PYTHONFAULTHANDLER="${PYTHONFAULTHANDLER:-1}"

echo "[slurm:05_trace_sparse_tfidf] trace_index=$OLMO2IR_TRACE_INDEX"
echo "[slurm:05_trace_sparse_tfidf] representations=$OLMO2IR_SPARSE_TFIDF_REPRESENTATIONS"
echo "[slurm:05_trace_sparse_tfidf] output_dir=$OLMO2IR_SPARSE_TFIDF_TRACING_DIR"
echo "[slurm:05_trace_sparse_tfidf] sparse_cache_dir=$OLMO2IR_SPARSE_CACHE_DIR"
echo "[slurm:05_trace_sparse_tfidf] scorer=impact"
echo "[slurm:05_trace_sparse_tfidf] score_workers=$OLMO2IR_SPARSE_SCORE_WORKERS"
echo "[slurm:05_trace_sparse_tfidf] impact_check_every=$OLMO2IR_SPARSE_IMPACT_CHECK_EVERY"
echo "[slurm:05_trace_sparse_tfidf] query_batch_size=$OLMO2IR_SPARSE_QUERY_BATCH_SIZE"
echo "[slurm:05_trace_sparse_tfidf] sparse_cache_workers=$OLMO2IR_SPARSE_CACHE_WORKERS"
echo "[slurm:05_trace_sparse_tfidf] extra_args=${EXTRA_ARGS[*]:-(none)}"

python -u 05_tracing/trace_sparse_tfidf.py \
  --index "$OLMO2IR_TRACE_INDEX" \
  --representations "$OLMO2IR_SPARSE_TFIDF_REPRESENTATIONS" \
  --output-dir "$OLMO2IR_SPARSE_TFIDF_TRACING_DIR" \
  --sparse-cache-dir "$OLMO2IR_SPARSE_CACHE_DIR" \
  --top-k "$OLMO2IR_TRACE_TOP_K" \
  --query-batch-size "$OLMO2IR_SPARSE_QUERY_BATCH_SIZE" \
  --sparse-cache-workers "$OLMO2IR_SPARSE_CACHE_WORKERS" \
  --score-workers "$OLMO2IR_SPARSE_SCORE_WORKERS" \
  --impact-check-every "$OLMO2IR_SPARSE_IMPACT_CHECK_EVERY" \
  --progress-every "$OLMO2IR_SPARSE_PROGRESS_EVERY" \
  --timing-every "$OLMO2IR_SPARSE_TIMING_EVERY" \
  "${EXTRA_ARGS[@]}"
