#!/usr/bin/env bash
# Sparse k-gram TF-IDF job: CPU impact-ordered retrieval.
#SBATCH --job-name=olmo2ir-sparse-kgram
#SBATCH --partition=romeo
#SBATCH --licenses=quokka
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --time=8:00:00
#SBATCH --cpus-per-task=128
#SBATCH --mem=396G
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
: "${OLMO2IR_KGRAM_REPRESENTATIONS_DIR:=05_tracing/outputs/sent_kgram_representations}"
: "${OLMO2IR_SPARSE_KGRAM_REPRESENTATIONS:=$OLMO2IR_KGRAM_REPRESENTATIONS_DIR/kgram_representations.jsonl}"
: "${OLMO2IR_SPARSE_KGRAM_TRACING_DIR:=05_tracing/outputs/raw_sentences_sparse_kgram_traces}"
: "${OLMO2IR_SPARSE_CACHE_DIR:=05_tracing/outputs/sparse_retrieval_cache/tfidf_stopword_filtered}"
: "${OLMO2IR_TRACE_TOP_K:=100}"
: "${OLMO2IR_SPARSE_QUERY_BATCH_SIZE:=1024}"
: "${OLMO2IR_SPARSE_SCORE_WORKERS:=${SLURM_CPUS_PER_TASK:-1}}"
: "${OLMO2IR_SPARSE_IMPACT_CHECK_EVERY:=256}"
: "${OLMO2IR_SPARSE_PROGRESS_EVERY:=100}"
: "${OLMO2IR_SPARSE_TIMING_EVERY:=64}"
: "${OLMO2IR_SPARSE_CACHE_WORKERS:=${SLURM_CPUS_PER_TASK:-1}}"
: "${OLMO2IR_SPARSE_KGRAM_SIZE:=3}"
: "${OLMO2IR_SPARSE_CANDIDATE_SELECTION_MODE:=best}"
: "${OLMO2IR_SPARSE_CANDIDATE_SELECTION_CUTOFF:=1.0}"
: "${OLMO2IR_SPARSE_MIN_KGRAM_TERM_LENGTH:=1}"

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

echo "[slurm:05_trace_sparse_kgram] trace_index=$OLMO2IR_TRACE_INDEX"
echo "[slurm:05_trace_sparse_kgram] representations=$OLMO2IR_SPARSE_KGRAM_REPRESENTATIONS"
echo "[slurm:05_trace_sparse_kgram] output_dir=$OLMO2IR_SPARSE_KGRAM_TRACING_DIR"
echo "[slurm:05_trace_sparse_kgram] sparse_cache_dir=$OLMO2IR_SPARSE_CACHE_DIR"
echo "[slurm:05_trace_sparse_kgram] scorer=impact"
echo "[slurm:05_trace_sparse_kgram] score_workers=$OLMO2IR_SPARSE_SCORE_WORKERS"
echo "[slurm:05_trace_sparse_kgram] impact_check_every=$OLMO2IR_SPARSE_IMPACT_CHECK_EVERY"
echo "[slurm:05_trace_sparse_kgram] query_batch_size=$OLMO2IR_SPARSE_QUERY_BATCH_SIZE"
echo "[slurm:05_trace_sparse_kgram] sparse_cache_workers=$OLMO2IR_SPARSE_CACHE_WORKERS"
echo "[slurm:05_trace_sparse_kgram] kgram_size=$OLMO2IR_SPARSE_KGRAM_SIZE"
echo "[slurm:05_trace_sparse_kgram] candidate_selection_mode=$OLMO2IR_SPARSE_CANDIDATE_SELECTION_MODE"
echo "[slurm:05_trace_sparse_kgram] candidate_selection_cutoff=$OLMO2IR_SPARSE_CANDIDATE_SELECTION_CUTOFF"
echo "[slurm:05_trace_sparse_kgram] extra_args=${EXTRA_ARGS[*]:-(none)}"

python -u 05_tracing/trace_sparse_kgram.py \
  --index "$OLMO2IR_TRACE_INDEX" \
  --representations "$OLMO2IR_SPARSE_KGRAM_REPRESENTATIONS" \
  --output-dir "$OLMO2IR_SPARSE_KGRAM_TRACING_DIR" \
  --sparse-cache-dir "$OLMO2IR_SPARSE_CACHE_DIR" \
  --top-k "$OLMO2IR_TRACE_TOP_K" \
  --query-batch-size "$OLMO2IR_SPARSE_QUERY_BATCH_SIZE" \
  --sparse-cache-workers "$OLMO2IR_SPARSE_CACHE_WORKERS" \
  --score-workers "$OLMO2IR_SPARSE_SCORE_WORKERS" \
  --impact-check-every "$OLMO2IR_SPARSE_IMPACT_CHECK_EVERY" \
  --progress-every "$OLMO2IR_SPARSE_PROGRESS_EVERY" \
  --timing-every "$OLMO2IR_SPARSE_TIMING_EVERY" \
  --kgram-size "$OLMO2IR_SPARSE_KGRAM_SIZE" \
  --candidate-selection-mode "$OLMO2IR_SPARSE_CANDIDATE_SELECTION_MODE" \
  --candidate-selection-cutoff "$OLMO2IR_SPARSE_CANDIDATE_SELECTION_CUTOFF" \
  --min-kgram-term-length "$OLMO2IR_SPARSE_MIN_KGRAM_TERM_LENGTH" \
  "${EXTRA_ARGS[@]}"
