#!/usr/bin/env bash
# Semantic job: submit on Alpha.
#SBATCH --job-name=olmo2ir-trace-sem
#SBATCH --partition=alpha
#SBATCH --gres=gpu:1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --time=02:00:00
#SBATCH --cpus-per-task=2
#SBATCH --mem=64G
#SBATCH --output=logs/%x-%j.out
#SBATCH --error=logs/%x-%j.err

set -euo pipefail

module load release/25.06
module load GCCcore/13.3.0
module load Python/3.12.3
module load CUDA/12.8.0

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
: "${OLMO2IR_SEMANTIC_INDEX_DIR:=$OLMO2IR_INDEX_DIR/semantic_sentence_index}"
: "${OLMO2IR_SEMANTIC_REPRESENTATIONS_DIR:=05_tracing/outputs/sent_semantic_representations/}"
: "${OLMO2IR_SEMANTIC_TRACING_DIR:=05_tracing/outputs/raw_sentences_semantic_traces}"
: "${OLMO2IR_TRACE_TOP_K:=100}"
: "${OLMO2IR_SEMANTIC_TRACE_DUCKDB_MEMORY_LIMIT:=${OLMO2IR_TRACE_DUCKDB_MEMORY_LIMIT:-48GB}}"
: "${OLMO2IR_SEMANTIC_VECTOR_LOAD_MODE:=mmap}"
: "${OLMO2IR_SEMANTIC_SCORE_BACKEND:=torch}"
: "${OLMO2IR_SEMANTIC_SCORE_DEVICE:=cuda}"
: "${OLMO2IR_SEMANTIC_QUERY_BATCH_SIZE:=64}"

export OMP_NUM_THREADS="${OMP_NUM_THREADS:-1}"
export MKL_NUM_THREADS="${MKL_NUM_THREADS:-1}"
export OPENBLAS_NUM_THREADS="${OPENBLAS_NUM_THREADS:-1}"
export NUMEXPR_NUM_THREADS="${NUMEXPR_NUM_THREADS:-1}"

echo "[slurm:05_trace_semantic] semantic_index=$OLMO2IR_SEMANTIC_INDEX_DIR"
echo "[slurm:05_trace_semantic] representations=$OLMO2IR_SEMANTIC_REPRESENTATIONS_DIR"
echo "[slurm:05_trace_semantic] output_dir=$OLMO2IR_SEMANTIC_TRACING_DIR"
echo "[slurm:05_trace_semantic] vector_load_mode=$OLMO2IR_SEMANTIC_VECTOR_LOAD_MODE"
echo "[slurm:05_trace_semantic] score_backend=$OLMO2IR_SEMANTIC_SCORE_BACKEND"
echo "[slurm:05_trace_semantic] score_device=$OLMO2IR_SEMANTIC_SCORE_DEVICE"
echo "[slurm:05_trace_semantic] query_batch_size=$OLMO2IR_SEMANTIC_QUERY_BATCH_SIZE"

python -u 05_tracing/trace_semantic.py \
  --semantic-index "$OLMO2IR_SEMANTIC_INDEX_DIR" \
  --index "$OLMO2IR_INDEX_DIR" \
  --representations-dir "$OLMO2IR_SEMANTIC_REPRESENTATIONS_DIR" \
  --output-dir "$OLMO2IR_SEMANTIC_TRACING_DIR" \
  --top-k "$OLMO2IR_TRACE_TOP_K" \
  --score-chunk-size "${OLMO2IR_SEMANTIC_SCORE_CHUNK_SIZE:-250000}" \
  --query-batch-size "$OLMO2IR_SEMANTIC_QUERY_BATCH_SIZE" \
  --score-backend "$OLMO2IR_SEMANTIC_SCORE_BACKEND" \
  --score-device "$OLMO2IR_SEMANTIC_SCORE_DEVICE" \
  --vector-load-mode "$OLMO2IR_SEMANTIC_VECTOR_LOAD_MODE" \
  --duckdb-threads "${SLURM_CPUS_PER_TASK:-1}" \
  --memory-limit "$OLMO2IR_SEMANTIC_TRACE_DUCKDB_MEMORY_LIMIT"
