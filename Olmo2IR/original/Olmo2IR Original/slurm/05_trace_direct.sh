#!/usr/bin/env bash
# CPU job: submit on Romeo.
#SBATCH --job-name=olmo2ir-trace-dir
#SBATCH --partition=romeo
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --time=02:00:00
#SBATCH --cpus-per-task=32
#SBATCH --mem=320G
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
: "${OLMO2IR_DIRECT_TRACING_DIR:=05_tracing/outputs/direct_traces}"
: "${OLMO2IR_TRACE_TOP_K:=100}"
: "${OLMO2IR_TRACE_DUCKDB_MEMORY_LIMIT:=240GB}"
: "${OLMO2IR_TRACE_CACHE_INDEX:=all}"
: "${OLMO2IR_TRACE_CACHE_BM25_POSTINGS:=1}"
: "${OLMO2IR_TRACE_PROGRESS_EVERY:=10}"
: "${OLMO2IR_TRACE_TIMING_EVERY:=64}"
: "${OLMO2IR_DIRECT_QUERY_BATCH_SIZE:=32}"
: "${OLMO2IR_TRACE_CACHE_ROOT:=05_tracing/outputs/direct_trace_cache}"
: "${OLMO2IR_TRACE_CACHE_DIR:=$OLMO2IR_TRACE_CACHE_ROOT/${SLURM_JOB_ID:-manual}}"
: "${OLMO2IR_TRACE_MEM_MONITOR_EVERY:=30}"
: "${OLMO2IR_TRACE_CACHE_DISABLED_COMPRESSION:=alprd,fsst,bitpacking}"
: "${OLMO2IR_TRACE_CACHE_FORCE_COMPRESSION:=uncompressed}"
mkdir -p "$OLMO2IR_TRACE_CACHE_DIR"
export OLMO2IR_TRACE_CACHE_DIR
export OLMO2IR_TRACE_CACHE_DISABLED_COMPRESSION
export OLMO2IR_TRACE_CACHE_FORCE_COMPRESSION

EXTRA_ARGS=()
if [[ "${OLMO2IR_TRACE_RESUME:-0}" == "1" ]]; then
  EXTRA_ARGS+=(--resume)
fi
if [[ "$OLMO2IR_TRACE_CACHE_BM25_POSTINGS" == "1" ]]; then
  EXTRA_ARGS+=(--cache-bm25-postings)
fi

export OMP_NUM_THREADS="${OMP_NUM_THREADS:-${SLURM_CPUS_PER_TASK:-16}}"
export MKL_NUM_THREADS="${MKL_NUM_THREADS:-$OMP_NUM_THREADS}"
export OPENBLAS_NUM_THREADS="${OPENBLAS_NUM_THREADS:-$OMP_NUM_THREADS}"
export NUMEXPR_NUM_THREADS="${NUMEXPR_NUM_THREADS:-$OMP_NUM_THREADS}"
export PYTHONFAULTHANDLER="${PYTHONFAULTHANDLER:-1}"
export MALLOC_ARENA_MAX="${MALLOC_ARENA_MAX:-4}"

echo "[slurm:05_trace_direct] trace_index=$OLMO2IR_TRACE_INDEX"
echo "[slurm:05_trace_direct] representations=$OLMO2IR_KGRAM_REPRESENTATIONS_DIR"
echo "[slurm:05_trace_direct] output_dir=$OLMO2IR_DIRECT_TRACING_DIR"
echo "[slurm:05_trace_direct] cache_index=$OLMO2IR_TRACE_CACHE_INDEX"
echo "[slurm:05_trace_direct] cache_bm25_postings=$OLMO2IR_TRACE_CACHE_BM25_POSTINGS"
echo "[slurm:05_trace_direct] cache_dir=${OLMO2IR_TRACE_CACHE_DIR:-auto}"
echo "[slurm:05_trace_direct] cache_disabled_compression=$OLMO2IR_TRACE_CACHE_DISABLED_COMPRESSION"
echo "[slurm:05_trace_direct] cache_force_compression=${OLMO2IR_TRACE_CACHE_FORCE_COMPRESSION:-auto}"
echo "[slurm:05_trace_direct] timing_every=$OLMO2IR_TRACE_TIMING_EVERY"
echo "[slurm:05_trace_direct] query_batch_size=$OLMO2IR_DIRECT_QUERY_BATCH_SIZE"
echo "[slurm:05_trace_direct] mem_monitor_every=$OLMO2IR_TRACE_MEM_MONITOR_EVERY"
echo "[slurm:05_trace_direct] extra_args=${EXTRA_ARGS[*]:-(none)}"

TRACE_CMD=(python -u 05_tracing/trace_direct.py
  --index "$OLMO2IR_TRACE_INDEX" \
  --representations-dir "$OLMO2IR_KGRAM_REPRESENTATIONS_DIR" \
  --output-dir "$OLMO2IR_DIRECT_TRACING_DIR" \
  --top-k "$OLMO2IR_TRACE_TOP_K" \
  --k1 "${OLMO2IR_BM25_K1:-1.2}" \
  --b "${OLMO2IR_BM25_B:-0.75}" \
  --term-resolver "${OLMO2IR_DIRECT_TERM_RESOLVER:-kgram}" \
  --candidate-score-mode "${OLMO2IR_DIRECT_CANDIDATE_SCORE_MODE:-jaccard}" \
  --candidate-selection-mode "${OLMO2IR_DIRECT_CANDIDATE_SELECTION_MODE:-best}" \
  --candidate-selection-cutoff "${OLMO2IR_DIRECT_CANDIDATE_SELECTION_CUTOFF:-1.0}" \
  --min-kgram-term-length "${OLMO2IR_DIRECT_MIN_KGRAM_TERM_LENGTH:-1}" \
  --max-edit-distance "${OLMO2IR_DIRECT_MAX_EDIT_DISTANCE:-2}" \
  --duckdb-threads "${SLURM_CPUS_PER_TASK:-16}" \
  --memory-limit "$OLMO2IR_TRACE_DUCKDB_MEMORY_LIMIT" \
  --cache-index "$OLMO2IR_TRACE_CACHE_INDEX" \
  --cache-dir "$OLMO2IR_TRACE_CACHE_DIR" \
  --progress-every "$OLMO2IR_TRACE_PROGRESS_EVERY" \
  --timing-every "$OLMO2IR_TRACE_TIMING_EVERY" \
  --query-batch-size "$OLMO2IR_DIRECT_QUERY_BATCH_SIZE" \
  "${EXTRA_ARGS[@]}")

"${TRACE_CMD[@]}" &
TRACE_PID=$!

MEM_MONITOR_PID=""
if [[ "$OLMO2IR_TRACE_MEM_MONITOR_EVERY" != "0" ]]; then
  MEM_LOG="logs/${SLURM_JOB_NAME:-olmo2ir-trace-dir}-${SLURM_JOB_ID:-manual}.mem.tsv"
  echo -e "timestamp\tpid\tvmrss_kb\tvmhwm_kb\tvmsize_kb\tthreads" > "$MEM_LOG"
  (
    while kill -0 "$TRACE_PID" 2>/dev/null; do
      vmrss_kb="na"
      vmhwm_kb="na"
      vmsize_kb="na"
      threads="na"
      if [[ -r "/proc/$TRACE_PID/status" ]]; then
        vmrss_kb="$(awk '/^VmRSS:/ {print $2}' "/proc/$TRACE_PID/status")"
        vmhwm_kb="$(awk '/^VmHWM:/ {print $2}' "/proc/$TRACE_PID/status")"
        vmsize_kb="$(awk '/^VmSize:/ {print $2}' "/proc/$TRACE_PID/status")"
        threads="$(awk '/^Threads:/ {print $2}' "/proc/$TRACE_PID/status")"
      fi
      echo -e "$(date -Is)\t$TRACE_PID\t${vmrss_kb:-na}\t${vmhwm_kb:-na}\t${vmsize_kb:-na}\t${threads:-na}" >> "$MEM_LOG"
      sleep "$OLMO2IR_TRACE_MEM_MONITOR_EVERY"
    done
  ) &
  MEM_MONITOR_PID=$!
fi

set +e
wait "$TRACE_PID"
TRACE_STATUS=$?
set -e

if [[ -n "$MEM_MONITOR_PID" ]]; then
  kill "$MEM_MONITOR_PID" 2>/dev/null || true
  wait "$MEM_MONITOR_PID" 2>/dev/null || true
fi

exit "$TRACE_STATUS"
