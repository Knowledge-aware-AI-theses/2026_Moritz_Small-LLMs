#!/usr/bin/env bash
# CPU job: combine trace outputs into fact-shaped evaluation JSONL.
#SBATCH --job-name=olmo2ir-eval-jsonl
#SBATCH --partition=romeo
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --time=02:00:00
#SBATCH --cpus-per-task=1
#SBATCH --mem=32G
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

: "${OLMO2IR_FACT_DIR:=02_vocabulary/topicClassificationInputData}"
: "${OLMO2IR_FACT_GLOB:=*.jsonl}"
: "${OLMO2IR_EVALUATION_TRACE_DIR:=05_tracing/outputs}"
: "${OLMO2IR_EVALUATION_TRACE_GLOB:=*_sentence_traces.jsonl}"
: "${OLMO2IR_EVALUATION_OUTPUT_FILE:=05_tracing/outputs/evaluation/top3_sentence_matches.jsonl}"
: "${OLMO2IR_EVALUATION_TOP_K:=3}"
: "${OLMO2IR_INDEX_DIR:=04_index/outputs}"
: "${OLMO2IR_TRACE_INDEX:=$OLMO2IR_INDEX_DIR/index_stopword_filtered.duckdb}"
: "${OLMO2IR_EVALUATION_INDEX:=$OLMO2IR_TRACE_INDEX}"

EXTRA_ARGS=()
if [[ -n "$OLMO2IR_EVALUATION_INDEX" ]]; then
  EXTRA_ARGS+=(--index "$OLMO2IR_EVALUATION_INDEX")
fi

export OMP_NUM_THREADS="${OMP_NUM_THREADS:-1}"
export MKL_NUM_THREADS="${MKL_NUM_THREADS:-1}"
export OPENBLAS_NUM_THREADS="${OPENBLAS_NUM_THREADS:-1}"
export NUMEXPR_NUM_THREADS="${NUMEXPR_NUM_THREADS:-1}"
export PYTHONFAULTHANDLER="${PYTHONFAULTHANDLER:-1}"

echo "[slurm:05_create_evaluation_jsonl] input_dir=$OLMO2IR_FACT_DIR"
echo "[slurm:05_create_evaluation_jsonl] input_glob=$OLMO2IR_FACT_GLOB"
echo "[slurm:05_create_evaluation_jsonl] trace_dir=$OLMO2IR_EVALUATION_TRACE_DIR"
echo "[slurm:05_create_evaluation_jsonl] trace_glob=$OLMO2IR_EVALUATION_TRACE_GLOB"
echo "[slurm:05_create_evaluation_jsonl] output_file=$OLMO2IR_EVALUATION_OUTPUT_FILE"
echo "[slurm:05_create_evaluation_jsonl] top_k=$OLMO2IR_EVALUATION_TOP_K"
echo "[slurm:05_create_evaluation_jsonl] index=${OLMO2IR_EVALUATION_INDEX:-none}"

python -u 05_tracing/create_evaluation_jsonl.py \
  --input-dir "$OLMO2IR_FACT_DIR" \
  --input-glob "$OLMO2IR_FACT_GLOB" \
  --trace-dir "$OLMO2IR_EVALUATION_TRACE_DIR" \
  --trace-glob "$OLMO2IR_EVALUATION_TRACE_GLOB" \
  --output-file "$OLMO2IR_EVALUATION_OUTPUT_FILE" \
  --top-k "$OLMO2IR_EVALUATION_TOP_K" \
  "${EXTRA_ARGS[@]}"
