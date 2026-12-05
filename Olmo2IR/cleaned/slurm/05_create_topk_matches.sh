#!/usr/bin/env bash
# CPU job: export literal top-k sentence matches per query, one file per method.
#SBATCH --job-name=olmo2ir-topk-matches
#SBATCH --partition=romeo
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --time=02:00:00
#SBATCH --cpus-per-task=1
#SBATCH --mem=64G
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

: "${OLMO2IR_EVALUATION_TRACE_DIR:=05_tracing/outputs}"
: "${OLMO2IR_EVALUATION_TRACE_GLOB:=*_candidate_hits.jsonl}"
: "${OLMO2IR_EVALUATION_OUTPUT_DIR:=05_tracing/outputs/missingEvaluation}"
: "${OLMO2IR_EVALUATION_TOP_K:=3}"
: "${OLMO2IR_INDEX_DIR:=04_index/outputs}"
: "${OLMO2IR_TRACE_INDEX:=$OLMO2IR_INDEX_DIR/index_stopword_filtered.duckdb}"
: "${OLMO2IR_EVALUATION_INDEX:=$OLMO2IR_TRACE_INDEX}"

EXTRA_ARGS=()
if [[ -n "$OLMO2IR_EVALUATION_INDEX" ]]; then
  EXTRA_ARGS+=(--index "$OLMO2IR_EVALUATION_INDEX")
fi

echo "[slurm:05_create_topk_matches] trace_dir=$OLMO2IR_EVALUATION_TRACE_DIR"
echo "[slurm:05_create_topk_matches] trace_glob=$OLMO2IR_EVALUATION_TRACE_GLOB"
echo "[slurm:05_create_topk_matches] output_dir=$OLMO2IR_EVALUATION_OUTPUT_DIR"
echo "[slurm:05_create_topk_matches] top_k=$OLMO2IR_EVALUATION_TOP_K"
echo "[slurm:05_create_topk_matches] index=${OLMO2IR_EVALUATION_INDEX:-none}"

python -u 05_tracing/create_topk_matches.py \
  --trace-dir 05_tracing/outputs/raw_sentences_sparse_tfidf_traces \
  --trace-dir 05_tracing/outputs/raw_sentences_sparse_kgram_traces \
  --trace-dir 05_tracing/outputs/raw_sentences_semantic_traces \
  --output-dir "$OLMO2IR_EVALUATION_OUTPUT_DIR" \
  --top-k "$OLMO2IR_EVALUATION_TOP_K" \
  "${EXTRA_ARGS[@]}"
