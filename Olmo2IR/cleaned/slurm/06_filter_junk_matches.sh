#!/usr/bin/env bash
# CPU job: filter SQL-dump-like junk sentences out of top-k match files.
#SBATCH --job-name=olmo2ir-filter-junk-matches
#SBATCH --partition=romeo
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --time=04:00:00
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

: "${OLMO2IR_EVALUATION_OUTPUT_DIR:=05_tracing/outputs/missingEvaluation}"
: "${OLMO2IR_EVALUATION_TOP_K:=3}"
: "${OLMO2IR_FILTER_INPUT_GLOB:=*_top${OLMO2IR_EVALUATION_TOP_K}_matches.jsonl}"
: "${OLMO2IR_FILTER_OUTPUT_DIR:=06_analysis/outputs/missing_evaluation_filtered}"
: "${OLMO2IR_FILTER_REPORT_FILE:=$OLMO2IR_FILTER_OUTPUT_DIR/removed_report.jsonl}"
: "${OLMO2IR_FILTER_MAX_LENGTH:=500}"
: "${OLMO2IR_FILTER_MAX_NEWLINES:=5}"
: "${OLMO2IR_FILTER_MIN_ALPHA_RATIO:=0.6}"
: "${OLMO2IR_FILTER_SQL_HITS_MIN:=2}"

mkdir -p "$OLMO2IR_FILTER_OUTPUT_DIR"

echo "[slurm:filter_junk_matches] input_dir=$OLMO2IR_EVALUATION_OUTPUT_DIR"
echo "[slurm:filter_junk_matches] input_glob=$OLMO2IR_FILTER_INPUT_GLOB"
echo "[slurm:filter_junk_matches] output_dir=$OLMO2IR_FILTER_OUTPUT_DIR"
echo "[slurm:filter_junk_matches] report_file=$OLMO2IR_FILTER_REPORT_FILE"
echo "[slurm:filter_junk_matches] max_length=$OLMO2IR_FILTER_MAX_LENGTH"
echo "[slurm:filter_junk_matches] max_newlines=$OLMO2IR_FILTER_MAX_NEWLINES"
echo "[slurm:filter_junk_matches] min_alpha_ratio=$OLMO2IR_FILTER_MIN_ALPHA_RATIO"
echo "[slurm:filter_junk_matches] sql_hits_min=$OLMO2IR_FILTER_SQL_HITS_MIN"

python -u 05_tracing/filter_junk_matches.py \
  --input-dir "$OLMO2IR_EVALUATION_OUTPUT_DIR" \
  --input-glob "$OLMO2IR_FILTER_INPUT_GLOB" \
  --output-dir "$OLMO2IR_FILTER_OUTPUT_DIR" \
  --report-file "$OLMO2IR_FILTER_REPORT_FILE" \
  --max-length "$OLMO2IR_FILTER_MAX_LENGTH" \
  --max-newlines "$OLMO2IR_FILTER_MAX_NEWLINES" \
  --min-alpha-ratio "$OLMO2IR_FILTER_MIN_ALPHA_RATIO" \
  --sql-hits-min "$OLMO2IR_FILTER_SQL_HITS_MIN"
