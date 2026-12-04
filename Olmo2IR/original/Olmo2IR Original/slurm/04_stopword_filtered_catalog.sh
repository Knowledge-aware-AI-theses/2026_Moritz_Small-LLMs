#!/usr/bin/env bash
# CPU job: submit on Romeo.
#SBATCH --job-name=olmo2ir-stopword-catalog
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
if [[ ! -d "$PROJECT_ROOT/04_index" || ! -d "$PROJECT_ROOT/slurm" ]]; then
  echo "Project root not found: $PROJECT_ROOT" >&2
  echo "Submit from the Olmo2IR repository root or set OLMO2IR_PROJECT_ROOT." >&2
  exit 1
fi

cd "$PROJECT_ROOT"
mkdir -p logs
source "${OLMO2IR_VENV:-$PROJECT_ROOT/../.venv}/bin/activate"

: "${OLMO2IR_INDEX_DIR:=04_index/outputs}"
: "${OLMO2IR_STOPWORD_FILTERED_DUCKDB:=$OLMO2IR_INDEX_DIR/index_stopword_filtered.duckdb}"
: "${OLMO2IR_STOPWORD_CATALOG_DUCKDB_MEMORY_LIMIT:=220GB}"

EXTRA_ARGS=()
if [[ "${OLMO2IR_STOPWORD_CATALOG_FORCE:-0}" == "1" ]]; then
  EXTRA_ARGS+=(--force)
fi
if [[ "${OLMO2IR_STOPWORD_CATALOG_WRITE_DOCUMENT_STATS:-0}" == "1" ]]; then
  EXTRA_ARGS+=(--write-document-stats)
fi

echo "[slurm:04_stopword_catalog] start $(date -Iseconds)"
echo "[slurm:04_stopword_catalog] project_root=$PROJECT_ROOT"
echo "[slurm:04_stopword_catalog] index=$OLMO2IR_INDEX_DIR"
echo "[slurm:04_stopword_catalog] output_duckdb=$OLMO2IR_STOPWORD_FILTERED_DUCKDB"
echo "[slurm:04_stopword_catalog] duckdb_threads=${SLURM_CPUS_PER_TASK:-16}"
echo "[slurm:04_stopword_catalog] memory_limit=$OLMO2IR_STOPWORD_CATALOG_DUCKDB_MEMORY_LIMIT"
echo "[slurm:04_stopword_catalog] extra_args=${EXTRA_ARGS[*]:-(none)}"

python -u 04_index/create_stopword_filtered_catalog.py \
  --index "$OLMO2IR_INDEX_DIR" \
  --output-duckdb "$OLMO2IR_STOPWORD_FILTERED_DUCKDB" \
  --duckdb-threads "${SLURM_CPUS_PER_TASK:-16}" \
  --memory-limit "$OLMO2IR_STOPWORD_CATALOG_DUCKDB_MEMORY_LIMIT" \
  "${EXTRA_ARGS[@]}"

echo "[slurm:04_stopword_catalog] done $(date -Iseconds)"
