#!/usr/bin/env bash
# CPU job: submit on Romeo.
#SBATCH --job-name=olmo2ir-kgram-reps
#SBATCH --partition=romeo
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --time=02:00:00
#SBATCH --cpus-per-task=1
#SBATCH --mem=10G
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

: "${OLMO2IR_FACT_DIR:=02_vocabulary/rawSentences1BInputData}"
: "${OLMO2IR_FACT_GLOB:=*.jsonl}"
: "${OLMO2IR_KGRAM_REPRESENTATIONS_DIR:=05_tracing/outputs/sent_kgram_representations}"

export OMP_NUM_THREADS="${OMP_NUM_THREADS:-${SLURM_CPUS_PER_TASK:-16}}"
export MKL_NUM_THREADS="${MKL_NUM_THREADS:-$OMP_NUM_THREADS}"
export OPENBLAS_NUM_THREADS="${OPENBLAS_NUM_THREADS:-$OMP_NUM_THREADS}"
export NUMEXPR_NUM_THREADS="${NUMEXPR_NUM_THREADS:-$OMP_NUM_THREADS}"

python -u 05_tracing/precompute_kgram_representations.py \
  --input-dir "$OLMO2IR_FACT_DIR" \
  --input-glob "$OLMO2IR_FACT_GLOB" \
  --output-dir "$OLMO2IR_KGRAM_REPRESENTATIONS_DIR" \
  --kgram-size "${OLMO2IR_KGRAM_SIZE:-3}"
