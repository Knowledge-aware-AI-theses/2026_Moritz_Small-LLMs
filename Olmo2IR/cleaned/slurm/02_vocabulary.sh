#!/usr/bin/env bash
#SBATCH --job-name=olmo2ir-vocab
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --time=04:00:00
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --output=logs/%x-%j.out
#SBATCH --error=logs/%x-%j.err

set -euo pipefail

module load release/25.06
module load GCCcore/13.3.0
module load Python/3.12.3

PROJECT_ROOT="$(cd "${OLMO2IR_PROJECT_ROOT:-${SLURM_SUBMIT_DIR:-$PWD}}" && pwd)"
if [[ ! -d "$PROJECT_ROOT/02_vocabulary" || ! -d "$PROJECT_ROOT/slurm" ]]; then
  echo "Project root not found: $PROJECT_ROOT" >&2
  echo "Submit from the Olmo2IR repository root or set OLMO2IR_PROJECT_ROOT." >&2
  exit 1
fi

cd "$PROJECT_ROOT"
source "${OLMO2IR_VENV:-$PROJECT_ROOT/../.venv}/bin/activate"

: "${OLMO2IR_FACT_DIR:=02_vocabulary/inputData}"
: "${OLMO2IR_FACT_GLOB:=*.jsonl}"
: "${OLMO2IR_VOCABULARY_DIR:=02_vocabulary/outputs}"
: "${OLMO2IR_SPACY_MODEL:=en_core_web_trf}"
: "${OLMO2IR_VOCAB_WORKERS:=${SLURM_CPUS_PER_TASK:-1}}"
: "${OLMO2IR_MULTIPROCESSING_START_METHOD:=spawn}"
: "${OLMO2IR_TORCH_THREADS:=1}"

export TOKENIZERS_PARALLELISM="${TOKENIZERS_PARALLELISM:-false}"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-$OLMO2IR_TORCH_THREADS}"
export MKL_NUM_THREADS="${MKL_NUM_THREADS:-$OLMO2IR_TORCH_THREADS}"
export OPENBLAS_NUM_THREADS="${OPENBLAS_NUM_THREADS:-$OLMO2IR_TORCH_THREADS}"
export NUMEXPR_NUM_THREADS="${NUMEXPR_NUM_THREADS:-$OLMO2IR_TORCH_THREADS}"

python -u 02_vocabulary/build_vocabulary.py \
  --input-dir "$OLMO2IR_FACT_DIR" \
  --input-glob "$OLMO2IR_FACT_GLOB" \
  --output-dir "$OLMO2IR_VOCABULARY_DIR" \
  --spacy-model "$OLMO2IR_SPACY_MODEL" \
  --workers "$OLMO2IR_VOCAB_WORKERS" \
  --multiprocessing-start-method "$OLMO2IR_MULTIPROCESSING_START_METHOD" \
  --torch-threads "$OLMO2IR_TORCH_THREADS"
