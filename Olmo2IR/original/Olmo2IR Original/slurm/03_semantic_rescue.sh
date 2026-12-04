#!/usr/bin/env bash
# Submit from an Alpha login node unless the current Slurm controller exposes
# the alpha partition.
# The script infers one worker per visible GPU unless
# OLMO2IR_SEMANTIC_WORKERS is set explicitly.
# Example: sbatch --export=ALL,OLMO2IR_EMBEDDING_BATCH_SIZE=128 slurm/03_semantic_rescue.sh
#SBATCH --job-name=olmo2ir-rescue
#SBATCH --partition=alpha
#SBATCH --gres=gpu:4
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --time=1:00:00
#SBATCH --cpus-per-task=1
#SBATCH --mem=16G
#SBATCH --output=logs/%x-%j.out
#SBATCH --error=logs/%x-%j.err

set -euo pipefail

module load release/25.06
module load GCCcore/13.3.0
module load Python/3.12.3
module load CUDA/12.8.0

PROJECT_ROOT="$(cd "${OLMO2IR_PROJECT_ROOT:-${SLURM_SUBMIT_DIR:-$PWD}}" && pwd)"
if [[ ! -d "$PROJECT_ROOT/03_subcorpus" || ! -d "$PROJECT_ROOT/slurm" ]]; then
  echo "Project root not found: $PROJECT_ROOT" >&2
  echo "Submit from the Olmo2IR repository root or set OLMO2IR_PROJECT_ROOT." >&2
  exit 1
fi

cd "$PROJECT_ROOT"
mkdir -p logs
source "$PROJECT_ROOT/slurm/hf_cache_env.sh"
source "${OLMO2IR_VENV:-$PROJECT_ROOT/../.venv}/bin/activate"

PYTHON_EXECUTABLE="$(python -c 'import sys; print(sys.executable)')"
if ! python -c "import sentence_transformers" >/dev/null 2>&1; then
  echo "sentence-transformers is not installed in ${PYTHON_EXECUTABLE}." >&2
  echo "Install the project requirements in the shared venv, then resubmit:" >&2
  echo "  source ${OLMO2IR_VENV:-$PROJECT_ROOT/../.venv}/bin/activate" >&2
  echo "  python -m pip install -r ${PROJECT_ROOT}/requirements.txt" >&2
  exit 1
fi

: "${OLMO2IR_LEXICAL_SUBCORPUS_DIR:=03_subcorpus/outputs/topic_syntactic_filter}"
: "${OLMO2IR_CODEBOOK:=02_vocabulary/outputs/codebook/codebook_vectors.npz}"
: "${OLMO2IR_SEMANTIC_RESCUE_DIR:=03_subcorpus/outputs/semantic_rescue}"
: "${OLMO2IR_EMBEDDING_MODEL:=BAAI/bge-small-en-v1.5}"
: "${OLMO2IR_SEMANTIC_THRESHOLD:=0.70}"

DEFAULT_SEMANTIC_WORKERS="$(
  python -c 'import os
devices = os.environ.get("OLMO2IR_EMBEDDING_DEVICES", "").strip()
if not devices:
    devices = os.environ.get("CUDA_VISIBLE_DEVICES", "").strip()
if not devices or devices in {"-1", "NoDevFiles"}:
    print(1)
else:
    print(len([item for item in devices.split(",") if item.strip()]))
'
)"
: "${OLMO2IR_SEMANTIC_WORKERS:=$DEFAULT_SEMANTIC_WORKERS}"

DEVICE_ARGS=()
if [[ -n "${OLMO2IR_EMBEDDING_DEVICES:-}" ]]; then
  DEVICE_ARGS+=(--device "$OLMO2IR_EMBEDDING_DEVICES")
fi

export OMP_NUM_THREADS="${OMP_NUM_THREADS:-1}"
export MKL_NUM_THREADS="${MKL_NUM_THREADS:-1}"
export OPENBLAS_NUM_THREADS="${OPENBLAS_NUM_THREADS:-1}"
export NUMEXPR_NUM_THREADS="${NUMEXPR_NUM_THREADS:-1}"

python -u 03_subcorpus/semantic_rescue.py \
  --lexical-output "$OLMO2IR_LEXICAL_SUBCORPUS_DIR" \
  --codebook "$OLMO2IR_CODEBOOK" \
  --output-dir "$OLMO2IR_SEMANTIC_RESCUE_DIR" \
  --embedding-model "$OLMO2IR_EMBEDDING_MODEL" \
  --threshold "$OLMO2IR_SEMANTIC_THRESHOLD" \
  --batch-size "${OLMO2IR_EMBEDDING_BATCH_SIZE:-64}" \
  --rows-per-file "${OLMO2IR_ROWS_PER_FILE:-50000}" \
  --workers "$OLMO2IR_SEMANTIC_WORKERS" \
  --multiprocessing-start-method "${OLMO2IR_MULTIPROCESSING_START_METHOD:-spawn}" \
  "${DEVICE_ARGS[@]}"
