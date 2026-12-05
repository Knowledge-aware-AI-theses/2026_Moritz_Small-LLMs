#!/usr/bin/env bash
# Submit from an Alpha login node unless the current Slurm controller exposes
# the alpha partition.
#SBATCH --job-name=olmo2ir-sent-embed
#SBATCH --partition=alpha
#SBATCH --gres=gpu:1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --time=00:30:00
#SBATCH --cpus-per-task=2
#SBATCH --mem=10G
#SBATCH --output=logs/%x-%j.out
#SBATCH --error=logs/%x-%j.err

set -euo pipefail

module load release/25.06
module load GCCcore/13.3.0
module load Python/3.12.3
module load CUDA/12.8.0

PROJECT_ROOT="$(cd "${OLMO2IR_PROJECT_ROOT:-${SLURM_SUBMIT_DIR:-$PWD}}" && pwd)"
if [[ ! -d "$PROJECT_ROOT/02_vocabulary" || ! -d "$PROJECT_ROOT/slurm" ]]; then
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

: "${OLMO2IR_FACT_DIR:=02_vocabulary/inputData}"
: "${OLMO2IR_FACT_GLOB:=*.jsonl}"
: "${OLMO2IR_SENTENCE_EMBEDDINGS_DIR:=02_vocabulary/outputs/sentence_embeddings}"
: "${OLMO2IR_EMBEDDING_MODEL:=BAAI/bge-small-en-v1.5}"

DEVICE_ARGS=()
if [[ -n "${OLMO2IR_EMBEDDING_DEVICES:-}" ]]; then
  DEVICE_ARGS+=(--device "$OLMO2IR_EMBEDDING_DEVICES")
fi

python -u 02_vocabulary/create_sentence_embeddings.py \
  --input-dir "$OLMO2IR_FACT_DIR" \
  --input-glob "$OLMO2IR_FACT_GLOB" \
  --output-dir "$OLMO2IR_SENTENCE_EMBEDDINGS_DIR" \
  --embedding-model "$OLMO2IR_EMBEDDING_MODEL" \
  --batch-size "${OLMO2IR_EMBEDDING_BATCH_SIZE:-64}" \
  "${DEVICE_ARGS[@]}"
