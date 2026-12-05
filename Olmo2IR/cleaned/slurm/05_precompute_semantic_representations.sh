#!/usr/bin/env bash
# GPU job: submit on Alpha.
#SBATCH --job-name=olmo2ir-sem-reps
#SBATCH --partition=alpha
#SBATCH --gres=gpu:1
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
module load CUDA/12.8.0

PROJECT_ROOT="$(cd "${OLMO2IR_PROJECT_ROOT:-${SLURM_SUBMIT_DIR:-$PWD}}" && pwd)"
if [[ ! -d "$PROJECT_ROOT/05_tracing" || ! -d "$PROJECT_ROOT/slurm" ]]; then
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

: "${OLMO2IR_FACT_DIR:=02_vocabulary/rawSentences1BInputData}"
: "${OLMO2IR_FACT_GLOB:=*.jsonl}"
: "${OLMO2IR_SEMANTIC_REPRESENTATIONS_DIR:=05_tracing/outputs/sent_semantic_representations}"
: "${OLMO2IR_EMBEDDING_MODEL:=BAAI/bge-small-en-v1.5}"

export OMP_NUM_THREADS="${OMP_NUM_THREADS:-1}"
export MKL_NUM_THREADS="${MKL_NUM_THREADS:-1}"
export OPENBLAS_NUM_THREADS="${OPENBLAS_NUM_THREADS:-1}"
export NUMEXPR_NUM_THREADS="${NUMEXPR_NUM_THREADS:-1}"

python -u 05_tracing/precompute_semantic_representations.py \
  --input-dir "$OLMO2IR_FACT_DIR" \
  --input-glob "$OLMO2IR_FACT_GLOB" \
  --embedding-model "$OLMO2IR_EMBEDDING_MODEL" \
  --output-dir "$OLMO2IR_SEMANTIC_REPRESENTATIONS_DIR" \
  --batch-size "${OLMO2IR_EMBEDDING_BATCH_SIZE:-512}" \
  --device "${OLMO2IR_EMBEDDING_DEVICE:-cuda:0}"
