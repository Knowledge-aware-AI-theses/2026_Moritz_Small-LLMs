#!/usr/bin/env bash
# Submit from an Alpha login node unless the current Slurm controller exposes
# the alpha partition.
#SBATCH --job-name=olmo2ir-sem-index
#SBATCH --partition=alpha
#SBATCH --gres=gpu:2
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --time=08:00:00
#SBATCH --cpus-per-task=4
#SBATCH --mem=240G
#SBATCH --output=logs/%x-%j.out
#SBATCH --error=logs/%x-%j.err

set -euo pipefail

module load release/25.06
module load GCCcore/13.3.0
module load Python/3.12.3
module load CUDA/12.8.0

PROJECT_ROOT="$(cd "${OLMO2IR_PROJECT_ROOT:-${SLURM_SUBMIT_DIR:-$PWD}}" && pwd)"
if [[ ! -d "$PROJECT_ROOT/04_index" || ! -d "$PROJECT_ROOT/slurm" ]]; then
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

: "${OLMO2IR_INDEX_DIR:=04_index/outputs}"
: "${OLMO2IR_SEMANTIC_INDEX_DIR:=$OLMO2IR_INDEX_DIR/semantic_sentence_index}"
: "${OLMO2IR_EMBEDDING_MODEL:=BAAI/bge-small-en-v1.5}"

export OMP_NUM_THREADS="${OMP_NUM_THREADS:-1}"
export MKL_NUM_THREADS="${MKL_NUM_THREADS:-1}"
export OPENBLAS_NUM_THREADS="${OPENBLAS_NUM_THREADS:-1}"
export NUMEXPR_NUM_THREADS="${NUMEXPR_NUM_THREADS:-1}"

DEVICE_ARGS=()
if [[ -n "${OLMO2IR_EMBEDDING_DEVICES:-}" ]]; then
  DEVICE_ARGS+=(--device "$OLMO2IR_EMBEDDING_DEVICES")
elif [[ -n "${OLMO2IR_EMBEDDING_DEVICE:-}" ]]; then
  DEVICE_ARGS+=(--device "$OLMO2IR_EMBEDDING_DEVICE")
fi

CHUNK_ARGS=()
if [[ -n "${OLMO2IR_EMBEDDING_CHUNK_SIZE:-}" ]]; then
  CHUNK_ARGS+=(--chunk-size "$OLMO2IR_EMBEDDING_CHUNK_SIZE")
fi

RESUME_ARGS=()
if [[ "${OLMO2IR_SEMANTIC_RESUME:-0}" == "1" ]]; then
  RESUME_ARGS+=(--resume)
fi
if [[ -n "${OLMO2IR_SEMANTIC_RESUME_SCAN_CHUNK_SIZE:-}" ]]; then
  RESUME_ARGS+=(--resume-scan-chunk-size "$OLMO2IR_SEMANTIC_RESUME_SCAN_CHUNK_SIZE")
fi

FORCE_ARGS=()
if [[ "${OLMO2IR_FORCE:-0}" == "1" ]]; then
  FORCE_ARGS+=(--force)
fi

ORDER_ARGS=()
if [[ -n "${OLMO2IR_SEMANTIC_ORDER_BY:-}" ]]; then
  ORDER_ARGS+=(--order-by "$OLMO2IR_SEMANTIC_ORDER_BY")
fi

echo "[slurm:04_semantic_index] start $(date --iso-8601=seconds)"
echo "[slurm:04_semantic_index] project_root=$PROJECT_ROOT"
echo "[slurm:04_semantic_index] index_dir=$OLMO2IR_INDEX_DIR"
echo "[slurm:04_semantic_index] output_dir=$OLMO2IR_SEMANTIC_INDEX_DIR"
echo "[slurm:04_semantic_index] embedding_model=$OLMO2IR_EMBEDDING_MODEL"
echo "[slurm:04_semantic_index] batch_size=${OLMO2IR_EMBEDDING_BATCH_SIZE:-1024}"
echo "[slurm:04_semantic_index] chunk_size=${OLMO2IR_EMBEDDING_CHUNK_SIZE:-auto}"
echo "[slurm:04_semantic_index] devices=${OLMO2IR_EMBEDDING_DEVICES:-${OLMO2IR_EMBEDDING_DEVICE:-auto-visible-cuda}}"
echo "[slurm:04_semantic_index] cuda_visible_devices=${CUDA_VISIBLE_DEVICES:-unset}"
echo "[slurm:04_semantic_index] slurm_gpus=${SLURM_GPUS_ON_NODE:-${SLURM_GPUS:-unknown}}"
echo "[slurm:04_semantic_index] duckdb_threads=${SLURM_CPUS_PER_TASK:-4}"
echo "[slurm:04_semantic_index] multiprocessing_start_method=${OLMO2IR_MULTIPROCESSING_START_METHOD:-spawn}"
echo "[slurm:04_semantic_index] resume=${OLMO2IR_SEMANTIC_RESUME:-0}"
echo "[slurm:04_semantic_index] resume_scan_chunk_size=${OLMO2IR_SEMANTIC_RESUME_SCAN_CHUNK_SIZE:-1000000}"

python -u 04_index/build_semantic_index.py \
  --index "$OLMO2IR_INDEX_DIR" \
  --output-dir "$OLMO2IR_SEMANTIC_INDEX_DIR" \
  --embedding-model "$OLMO2IR_EMBEDDING_MODEL" \
  --batch-size "${OLMO2IR_EMBEDDING_BATCH_SIZE:-1024}" \
  "${DEVICE_ARGS[@]}" \
  "${CHUNK_ARGS[@]}" \
  "${RESUME_ARGS[@]}" \
  "${FORCE_ARGS[@]}" \
  "${ORDER_ARGS[@]}" \
  --multiprocessing-start-method "${OLMO2IR_MULTIPROCESSING_START_METHOD:-spawn}" \
  --duckdb-threads "${SLURM_CPUS_PER_TASK:-4}"

echo "[slurm:04_semantic_index] done $(date --iso-8601=seconds)"
