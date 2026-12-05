#!/usr/bin/env bash
#SBATCH --job-name=olmo2ir-codebook
#SBATCH --partition=romeo
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --time=01:00:00
#SBATCH --cpus-per-task=8
#SBATCH --mem=10G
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
mkdir -p logs
source "${OLMO2IR_VENV:-$PROJECT_ROOT/../.venv}/bin/activate"

: "${OLMO2IR_CODEBOOK_DIR:=02_vocabulary/outputs/codebook}"
: "${OLMO2IR_SENTENCE_EMBEDDINGS:=02_vocabulary/outputs/sentence_embeddings/sentence_embeddings.npz}"

export OMP_NUM_THREADS="${OMP_NUM_THREADS:-${OLMO2IR_KMEANS_THREADS:-${SLURM_CPUS_PER_TASK:-8}}}"
export MKL_NUM_THREADS="${MKL_NUM_THREADS:-$OMP_NUM_THREADS}"
export OPENBLAS_NUM_THREADS="${OPENBLAS_NUM_THREADS:-$OMP_NUM_THREADS}"
export NUMEXPR_NUM_THREADS="${NUMEXPR_NUM_THREADS:-$OMP_NUM_THREADS}"

python -u 02_vocabulary/create_codebook_vectors.py \
  --output-dir "$OLMO2IR_CODEBOOK_DIR" \
  --sentence-embeddings "$OLMO2IR_SENTENCE_EMBEDDINGS" \
  --codebook-size "${OLMO2IR_CODEBOOK_SIZE:-2048}" \
  --initial-codebook-size "${OLMO2IR_INITIAL_CODEBOOK_SIZE:-1}" \
  --target-cluster-cosine "${OLMO2IR_TARGET_CLUSTER_COSINE:-0.8}" \
  --cluster-quality-stat "${OLMO2IR_CLUSTER_QUALITY_STAT:-p10}" \
  --kmeans-batch-size "${OLMO2IR_KMEANS_BATCH_SIZE:-2048}" \
  --kmeans-iterations "${OLMO2IR_KMEANS_ITERATIONS:-100}" \
  --threads "$OMP_NUM_THREADS"
