#!/usr/bin/env bash
#SBATCH --job-name=olmo2ir-sem-finish
#SBATCH --partition=romeo
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=32
#SBATCH --mem=392G
#SBATCH --time=04:00:00
#SBATCH --output=logs/%x-%j.out
#SBATCH --error=logs/%x-%j.err

set -euo pipefail

# Prevent PyArrow/NumPy/OpenMP from spawning sub-threads inside each worker process
export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1
export VECLIB_MAXIMUM_THREADS=1
export NUMEXPR_NUM_THREADS=1

# Load whatever Python module is available on the CPU cluster.
module load release/25.06
module load GCCcore/13.3.0
module load Python/3.12.3
module load CUDA/12.8.0

PROJECT_ROOT="$(cd "${OLMO2IR_PROJECT_ROOT:-${SLURM_SUBMIT_DIR:-$PWD}}" && pwd)"
cd "$PROJECT_ROOT"

source "${OLMO2IR_VENV:-$PROJECT_ROOT/../.venv}/bin/activate"

echo "[finish] Host: $(hostname)"
echo "[finish] Python: $(which python)"
python --version

# Set READER_WORKERS equal to SLURM_CPUS_PER_TASK for ProcessPoolExecutor.
# Process workers run true parallel CPU tasks (un-blocked by the GIL) and should
# match available allocated CPU cores exactly.
READER_WORKERS="${OLMO2IR_READER_WORKERS:-${SLURM_CPUS_PER_TASK:-32}}"

echo "[finish] Reader workers: ${READER_WORKERS}"

# Must match whatever --recovery-dir 04b_build_codebooks.py was run with
# for the partitions being resolved here - see the matching comment in
# 05_trace_semantic_alt.sh.
RECOVERY_DIR="${OLMO2IR_STAGE_A_RECOVERY_OUTPUT_DIR:-04_semantic_index/outputs_stageA_recovery}"
echo "[finish] Recovery dir: ${RECOVERY_DIR}"

python -u 05_alt_tracing/finish_sem_trace_codebook.py \
    --cache-dir "05_alt_tracing/outputs_complete/cache" \
    --representations-dir "02_vocabulary/outputs/sentence_embeddings" \
    --index-dir "04_semantic_index/outputs" \
    --stage-a-dir "04_semantic_index/outputs_stageA_embeddings" \
    --recovery-dir "$RECOVERY_DIR" \
    --output-file "05_alt_tracing/outputs_complete/semantic_codebook_topk_matches_complete.jsonl" \
    --top-k 3 \
    --reader-workers "$READER_WORKERS"