#!/usr/bin/env bash
#SBATCH --job-name=olmo2ir-sem-index-stageA-recovery
#SBATCH --partition=alpha
#SBATCH --gres=gpu:2
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --time=1:00:00
#SBATCH --cpus-per-task=12
#SBATCH --mem=150000M
#SBATCH --output=logs/%x-%A.out
#SBATCH --error=logs/%x-%A.err

set -euo pipefail

# NOTE: unlike 04a_compute_embeddings.sh, this script is NOT a --array job.
# 04aa_compute_rest.py has no --node-id/--num-nodes sharding: it discovers
# every *.parquet under --input-dir and processes them all in one run,
# distributing work across the GPU workers internally. Submitting this as
# an array would just have every task redo the same full partition list
# (safe, thanks to the per-partition "already_done" skip, but wasteful).

module load release/25.06
module load GCCcore/13.3.0
module load Python/3.12.3
module load CUDA/12.8.0

PROJECT_ROOT="$(cd "${OLMO2IR_PROJECT_ROOT:-${SLURM_SUBMIT_DIR:-$PWD}}" && pwd)"
cd "$PROJECT_ROOT"
mkdir -p logs

source "$PROJECT_ROOT/slurm/hf_cache_env.sh"
source "${OLMO2IR_VENV:-$PROJECT_ROOT/../.venv}/bin/activate"

INPUT_PARTITIONS_DIR="${OLMO2IR_INPUT_DIR:-03_alt_subcorpus/outputs/topic_filter}"
STAGE_A_OUTPUT_DIR="${OLMO2IR_STAGE_A_OUTPUT_DIR:-04_semantic_index/outputs_stageA_embeddings}"
# Separate output directory - never overwrites the original Stage A embeddings.
STAGE_A_RECOVERY_OUTPUT_DIR="${OLMO2IR_STAGE_A_RECOVERY_OUTPUT_DIR:-04_semantic_index/outputs_stageA_recovery}"
EMBEDDING_MODEL="${OLMO2IR_EMBEDDING_MODEL:-BAAI/bge-small-en-v1.5}"

# FIX 1: Match NUM_GPUS to your SLURM allocation (--gres=gpu:2)
NUM_GPUS=2

TOKENIZER_THREADS_PER_WORKER="${OLMO2IR_TOKENIZER_THREADS_PER_WORKER:-0}"

OVERLAP="${OLMO2IR_RECOVERY_OVERLAP:-64}"
BATCH_SIZE="${OLMO2IR_RECOVERY_BATCH_SIZE:-2048}"

export PYTORCH_CUDA_ALLOC_CONF="${OLMO2IR_PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"

echo "[slurm:04aa_stageA_recovery] GPUs=$NUM_GPUS"
echo "[slurm:04aa_stageA_recovery] tokenizer_threads_per_worker=${TOKENIZER_THREADS_PER_WORKER:-auto}"
echo "[slurm:04aa_stageA_recovery] overlap=$OVERLAP"
echo "[slurm:04aa_stageA_recovery] batch_size=$BATCH_SIZE"
echo "[slurm:04aa_stageA_recovery] existing_stageA_dir=$STAGE_A_OUTPUT_DIR"
echo "[slurm:04aa_stageA_recovery] output_dir=$STAGE_A_RECOVERY_OUTPUT_DIR"
echo "[slurm:04aa_stageA_recovery] pytorch_cuda_alloc_conf=$PYTORCH_CUDA_ALLOC_CONF"
echo "[slurm:04aa_stageA_recovery] dtype=bfloat16"
echo "[slurm:04aa_stageA_recovery] start=$(date --iso-8601=seconds)"

python -u 04_semantic_index/04aa_compute_rest.py \
    --input-dir "$INPUT_PARTITIONS_DIR" \
    --existing-stageA-dir "$STAGE_A_OUTPUT_DIR" \
    --output-dir "$STAGE_A_RECOVERY_OUTPUT_DIR" \
    --embedding-model "$EMBEDDING_MODEL" \
    --overlap "$OVERLAP" \
    --batch-size "$BATCH_SIZE" \
    --device 0 \
    --device 1 \
    --multiprocessing-start-method spawn \
    --tokenizer-threads-per-worker "$TOKENIZER_THREADS_PER_WORKER" \
    --torch-dtype bfloat16

echo "[slurm:04aa_stageA_recovery] finished=$(date --iso-8601=seconds)"
