#!/usr/bin/env bash
#SBATCH --job-name=olmo2ir-sem-index-stageA-recovery-embed
#SBATCH --partition=alpha
#SBATCH --gres=gpu:2
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --array=0-15
#SBATCH --time=12:00:00
#SBATCH --cpus-per-task=8
#SBATCH --mem=82500M
#SBATCH --output=logs/%x-%A_%a.out
#SBATCH --error=logs/%x-%A_%a.err

set -euo pipefail

module load release/25.06
module load GCCcore/13.3.0
module load Python/3.12.3
module load CUDA/12.8.0

PROJECT_ROOT="$(cd "${OLMO2IR_PROJECT_ROOT:-${SLURM_SUBMIT_DIR:-$PWD}}" && pwd)"
cd "$PROJECT_ROOT"
mkdir -p logs

source "$PROJECT_ROOT/slurm/hf_cache_env.sh"
source "${OLMO2IR_VENV:-$PROJECT_ROOT/../.venv}/bin/activate"

STAGE_A_RECOVERY_TOKENS_DIR="${OLMO2IR_STAGE_A_RECOVERY_TOKENS_DIR:-04_semantic_index/outputs_stageA_recovery_tokens}"
STAGE_A_RECOVERY_OUTPUT_DIR="${OLMO2IR_STAGE_A_RECOVERY_OUTPUT_DIR:-04_semantic_index/outputs_stageA_recovery}"
EMBEDDING_MODEL="${OLMO2IR_EMBEDDING_MODEL:-BAAI/bge-small-en-v1.5}"

: "${OLMO2IR_NODE_ID:=${SLURM_ARRAY_TASK_ID:-0}}"
: "${OLMO2IR_NUM_NODES:=${SLURM_ARRAY_TASK_COUNT:-1}}"

NUM_GPUS=2
BATCH_SIZE="${OLMO2IR_RECOVERY_BATCH_SIZE:-5128}"
READER_WORKERS="${OLMO2IR_READER_WORKERS:-4}"
WRITER_WORKERS="${OLMO2IR_WRITER_WORKERS:-2}"

export PYTORCH_CUDA_ALLOC_CONF="${OLMO2IR_PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export TOKENIZERS_PARALLELISM=false
export HF_HUB_OFFLINE=1

echo "[slurm:04aa_embed] job_id=$SLURM_JOB_ID"
echo "[slurm:04aa_embed] array_job_id=$SLURM_ARRAY_JOB_ID"
echo "[slurm:04aa_embed] array_task_id=$SLURM_ARRAY_TASK_ID"
echo "[slurm:04aa_embed] node=${OLMO2IR_NODE_ID}/${OLMO2IR_NUM_NODES}"
echo "[slurm:04aa_embed] host=$(hostname)"
echo "[slurm:04aa_embed] GPUs=$NUM_GPUS"
echo "[slurm:04aa_embed] batch_size=$BATCH_SIZE"
echo "[slurm:04aa_embed] tokenized_dir=$STAGE_A_RECOVERY_TOKENS_DIR"
echo "[slurm:04aa_embed] output_dir=$STAGE_A_RECOVERY_OUTPUT_DIR"
echo "[slurm:04aa_embed] start=$(date --iso-8601=seconds)"

python -u 04_semantic_index/04aa_embed_rest.py \
    --tokenized-dir "$STAGE_A_RECOVERY_TOKENS_DIR" \
    --output-dir "$STAGE_A_RECOVERY_OUTPUT_DIR" \
    --embedding-model "$EMBEDDING_MODEL" \
    --batch-size "$BATCH_SIZE" \
    --device 0 \
    --device 1 \
    --multiprocessing-start-method spawn \
    --reader-workers "$READER_WORKERS" \
    --writer-workers "$WRITER_WORKERS" \
    --node-id "$OLMO2IR_NODE_ID" \
    --num-nodes "$OLMO2IR_NUM_NODES" \
    --torch-dtype bfloat16

echo "[slurm:04aa_embed] finished=$(date --iso-8601=seconds)"