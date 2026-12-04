#!/usr/bin/env bash
#SBATCH --job-name=olmo2ir-sem-index-stageA-recovery-tokenize
#SBATCH --partition=romeo
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --array=0-31
#SBATCH --time=01:00:00
#SBATCH --cpus-per-task=128
#SBATCH --mem=496000M
#SBATCH --output=logs/%x-%A_%a.out
#SBATCH --error=logs/%x-%A_%a.err

set -euo pipefail

# Directly initialize Lmod for non-interactive Slurm subshells
if [[ -f /usr/share/lmod/lmod/init/bash ]]; then
  source /usr/share/lmod/lmod/init/bash
fi

module --force purge
module load release/25.06
module load GCCcore/13.3.0
module load Python/3.12.3

PROJECT_ROOT="$(cd "${OLMO2IR_PROJECT_ROOT:-${SLURM_SUBMIT_DIR:-$PWD}}" && pwd)"
cd "$PROJECT_ROOT"
mkdir -p logs

source "${OLMO2IR_VENV:-$PROJECT_ROOT/../.venv}/bin/activate"

INPUT_PARTITIONS_DIR="${OLMO2IR_INPUT_DIR:-03_alt_subcorpus/outputs/topic_filter}"
STAGE_A_OUTPUT_DIR="${OLMO2IR_STAGE_A_OUTPUT_DIR:-04_semantic_index/outputs_stageA_embeddings}"
STAGE_A_RECOVERY_TOKENS_DIR="${OLMO2IR_STAGE_A_RECOVERY_TOKENS_DIR:-04_semantic_index/outputs_stageA_recovery_tokens}"
EMBEDDING_MODEL="${OLMO2IR_EMBEDDING_MODEL:-BAAI/bge-small-en-v1.5}"

OVERLAP="${OLMO2IR_RECOVERY_OVERLAP:-64}"
NUM_WORKERS="${OLMO2IR_TOKENIZE_NUM_WORKERS:-0}"

# Same distribution scheme as the original Stage-A script.
: "${OLMO2IR_NODE_ID:=${SLURM_ARRAY_TASK_ID:-0}}"
: "${OLMO2IR_NUM_NODES:=${SLURM_ARRAY_TASK_COUNT:-1}}"

echo "[slurm:04aa_tokenize] job_id=$SLURM_JOB_ID"
echo "[slurm:04aa_tokenize] array_job_id=$SLURM_ARRAY_JOB_ID"
echo "[slurm:04aa_tokenize] array_task_id=$SLURM_ARRAY_TASK_ID"
echo "[slurm:04aa_tokenize] node=${OLMO2IR_NODE_ID}/${OLMO2IR_NUM_NODES}"
echo "[slurm:04aa_tokenize] host=$(hostname)"
echo "[slurm:04aa_tokenize] cpus_per_task=$SLURM_CPUS_PER_TASK"
echo "[slurm:04aa_tokenize] num_workers=$NUM_WORKERS"
echo "[slurm:04aa_tokenize] overlap=$OVERLAP"
echo "[slurm:04aa_tokenize] input_dir=$INPUT_PARTITIONS_DIR"
echo "[slurm:04aa_tokenize] existing_stageA_dir=$STAGE_A_OUTPUT_DIR"
echo "[slurm:04aa_tokenize] output_dir=$STAGE_A_RECOVERY_TOKENS_DIR"
echo "[slurm:04aa_tokenize] start=$(date --iso-8601=seconds)"

python -u 04_semantic_index/04aa_tokenize_rest.py \
    --input-dir "$INPUT_PARTITIONS_DIR" \
    --existing-stageA-dir "$STAGE_A_OUTPUT_DIR" \
    --output-dir "$STAGE_A_RECOVERY_TOKENS_DIR" \
    --embedding-model "$EMBEDDING_MODEL" \
    --overlap "$OVERLAP" \
    --num-workers "$NUM_WORKERS" \
    --node-id "$OLMO2IR_NODE_ID" \
    --num-nodes "$OLMO2IR_NUM_NODES" \
    --multiprocessing-start-method spawn

echo "[slurm:04aa_tokenize] finished=$(date --iso-8601=seconds)"