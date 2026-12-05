#!/usr/bin/env bash
#SBATCH --job-name=olmo2ir-stageA-repair
#SBATCH --partition=alpha
#SBATCH --gres=gpu:1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --time=00:30:00
#SBATCH --cpus-per-task=4
#SBATCH --mem=32000M
#SBATCH --output=logs/%x-%j.out
#SBATCH --error=logs/%x-%j.err

# No --array here: you already know which partitions are broken (from the
# crash logs), so --only skips the full-corpus corruption scan entirely
# and repairs exactly the named ones. A 16-task, 2-GPU-each array (the
# earlier version of this script) makes sense for a full-corpus sweep
# when you DON'T know what's broken - not for 3 known items, which is
# ~30x more GPU allocation than this job needs.
#
# 1 GPU is enough for 3 partitions; bump --gres=gpu:2 only if you're
# repairing enough partitions that parallelizing across 2 GPUs actually
# matters.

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

INPUT_PARTITIONS_DIR="${OLMO2IR_INPUT_DIR:-03_alt_subcorpus/outputs/topic_filter}"
STAGE_A_RECOVERY_TOKENS_DIR="${OLMO2IR_STAGE_A_RECOVERY_TOKENS_DIR:-04_semantic_index/outputs_stageA_recovery_tokens}"
STAGE_A_RECOVERY_OUTPUT_DIR="${OLMO2IR_STAGE_A_RECOVERY_OUTPUT_DIR:-04_semantic_index/outputs_stageA_recovery}"
EMBEDDING_MODEL="${OLMO2IR_EMBEDDING_MODEL:-BAAI/bge-small-en-v1.5}"

BATCH_SIZE="${OLMO2IR_RECOVERY_BATCH_SIZE:-4096}"
OVERLAP="${OLMO2IR_RECOVERY_OVERLAP:-64}"

# Fill in the exact relative parquet paths from your crash logs, e.g.:
#   OLMO2IR_REPAIR_ONLY="worker_node028_w25/partition_00059.parquet,worker_node004_w6/partition_00008.parquet,worker_node000_w10/partition_00003.parquet"
: "${OLMO2IR_REPAIR_ONLY:?Set OLMO2IR_REPAIR_ONLY to a comma-separated list of the broken partitions relative parquet paths}"

export PYTORCH_CUDA_ALLOC_CONF="${OLMO2IR_PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"
export TOKENIZERS_PARALLELISM=false
export HF_HUB_OFFLINE=1
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1

echo "[slurm:repair] job_id=$SLURM_JOB_ID host=$(hostname)"
echo "[slurm:repair] targeting: $OLMO2IR_REPAIR_ONLY"
echo "[slurm:repair] start=$(date --iso-8601=seconds)"

python -u 04_semantic_index/04aa_repair_broken_partitions.py \
    --tokenized-dir "$STAGE_A_RECOVERY_TOKENS_DIR" \
    --input-dir "$INPUT_PARTITIONS_DIR" \
    --output-dir "$STAGE_A_RECOVERY_OUTPUT_DIR" \
    --embedding-model "$EMBEDDING_MODEL" \
    --batch-size "$BATCH_SIZE" \
    --overlap "$OVERLAP" \
    --device 0 \
    --torch-dtype bfloat16 \
    --only "$OLMO2IR_REPAIR_ONLY"

echo "[slurm:repair] finished=$(date --iso-8601=seconds)"