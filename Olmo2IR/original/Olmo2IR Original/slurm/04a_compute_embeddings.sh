#!/usr/bin/env bash
#SBATCH --job-name=olmo2ir-sem-index-stageA
#SBATCH --partition=alpha
#SBATCH --gres=gpu:2
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --array=0-15
#SBATCH --time=16:00:00
#SBATCH --cpus-per-task=12
#SBATCH --mem=150000M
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

INPUT_PARTITIONS_DIR="${OLMO2IR_INPUT_DIR:-03_alt_subcorpus/outputs/topic_filter}"
STAGE_A_OUTPUT_DIR="${OLMO2IR_STAGE_A_OUTPUT_DIR:-04_semantic_index/outputs_stageA_embeddings}"
EMBEDDING_MODEL="${OLMO2IR_EMBEDDING_MODEL:-BAAI/bge-small-en-v1.5}"

: "${OLMO2IR_NODE_ID:=${SLURM_ARRAY_TASK_ID:-0}}"
: "${OLMO2IR_NUM_NODES:=${SLURM_ARRAY_TASK_COUNT:-1}}"

# FIX 1: Match NUM_GPUS to your SLURM allocation (--gres=gpu:2)
NUM_GPUS=2

THREADS_PER_ENCODE_WORKER="${OLMO2IR_THREADS_PER_ENCODE_WORKER:-1}"

# write_s dropped from ~60s to ~0.5s once write_embeddings() stopped writing
# a redundant compressed copy of the source text (Stage B now re-reads text
# from the original parquet instead - see 04b_build_codebooks.py). With
# writes this cheap, one writer thread is plenty; read_s has consistently
# been sub-second too, so one reader thread is enough as well.
READER_WORKERS="${OLMO2IR_READER_WORKERS:-1}"
WRITER_WORKERS="${OLMO2IR_WRITER_WORKERS:-1}"

# 0 = auto (resolves to (12-2)/2=5 threads/worker - reserved_for_io reverted
# 4->2 in the python script now that reader/writer are genuinely lightweight
# again; the 4 was only ever compensating for the writer's now-removed
# compression work, not a real ceiling on tokenizer parallelism)
TOKENIZER_THREADS_PER_WORKER="${OLMO2IR_TOKENIZER_THREADS_PER_WORKER:-0}"

MAX_SHARD_SIZE="${OLMO2IR_MAX_SHARD_SIZE:-0}"

export OMP_NUM_THREADS="$THREADS_PER_ENCODE_WORKER"
export MKL_NUM_THREADS="$THREADS_PER_ENCODE_WORKER"

MAX_INFLIGHT_ARGS=()
if [[ -n "${OLMO2IR_MAX_INFLIGHT:-}" ]]; then
    MAX_INFLIGHT_ARGS+=(--max-inflight "$OLMO2IR_MAX_INFLIGHT")
fi

BATCH_SIZE="${OLMO2IR_BATCH_SIZE:-4096}"
export PYTORCH_CUDA_ALLOC_CONF="${OLMO2IR_PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"

echo "[slurm:04a_stageA] node=${OLMO2IR_NODE_ID}/${OLMO2IR_NUM_NODES}"
echo "[slurm:04a_stageA] GPUs=$NUM_GPUS"
echo "[slurm:04a_stageA] threads_per_gpu_worker(torch/mkl)=$THREADS_PER_ENCODE_WORKER"
echo "[slurm:04a_stageA] tokenizer_threads_per_worker=${TOKENIZER_THREADS_PER_WORKER:-auto}"
echo "[slurm:04a_stageA] reader_workers=$READER_WORKERS"
echo "[slurm:04a_stageA] writer_workers=$WRITER_WORKERS"
echo "[slurm:04a_stageA] max_shard_size=${MAX_SHARD_SIZE:-unsplit (whole partition per shard)}"
echo "[slurm:04a_stageA] max_inflight=${OLMO2IR_MAX_INFLIGHT:-auto (2x GPU count)}"
echo "[slurm:04a_stageA] batch_size=$BATCH_SIZE"
echo "[slurm:04a_stageA] pytorch_cuda_alloc_conf=$PYTORCH_CUDA_ALLOC_CONF"
echo "[slurm:04a_stageA] dtype=bfloat16"
echo "[slurm:04a_stageA] start=$(date --iso-8601=seconds)"

python -u 04_semantic_index/04a_compute_embeddings.py \
    --input-dir "$INPUT_PARTITIONS_DIR" \
    --output-dir "$STAGE_A_OUTPUT_DIR" \
    --embedding-model "$EMBEDDING_MODEL" \
    --batch-size "$BATCH_SIZE" \
    --device 0 \
    --device 1 \
    --multiprocessing-start-method spawn \
    --node-id "$OLMO2IR_NODE_ID" \
    --num-nodes "$OLMO2IR_NUM_NODES" \
    --reader-workers "$READER_WORKERS" \
    --writer-workers "$WRITER_WORKERS" \
    --max-shard-size "$MAX_SHARD_SIZE" \
    --tokenizer-threads-per-worker "$TOKENIZER_THREADS_PER_WORKER" \
    "${MAX_INFLIGHT_ARGS[@]}" \
    --torch-dtype bfloat16

echo "[slurm:04a_stageA] finished=$(date --iso-8601=seconds)"