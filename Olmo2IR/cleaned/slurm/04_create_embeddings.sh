#!/usr/bin/env bash
#SBATCH --job-name=olmo2ir-sem-index
#SBATCH --partition=alpha
#SBATCH --gres=gpu:4
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --array=0-7              # 8 tasks x 4 GPUs = same 32 GPUs total as 4 tasks x 8 GPUs
#SBATCH --time=01:00:00
#SBATCH --cpus-per-task=23       # 4 encode workers + 19 postprocess workers
#SBATCH --mem=495000M            # half of the 990000M used for gpu:8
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

# Path definitions -- note this must match 03_topic_alt.sh's actual output
# location, including the /topic_filter suffix, not just the parent dir.
INPUT_PARTITIONS_DIR="${OLMO2IR_INPUT_DIR:-03_alt_subcorpus/outputs/topic_filter}"
SEMANTIC_OUTPUT_DIR="${OLMO2IR_OUTPUT_DIR:-04_semantic_index/outputs}"
EMBEDDING_MODEL="${OLMO2IR_EMBEDDING_MODEL:-BAAI/bge-small-en-v1.5}"

# Multi-node sharding: derived automatically from the Slurm array.
: "${OLMO2IR_NODE_ID:=${SLURM_ARRAY_TASK_ID:-0}}"
: "${OLMO2IR_NUM_NODES:=${SLURM_ARRAY_TASK_COUNT:-1}}"

NUM_GPUS=4

# CPU budget for this job, now split three ways instead of two:
#   - GPU-encode workers now do ONLY the forward pass (tokenization moved
#     to a separate dedicated pool below) -- minimal CPU need per worker.
#   - Tokenization pool: dedicated CPU budget for the stage we directly
#     measured taking ~60%+ of total per-call wall time. This is now
#     genuinely decoupled from the GPU workers (see create_embeddings.py's
#     tokenize_pool), so it can be sized independently instead of being
#     bolted onto each GPU worker's own thread count.
#   - FAISS postprocess workers get whatever's left.
#
# SMT is disabled cluster-wide for GPU jobs on Alpha as of Aug 2026.
SMT_FACTOR="${OLMO2IR_SMT_FACTOR:-1}"

PHYSICAL_CORES=$(( SLURM_CPUS_PER_TASK / SMT_FACTOR ))
if (( PHYSICAL_CORES < 1 )); then
  PHYSICAL_CORES=1
fi

# GPU workers no longer tokenize at all -- 1 thread each is plenty for the
# minimal CPU-side work remaining (moving tensors, F.normalize).
THREADS_PER_ENCODE_WORKER="${OLMO2IR_THREADS_PER_ENCODE_WORKER:-1}"
ENCODE_CORES_USED=$(( NUM_GPUS * THREADS_PER_ENCODE_WORKER ))

# Dedicated tokenizer thread budget (rayon, via --tokenizer-threads) --
# this is the stage we directly measured as the actual bottleneck, so it
# gets the largest deliberate allocation of the three.
TOKENIZER_THREADS="${OLMO2IR_TOKENIZER_THREADS:-12}"
TOKENIZE_WORKERS="${OLMO2IR_TOKENIZE_WORKERS:-4}"  # Python threads keeping multiple tokenize() calls in flight for rayon to schedule across

# Whatever's left goes to FAISS postprocess.
POSTPROCESS_WORKERS="${OLMO2IR_POSTPROCESS_WORKERS:-$(( PHYSICAL_CORES - ENCODE_CORES_USED - TOKENIZER_THREADS ))}"
if (( POSTPROCESS_WORKERS < 1 )); then
  POSTPROCESS_WORKERS=1
fi

# Each postprocess process gets its own FAISS thread.
FAISS_THREADS_PER_WORKER="${OLMO2IR_FAISS_THREADS_PER_WORKER:-1}"

# Reader threads are intentionally kept separate from the CPU budget above.
READER_WORKERS="${OLMO2IR_READER_WORKERS:-2}"

# Read-ahead depth for pipeline streaming
MAX_INFLIGHT_POSTPROCESS="${OLMO2IR_MAX_INFLIGHT_POSTPROCESS:-48}"

# Split each partition's texts into chunks per GPU worker
SHARDS_PER_WORKER="${OLMO2IR_SHARDS_PER_WORKER:-4}"

export OMP_NUM_THREADS="$THREADS_PER_ENCODE_WORKER"
export MKL_NUM_THREADS="$THREADS_PER_ENCODE_WORKER"

echo "[slurm:04_semantic_index] [node ${OLMO2IR_NODE_ID}/${OLMO2IR_NUM_NODES}] Starting run at $(date --iso-8601=seconds)"
echo "[slurm:04_semantic_index] Logical hwthreads: ${SLURM_CPUS_PER_TASK}, SMT: ${SLURM_THREADS_PER_CORE:-1}, physical cores: ${PHYSICAL_CORES}"
echo "[slurm:04_semantic_index] ${NUM_GPUS} GPU-encode workers (forward-only) x ${THREADS_PER_ENCODE_WORKER} thread(s) = ${ENCODE_CORES_USED} cores"
echo "[slurm:04_semantic_index] Dedicated tokenizer pool: ${TOKENIZER_THREADS} rayon threads, ${TOKENIZE_WORKERS} Python dispatch threads"
echo "[slurm:04_semantic_index] ${POSTPROCESS_WORKERS} FAISS postprocess workers x ${FAISS_THREADS_PER_WORKER} thread(s) = ${POSTPROCESS_WORKERS} cores"
echo "[slurm:04_semantic_index] ${READER_WORKERS} reader thread(s)"
echo "[slurm:04_semantic_index] ${MAX_INFLIGHT_POSTPROCESS} partitions allowed in flight"
echo "[slurm:04_semantic_index] ${SHARDS_PER_WORKER} shards per GPU worker (${NUM_GPUS} GPUs = $(( NUM_GPUS * SHARDS_PER_WORKER )) shards/partition)"

python -u 04_semantic_index/create_embeddings.py \
  --input-dir "$INPUT_PARTITIONS_DIR" \
  --output-dir "$SEMANTIC_OUTPUT_DIR" \
  --embedding-model "$EMBEDDING_MODEL" \
  --batch-size "${OLMO2IR_BATCH_SIZE:-8192}" \
  --device 0 --device 1 --device 2 --device 3 \
  --max-codebook-size 2048 \
  --target-cosine 0.8 \
  --quality-stat p10 \
  --multiprocessing-start-method spawn \
  --node-id "$OLMO2IR_NODE_ID" \
  --num-nodes "$OLMO2IR_NUM_NODES" \
  --reader-workers "$READER_WORKERS" \
  --postprocess-workers "$POSTPROCESS_WORKERS" \
  --faiss-threads-per-worker "$FAISS_THREADS_PER_WORKER" \
  --max-inflight-postprocess "$MAX_INFLIGHT_POSTPROCESS" \
  --shards-per-worker "$SHARDS_PER_WORKER" \
  --torch-dtype bfloat16 \
  --tokenizer-threads "$TOKENIZER_THREADS" \
  --tokenize-workers "$TOKENIZE_WORKERS"

echo "[slurm:04_semantic_index] [node ${OLMO2IR_NODE_ID}] Finished run at $(date --iso-8601=seconds)"