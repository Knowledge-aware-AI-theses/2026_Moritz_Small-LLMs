#!/usr/bin/env bash
#SBATCH --job-name=olmo2ir-sem-index-stageB
#SBATCH --partition=romeo
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=128       # Romeo: 128 physical cores/node, SMT off by default (no --hint=multithread here on purpose)
#SBATCH --mem-per-cpu=1972M       # documented per-logical-core value from the Romeo compendium page; SMT off means this covers all 128 physical cores we're actually using
#SBATCH --array=0-7               # tune based on how many partitions Stage A has produced / how much parallelism you want -- see note below
#SBATCH --time=12:00:00           # Romeo is a separate cluster/queue from Alpha; no reason to inherit Alpha's short-walltime backfill tradeoff here unless Romeo's queue behaves the same way (untested -- check your own queue wait once you have a data point)
#SBATCH --output=logs/%x-%A_%a.out
#SBATCH --error=logs/%x-%A_%a.err

# NOTE: Alpha and Romeo are separate Slurm clusters with no cross-cluster
# job-dependency mechanism (per ZIH's own Romeo documentation) -- this
# script must be submitted manually once Stage A (on Alpha) has produced
# enough partitions, not chained automatically via --dependency.
# Since both stages are independently checkpointed against files on the
# shared `quokka` filesystem, this can safely be run BEFORE Stage A fully
# finishes -- it just processes whatever embeddings.npz files exist so
# far, and is safe to re-run incrementally as more appear.

set -euo pipefail

module load release/25.06
module load GCCcore/13.3.0
module load Python/3.12.3
# No CUDA module needed -- this stage is pure CPU.

PROJECT_ROOT="$(cd "${OLMO2IR_PROJECT_ROOT:-${SLURM_SUBMIT_DIR:-$PWD}}" && pwd)"
cd "$PROJECT_ROOT"
mkdir -p logs

source "${OLMO2IR_VENV:-$PROJECT_ROOT/../.venv}/bin/activate"

# Must match Stage A's --output-dir exactly -- Stage B reads
# <this>/<part_stem>/embeddings.npz directly via the shared quokka mount.
STAGE_A_OUTPUT_DIR="${OLMO2IR_STAGE_A_OUTPUT_DIR:-04_semantic_index/outputs_stageA_embeddings}"
STAGE_B_OUTPUT_DIR="${OLMO2IR_STAGE_B_OUTPUT_DIR:-04_semantic_index/outputs}"
STAGE_A_RECOVERY_OUTPUT_DIR="${OLMO2IR_STAGE_A_RECOVERY_OUTPUT_DIR:-04_semantic_index/outputs_stageA_recovery}"

# Must match Stage A's own --input-dir (INPUT_PARTITIONS_DIR in
# 04a_compute_embeddings.sh) -- this is where Stage B re-reads text from,
# via the relative path recorded in each partition's manifest_stageA.json.
# embeddings.npz only holds vectors+doc_ids, not text (see 04b_build_codebooks.py).
RAW_TEXT_DIR="${OLMO2IR_INPUT_DIR:-03_alt_subcorpus/outputs/topic_filter}"

: "${OLMO2IR_NODE_ID:=${SLURM_ARRAY_TASK_ID:-0}}"
: "${OLMO2IR_NUM_NODES:=${SLURM_ARRAY_TASK_COUNT:-1}}"

# Leave a couple cores for reader threads/OS overhead out of the 128
# physical cores this job actually has (SMT intentionally left off).
CODEBOOK_WORKERS="${OLMO2IR_CODEBOOK_WORKERS:-125}"
READER_WORKERS="${OLMO2IR_READER_WORKERS:-3}"
FAISS_THREADS_PER_WORKER="${OLMO2IR_FAISS_THREADS_PER_WORKER:-1}"

# Embeddings are much smaller than raw text was -- safe to keep more
# partitions resident at once than Stage A could.
MAX_INFLIGHT="${OLMO2IR_MAX_INFLIGHT:-120}"

echo "[slurm:04b_stageB] [node ${OLMO2IR_NODE_ID}/${OLMO2IR_NUM_NODES}] Starting run at $(date --iso-8601=seconds)"
echo "[slurm:04b_stageB] ${CODEBOOK_WORKERS} FAISS codebook workers x ${FAISS_THREADS_PER_WORKER} thread(s), ${READER_WORKERS} reader thread(s)"
echo "[slurm:04b_stageB] ${MAX_INFLIGHT} partitions allowed in flight"
echo "[slurm:04b_stageB] Reading Stage A output from: ${STAGE_A_OUTPUT_DIR}"
echo "[slurm:04b_stageB] Reading raw text from: ${RAW_TEXT_DIR}"

python -u 04_semantic_index/04b_build_codebooks.py \
  --input-dir "$STAGE_A_OUTPUT_DIR" \
  --raw-text-dir "$RAW_TEXT_DIR" \
  --recovery-dir "$STAGE_A_RECOVERY_OUTPUT_DIR" \
  --output-dir "$STAGE_B_OUTPUT_DIR" \
  --max-codebook-size 2048 \
  --target-cosine 0.8 \
  --quality-stat p10 \
  --multiprocessing-start-method spawn \
  --node-id "$OLMO2IR_NODE_ID" \
  --num-nodes "$OLMO2IR_NUM_NODES" \
  --reader-workers "$READER_WORKERS" \
  --codebook-workers "$CODEBOOK_WORKERS" \
  --faiss-threads-per-worker "$FAISS_THREADS_PER_WORKER" \
  --max-inflight "$MAX_INFLIGHT"

echo "[slurm:04b_stageB] [node ${OLMO2IR_NODE_ID}] Finished run at $(date --iso-8601=seconds)"