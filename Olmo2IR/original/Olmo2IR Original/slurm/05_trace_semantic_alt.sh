#!/usr/bin/env bash
#SBATCH --job-name=olmo2ir-sem-trace
#SBATCH --partition=alpha
#SBATCH --gres=gpu:2
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --time=07:00:00
#SBATCH --cpus-per-task=8
#SBATCH --mem=196G
#SBATCH --output=logs/%x-%j.out
#SBATCH --error=logs/%x-%j.err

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


REPRESENTATIONS_DIR="${OLMO2IR_SEMANTIC_REPRESENTATIONS_DIR:-02_vocabulary/outputs/sentence_embeddings}"

INDEX_DIR="${OLMO2IR_SEMANTIC_INDEX_DIR:-04_semantic_index/outputs}"


STAGE_A_DIR="${OLMO2IR_STAGE_A_OUTPUT_DIR:-04_semantic_index/outputs_stageA_embeddings}"

# Must be set (and match what 04b_build_codebooks.py's --recovery-dir was
# run with) whenever any partition's mapping.parquet includes merged-in
# recovery rows - otherwise doc_worker/resolve_match_metadata reconstruct
# fewer rows than mapping.parquet has and now hard-fail with a clear
# staleness error rather than silently misrouting/skipping recovery data.
RECOVERY_DIR="${OLMO2IR_STAGE_A_RECOVERY_OUTPUT_DIR:-04_semantic_index/outputs_stageA_recovery}"

OUTPUT_FILE="${OLMO2IR_EVALUATION_OUTPUT_FILE:-05_alt_tracing/outputs_complete/semantic_codebook_topk_matches_complete.jsonl}"


TOP_K="${OLMO2IR_TOP_K:-10}"

CODEBOOK_TOP_K="${OLMO2IR_CODEBOOK_TOP_K:-6}"

# Number of queries processed in one GPU matmul.
QUERY_BATCH_SIZE="${OLMO2IR_QUERY_BATCH_SIZE:-2048}"

# This controls Phase-1 GPU memory usage.
CODEBOOK_PARTITIONS_PER_BATCH="${OLMO2IR_CODEBOOK_PARTITIONS_PER_BATCH:-64}"

# Split output across this many JSONL files.
OUTPUT_SHARDS="${OLMO2IR_OUTPUT_SHARDS:-1}"

CHECKPOINT_EVERY_BATCHES="${OLMO2IR_CHECKPOINT_EVERY_BATCHES:-100}"

# Checkpoint/cache directory.
CACHE_DIR="${OLMO2IR_SEM_TRACE_CACHE_DIR:-05_alt_tracing/outputs_complete/cache}"

echo "[slurm:05_sem_trace_codebook] Starting run at $(date --iso-8601=seconds)"

echo "[slurm:05_sem_trace_codebook] Reading representations from: ${REPRESENTATIONS_DIR}"
echo "[slurm:05_sem_trace_codebook] Reading codebook/mapping from: ${INDEX_DIR}"
echo "[slurm:05_sem_trace_codebook] Reading embeddings.npz from: ${STAGE_A_DIR}"
echo "[slurm:05_sem_trace_codebook] Reading recovery_embeddings.npz from: ${RECOVERY_DIR}"

echo "[slurm:05_sem_trace_codebook] Final top-k: ${TOP_K}"
echo "[slurm:05_sem_trace_codebook] Codebook routing top-k: ${CODEBOOK_TOP_K}"
echo "[slurm:05_sem_trace_codebook] Query batch size: ${QUERY_BATCH_SIZE}"
echo "[slurm:05_sem_trace_codebook] Codebook partitions per batch: ${CODEBOOK_PARTITIONS_PER_BATCH}"
echo "[slurm:05_sem_trace_codebook] Checkpoint every: ${CHECKPOINT_EVERY_BATCHES}"
echo "[slurm:05_sem_trace_codebook] Cache directory: ${CACHE_DIR}"
echo "[slurm:05_sem_trace_codebook] Output shards: ${OUTPUT_SHARDS}"


python -u 05_alt_tracing/sem_trace_codebook.py \
  --representations-dir "$REPRESENTATIONS_DIR" \
  --index-dir "$INDEX_DIR" \
  --stage-a-dir "$STAGE_A_DIR" \
  --recovery-dir "$RECOVERY_DIR" \
  --output-file "$OUTPUT_FILE" \
  --output-shards "$OUTPUT_SHARDS" \
  --top-k "$TOP_K" \
  --codebook-top-k "$CODEBOOK_TOP_K" \
  --query-batch-size "$QUERY_BATCH_SIZE" \
  --codebook-partitions-per-batch "$CODEBOOK_PARTITIONS_PER_BATCH" \
  --checkpoint-every-batches "$CHECKPOINT_EVERY_BATCHES" \
  --cache-dir "$CACHE_DIR" \
  --device 0 \
  --device 1

echo "[slurm:05_sem_trace_codebook] Finished run at $(date --iso-8601=seconds)"