#!/usr/bin/env bash
#SBATCH --job-name=olmo2ir-sem-rerank
#SBATCH --partition=capella
#SBATCH --nodes=1
#SBATCH --gres=gpu:1            
#SBATCH --cpus-per-task=8       
#SBATCH --time=8:00:00
#SBATCH --mem=96G
#SBATCH --output=logs/%x-%j.out
#SBATCH --error=logs/%x-%j.err

set -euo pipefail

# 1. Load Modules
module load release/25.06
module load GCCcore/13.3.0
module load Python/3.12.3
module load CUDA/12.8.0

PROJECT_ROOT="$(cd "${OLMO2IR_PROJECT_ROOT:-${SLURM_SUBMIT_DIR:-$PWD}}" && pwd)"
cd "$PROJECT_ROOT"
mkdir -p logs

# Load HuggingFace environment variables & Activate Venv
source "$PROJECT_ROOT/slurm/hf_cache_env.sh"
source "${OLMO2IR_VENV:-$PROJECT_ROOT/../.venv}/bin/activate"

# 2. Path Definitions
# Note: we dont import the query embeddings, because we might use a different model for reranking depending on the results
INPUT_FILE="${OLMO2IR_RERANK_INPUT_FILE:-05_alt_tracing/outputs_complete/semantic_codebook_topk_matches_complete.jsonl}"
OUTPUT_FILE="${OLMO2IR_RERANK_OUTPUT_FILE:-05_alt_tracing/outputs_complete/sentence_reranked_complete.jsonl}"
EMBEDDING_MODEL="${OLMO2IR_EMBEDDING_MODEL:-BAAI/bge-small-en-v1.5}"

TOP_K="${OLMO2IR_TOP_K:-3}"
RECORD_BATCH_SIZE="${OLMO2IR_RECORD_BATCH_SIZE:-256}"
GPU_BATCH_SIZE="${OLMO2IR_GPU_BATCH_SIZE:-5124}"
CPU_PROCESSES="${OLMO2IR_CPU_PROCESSES:-7}"

echo "[slurm:05c_sem_rerank] Starting 4-GPU single-node run at $(date --iso-8601=seconds)"
echo "[slurm:05c_sem_rerank] Reading input file: ${INPUT_FILE}"
echo "[slurm:05c_sem_rerank] Writing to single output file: ${OUTPUT_FILE}"

python -u 06_alt_analysis/rerank_matched_docs.py \
  --input-file "$INPUT_FILE" \
  --output-file "$OUTPUT_FILE" \
  --embedding-model "$EMBEDDING_MODEL" \
  --top-k "$TOP_K" \
  --record-batch-size "$RECORD_BATCH_SIZE" \
  --gpu-batch-size "$GPU_BATCH_SIZE" \
  --cpu-processes "$CPU_PROCESSES"

echo "[slurm:05c_sem_rerank] Multi-GPU run finished at $(date --iso-8601=seconds)"