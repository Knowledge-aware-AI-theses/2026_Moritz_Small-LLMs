#!/usr/bin/env bash
#SBATCH --job-name=check_and_fix_rerank_output
#SBATCH --partition=romeo
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=32G
#SBATCH --time=01:00:00
#SBATCH --output=logs/%x-%j.out
#SBATCH --error=logs/%x-%j.err

# Single-threaded on purpose: the pass-1 / pass-2 walk is I/O-bound on
# quokka, and peak memory is bounded by the number of unique doc_ids
# (a few tens of MB for a 200k-record corpus), not by the size of the
# 40GB input file. Requesting 128 cores just to unlock memory is no
# longer necessary. 32G is generous headroom; if Romeo bills memory per
# CPU and 1 CPU x your cluster's per-cpu cap is under 32G, adjust
# --mem= and --cpus-per-task= together until `sbatch` accepts it.

set -euo pipefail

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

BASE_DIR="05_alt_tracing/outputs_complete_copy"

INPUT_FILE="$BASE_DIR/semantic_codebook_topk_matches_complete.jsonl"
OUTPUT_FILE="$BASE_DIR/sentence_reranked_complete.jsonl"
EMBEDDINGS_FILE="$BASE_DIR/sentence_reranked_complete.embeddings.jsonl"

echo "[slurm:check_and_fix] host=$(hostname)"
echo "[slurm:check_and_fix] input_file=$INPUT_FILE"
echo "[slurm:check_and_fix] output_file=$OUTPUT_FILE"
echo "[slurm:check_and_fix] embeddings_file=$EMBEDDINGS_FILE"
echo "[slurm:check_and_fix] cpus_per_task=${SLURM_CPUS_PER_TASK:-n/a}"
echo "[slurm:check_and_fix] start=$(date --iso-8601=seconds)"

# Step 1 - diagnose only (no changes). Both files' status printed.
# Comment out the --dedupe line below if you want to inspect first.
#python -u 05_alt_tracing/check_and_fix_rerank_output.py \
#    --input-file      "$INPUT_FILE" \
#    --output-file     "$OUTPUT_FILE" \
#    --embeddings-file "$EMBEDDINGS_FILE"

# Step 2 - dedupe in place. Uncomment once step 1 has confirmed the exact
# gap and duplicate situation, and you've verified the input schema is
# what the script expects.
#
python -u 05_alt_tracing/check_and_fix_rerank_output.py \
    --input-file      "$INPUT_FILE" \
    --output-file     "$OUTPUT_FILE" \
    --embeddings-file "$EMBEDDINGS_FILE" \
    --dedupe
#
# If step 1 ever reports missing records, also uncomment:
#
# python -u 05_alt_tracing/check_and_fix_rerank_output.py \
#     --input-file      "$INPUT_FILE" \
#     --output-file     "$OUTPUT_FILE" \
#     --embeddings-file "$EMBEDDINGS_FILE" \
#     --write-remainder

echo "[slurm:check_and_fix] finished=$(date --iso-8601=seconds)"