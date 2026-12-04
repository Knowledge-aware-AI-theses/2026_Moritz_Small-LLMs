#!/usr/bin/env bash
#SBATCH --job-name=olmo2ir-patch-empty-docids
#SBATCH --partition=romeo
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --array=0-15
#SBATCH --cpus-per-task=128
#SBATCH --mem=496000M
#SBATCH --time=06:00:00
#SBATCH --output=logs/%x-%A_%a.out
#SBATCH --error=logs/%x-%A_%a.err

# NOTE: no #SBATCH --array directive on purpose. Submit with the array
# size you want on the command line:
#
#   sbatch --array=0-0  slurm/04_patch_empty_docids.sh   # single-node test
#   sbatch --array=0-15 slurm/04_patch_empty_docids.sh   # 16-node run
#
# Each array task sees SLURM_ARRAY_TASK_COUNT / SLURM_ARRAY_TASK_ID, and
# the Python script shards its partition list by content hash
# (semantic_index_common.assign_partitions), same as 04aa_tokenize_rest.sh.
# The partition -> node assignment is stable across runs, so resubmitting
# the same array only re-does partitions that actually need work.
#
# If you ever submit without --array (plain `sbatch slurm/...`), the log
# suffix will be "_4294967294" instead of "_0" - SLURM's placeholder for
# "no array index". Functionally identical, just an uglier filename.
# Prefer --array=0-0 for the single-node test.

set -euo pipefail

# Optional: initialize Lmod for non-interactive subshells, same as
# 04aa_tokenize_rest.sh does.
if [[ -f /usr/share/lmod/lmod/init/bash ]]; then
  source /usr/share/lmod/lmod/init/bash
fi

module load release/25.06
module load GCCcore/13.3.0
module load Python/3.12.3
# No CUDA module needed — this stage is pure CPU.

PROJECT_ROOT="$(cd "${OLMO2IR_PROJECT_ROOT:-${SLURM_SUBMIT_DIR:-$PWD}}" && pwd)"
cd "$PROJECT_ROOT"
mkdir -p logs

source "${OLMO2IR_VENV:-$PROJECT_ROOT/../.venv}/bin/activate"

# Paths, all overridable via env vars, matching the conventions used by
# 04a_compute_embeddings.sh / 04aa_tokenize_rest.sh / 04aa_embed_rest.sh /
# 04b_build_codebooks.sh.
RAW_TEXT_DIR="${OLMO2IR_INPUT_DIR:-03_alt_subcorpus/outputs/topic_filter}"
STAGE_A_OUTPUT_DIR="${OLMO2IR_STAGE_A_OUTPUT_DIR:-04_semantic_index/outputs_stageA_embeddings}"
STAGE_A_RECOVERY_TOKENS_DIR="${OLMO2IR_STAGE_A_RECOVERY_TOKENS_DIR:-04_semantic_index/outputs_stageA_recovery_tokens}"
STAGE_A_RECOVERY_OUTPUT_DIR="${OLMO2IR_STAGE_A_RECOVERY_OUTPUT_DIR:-04_semantic_index/outputs_stageA_recovery}"
STAGE_B_OUTPUT_DIR="${OLMO2IR_STAGE_B_OUTPUT_DIR:-04_semantic_index/outputs}"
EMBEDDING_MODEL="${OLMO2IR_EMBEDDING_MODEL:-BAAI/bge-small-en-v1.5}"

# Sharding: same pattern as 04aa_tokenize_rest.sh. Non-array submission
# leaves both env vars unset, giving a single-node run over all partitions
# (num_nodes=1 means every partition hashes to node 0).
: "${OLMO2IR_NODE_ID:=${SLURM_ARRAY_TASK_ID:-0}}"
: "${OLMO2IR_NUM_NODES:=${SLURM_ARRAY_TASK_COUNT:-1}}"

# Set DRY_RUN=0 to actually patch. Default is dry-run so an accidental
# sbatch submission reports the affected partitions without changing
# anything.
DRY_RUN="${OLMO2IR_PATCH_DRY_RUN:-0}"

# Optional: comma-separated part_stems to restrict to (same string used
# as --only elsewhere, e.g. "worker_node014_w16__partition_00093,...").
ONLY="${OLMO2IR_PATCH_ONLY:-}"

# Optional: set to 1 to also rewrite doc_id in the source parquet
# (destructive — only do this if you intend to re-run 04aa_tokenize_rest).
ALSO_PATCH_SOURCE="${OLMO2IR_PATCH_ALSO_SOURCE:-0}"

# Worker count per node. 0 = all cores visible to this cgroup (Romeo: 128).
NUM_WORKERS="${OLMO2IR_PATCH_NUM_WORKERS:-0}"

ARGS=(
    --raw-text-dir   "$RAW_TEXT_DIR"
    --stage-a-dir    "$STAGE_A_OUTPUT_DIR"
    --tokenized-dir  "$STAGE_A_RECOVERY_TOKENS_DIR"
    --recovery-dir   "$STAGE_A_RECOVERY_OUTPUT_DIR"
    --stage-b-dir    "$STAGE_B_OUTPUT_DIR"
    --embedding-model "$EMBEDDING_MODEL"
    --num-workers    "$NUM_WORKERS"
    --node-id        "$OLMO2IR_NODE_ID"
    --num-nodes      "$OLMO2IR_NUM_NODES"
)

if [[ "$DRY_RUN" == "1" ]]; then
    ARGS+=(--dry-run)
fi
if [[ -n "$ONLY" ]]; then
    ARGS+=(--only "$ONLY")
fi
if [[ "$ALSO_PATCH_SOURCE" == "1" ]]; then
    ARGS+=(--also-patch-source-parquet)
fi

echo "[slurm:patch-empty-docids] job_id=${SLURM_JOB_ID:-local}"
echo "[slurm:patch-empty-docids] array_job_id=${SLURM_ARRAY_JOB_ID:-<none>}"
echo "[slurm:patch-empty-docids] array_task_id=${SLURM_ARRAY_TASK_ID:-<none>}"
echo "[slurm:patch-empty-docids] node=${OLMO2IR_NODE_ID}/${OLMO2IR_NUM_NODES}"
echo "[slurm:patch-empty-docids] host=$(hostname)"
echo "[slurm:patch-empty-docids] cpus_per_task=${SLURM_CPUS_PER_TASK:-n/a}"
echo "[slurm:patch-empty-docids] dry_run=$DRY_RUN"
echo "[slurm:patch-empty-docids] only=${ONLY:-<all>}"
echo "[slurm:patch-empty-docids] also_patch_source=$ALSO_PATCH_SOURCE"
echo "[slurm:patch-empty-docids] num_workers=$NUM_WORKERS"
echo "[slurm:patch-empty-docids] raw_text_dir=$RAW_TEXT_DIR"
echo "[slurm:patch-empty-docids] stage_a_dir=$STAGE_A_OUTPUT_DIR"
echo "[slurm:patch-empty-docids] tokenized_dir=$STAGE_A_RECOVERY_TOKENS_DIR"
echo "[slurm:patch-empty-docids] recovery_dir=$STAGE_A_RECOVERY_OUTPUT_DIR"
echo "[slurm:patch-empty-docids] stage_b_dir=$STAGE_B_OUTPUT_DIR"
echo "[slurm:patch-empty-docids] embedding_model=$EMBEDDING_MODEL"
echo "[slurm:patch-empty-docids] start=$(date --iso-8601=seconds)"

python -u 04_semantic_index/patch_empty_docids.py "${ARGS[@]}"

echo "[slurm:patch-empty-docids] finished=$(date --iso-8601=seconds)"