#!/usr/bin/env bash
#SBATCH --job-name=olmo2ir-hf-dl
#SBATCH --partition=romeo
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=48:00:00
#SBATCH --output=logs/%x-%j.out
#SBATCH --error=logs/%x-%j.err
#
# Download selected OLMo-mix subsets with the Hugging Face CLI on a CPU
# cluster. Do not submit this job to GPU partitions.
# Submit this file from the repository root so Slurm writes logs/ there.
#
# Examples:
#   cd /mnt/quokka/ws/ws_13/komo978d-fact_tracing/Olmo2IR
#   mkdir -p logs
#   sbatch \
#     --export=ALL,OLMO2IR_VENV=/mnt/quokka/ws/ws_13/komo978d-fact_tracing/.venv,OLMO2IR_DATA_ROOT=/mnt/quokka/ws/ws_13/komo978d-fact_tracing/olmo-mix-1124,OLMO2IR_SUBSET_POLICY_NAME=ordinary_world_knowledge_initial \
#     slurm/01_dataset_hf_download.sh
#
#   sbatch \
#     --export=ALL,OLMO2IR_VENV=/mnt/quokka/ws/ws_13/komo978d-fact_tracing/.venv,OLMO2IR_DATA_ROOT=/mnt/quokka/ws/ws_13/komo978d-fact_tracing/olmo-mix-1124,OLMO2IR_SUBSETS="algebraic-stack arxiv dclm open-web-math pes2o starcoder wiki" \
#     slurm/01_dataset_hf_download.sh

set -euo pipefail

module load release/25.06
module load GCCcore/13.3.0
module load Python/3.12.3

PROJECT_ROOT="$(cd "${OLMO2IR_PROJECT_ROOT:-${SLURM_SUBMIT_DIR:-$PWD}}" && pwd)"
if [[ ! -d "$PROJECT_ROOT/01_dataset" || ! -d "$PROJECT_ROOT/slurm" ]]; then
  echo "Project root not found: $PROJECT_ROOT" >&2
  echo "Submit from the Olmo2IR repository root or set OLMO2IR_PROJECT_ROOT." >&2
  exit 1
fi

cd "$PROJECT_ROOT"
mkdir -p logs
source "$PROJECT_ROOT/slurm/hf_cache_env.sh"
source "${OLMO2IR_VENV:-$PROJECT_ROOT/../.venv}/bin/activate"

: "${OLMO2IR_DATA_ROOT:?Set OLMO2IR_DATA_ROOT to a quokka workspace dataset root.}"
mkdir -p "${OLMO2IR_DATA_ROOT}"

if ! command -v hf >/dev/null 2>&1; then
  echo "hf CLI not found. Activate the project environment built from requirements.txt." >&2
  exit 1
fi

DATASET_ID="${OLMO2IR_DATASET_ID:-allenai/olmo-mix-1124}"
REVISION="${OLMO2IR_DATASET_REVISION:-main}"
POLICY_FILE="${OLMO2IR_SUBSET_POLICY_FILE:-01_dataset/subset_policy.csv}"
POLICY_NAME="${OLMO2IR_SUBSET_POLICY_NAME:-ordinary_world_knowledge_initial}"
SUBSETS="${OLMO2IR_SUBSETS:-}"

if [[ -z "${SUBSETS}" ]]; then
  if [[ ! -f "${POLICY_FILE}" ]]; then
    echo "Subset policy file not found: ${POLICY_FILE}" >&2
    exit 1
  fi
  SUBSETS="$(
    awk -F, -v policy="${POLICY_NAME}" '
      NR > 1 && $1 == policy && tolower($3) ~ /^(true|yes|1|include|included)$/ {
        print $2
      }
    ' "${POLICY_FILE}" | xargs
  )"
fi

if [[ -z "${SUBSETS}" ]]; then
  echo "No subsets selected. Set OLMO2IR_SUBSETS or check policy ${POLICY_NAME} in ${POLICY_FILE}." >&2
  exit 2
fi

MANIFEST_DIR="${OLMO2IR_DATA_ROOT}/_download_manifests"
mkdir -p "${MANIFEST_DIR}"
RUN_MANIFEST="${MANIFEST_DIR}/${POLICY_NAME}.hf_download_run.tsv"
printf 'subset\tstatus\tstarted_at\tcompleted_at\telapsed_seconds\n' > "${RUN_MANIFEST}"

echo "dataset=${DATASET_ID}"
echo "revision=${REVISION}"
echo "policy=${POLICY_NAME}"
echo "subsets=${SUBSETS}"
echo "run_manifest=${RUN_MANIFEST}"

for subset in ${SUBSETS}; do
  STARTED_AT="$(date -u +%Y-%m-%dT%H:%M:%SZ)"
  SECONDS=0
  STATUS=complete

  echo "downloading_subset=${subset}"
  if ! hf download "${DATASET_ID}" \
    --repo-type=dataset \
    --revision "${REVISION}" \
    --include "data/${subset}/**" \
    --local-dir "${OLMO2IR_DATA_ROOT}"; then
    STATUS=failed
  fi

  ELAPSED_SECONDS="${SECONDS}"
  COMPLETED_AT="$(date -u +%Y-%m-%dT%H:%M:%SZ)"
  printf '%s\t%s\t%s\t%s\t%s\n' \
    "${subset}" \
    "${STATUS}" \
    "${STARTED_AT}" \
    "${COMPLETED_AT}" \
    "${ELAPSED_SECONDS}" >> "${RUN_MANIFEST}"

  SUBSET_MANIFEST="${MANIFEST_DIR}/${subset}.hf_download.tsv"
  {
    printf 'dataset\trevision\tsubset\toutput_root\thf_home\tstarted_at\tcompleted_at\telapsed_seconds\tstatus\n'
    printf '%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\n' \
      "${DATASET_ID}" \
      "${REVISION}" \
      "${subset}" \
      "${OLMO2IR_DATA_ROOT}" \
      "${HF_HOME}" \
      "${STARTED_AT}" \
      "${COMPLETED_AT}" \
      "${ELAPSED_SECONDS}" \
      "${STATUS}"
  } > "${SUBSET_MANIFEST}"

  if [[ "${STATUS}" != "complete" ]]; then
    exit 1
  fi
done
