#!/usr/bin/env bash
# Source after PROJECT_ROOT is set. Keeps Hugging Face state in the active
# workspace instead of the account's default capped cache location.

if [[ -z "${PROJECT_ROOT:-}" ]]; then
  echo "PROJECT_ROOT must be set before sourcing slurm/hf_cache_env.sh" >&2
  exit 1
fi

OLMO2IR_WORKSPACE_ROOT="${OLMO2IR_WORKSPACE_ROOT:-$(cd "$PROJECT_ROOT/.." && pwd)}"

export HF_HOME="${HF_HOME:-${OLMO2IR_WORKSPACE_ROOT}/_hf_home}"
export HF_HUB_CACHE="${HF_HUB_CACHE:-${HF_HOME}/hub}"
export HF_XET_CACHE="${HF_XET_CACHE:-${HF_HOME}/xet}"
export HF_DATASETS_CACHE="${HF_DATASETS_CACHE:-${HF_HOME}/datasets}"
export SENTENCE_TRANSFORMERS_HOME="${SENTENCE_TRANSFORMERS_HOME:-${HF_HUB_CACHE}}"

mkdir -p \
  "${HF_HOME}" \
  "${HF_HUB_CACHE}" \
  "${HF_XET_CACHE}" \
  "${HF_DATASETS_CACHE}" \
  "${SENTENCE_TRANSFORMERS_HOME}"

echo "hf_home=${HF_HOME}"
echo "hf_hub_cache=${HF_HUB_CACHE}"
