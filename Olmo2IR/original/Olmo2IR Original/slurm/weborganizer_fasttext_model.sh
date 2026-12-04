#!/usr/bin/env bash
# Source after hf_cache_env.sh and the project venv are active. Resolves the
# WebOrganizer fastText topic classifier from the configured Hugging Face cache.

if [[ -n "${OLMO2IR_WEBORGANIZER_FASTTEXT_MODEL:-}" ]]; then
  if [[ ! -f "${OLMO2IR_WEBORGANIZER_FASTTEXT_MODEL}" ]]; then
    echo "OLMO2IR_WEBORGANIZER_FASTTEXT_MODEL does not exist: ${OLMO2IR_WEBORGANIZER_FASTTEXT_MODEL}" >&2
    exit 1
  fi
  export OLMO2IR_WEBORGANIZER_FASTTEXT_MODEL
  echo "weborganizer_fasttext_model=${OLMO2IR_WEBORGANIZER_FASTTEXT_MODEL}"
  return 0 2>/dev/null || exit 0
fi

if ! python -c "import huggingface_hub" >/dev/null 2>&1; then
  echo "huggingface_hub not found. Activate the project environment built from requirements.txt." >&2
  exit 1
fi

WEBORGANIZER_REPO="${OLMO2IR_WEBORGANIZER_FASTTEXT_REPO:-allenai/dolma3-fasttext-weborganizer-topic-classifier}"
WEBORGANIZER_REVISION="${OLMO2IR_WEBORGANIZER_FASTTEXT_REVISION:-main}"
WEBORGANIZER_FILENAME="${OLMO2IR_WEBORGANIZER_FASTTEXT_FILENAME:-model.bin}"

echo "weborganizer_fasttext_repo=${WEBORGANIZER_REPO}"
echo "weborganizer_fasttext_revision=${WEBORGANIZER_REVISION}"

OLMO2IR_WEBORGANIZER_FASTTEXT_MODEL="$(
  python -c 'import os
import sys
from huggingface_hub import hf_hub_download

print(
    hf_hub_download(
        repo_id=sys.argv[1],
        filename=sys.argv[2],
        revision=sys.argv[3],
        cache_dir=os.environ.get("HF_HUB_CACHE") or None,
    )
)' "${WEBORGANIZER_REPO}" "${WEBORGANIZER_FILENAME}" "${WEBORGANIZER_REVISION}"
)"

if [[ ! -f "${OLMO2IR_WEBORGANIZER_FASTTEXT_MODEL}" ]]; then
  echo "Downloaded model path does not exist: ${OLMO2IR_WEBORGANIZER_FASTTEXT_MODEL}" >&2
  exit 1
fi

export OLMO2IR_WEBORGANIZER_FASTTEXT_MODEL
echo "weborganizer_fasttext_model=${OLMO2IR_WEBORGANIZER_FASTTEXT_MODEL}"
