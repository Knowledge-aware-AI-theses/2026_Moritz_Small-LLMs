#!/usr/bin/env bash
#SBATCH --job-name=olmo2ir-fact-topics
#SBATCH --partition=romeo
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --time=00:30:00
#SBATCH --cpus-per-task=2
#SBATCH --mem=10G
#SBATCH --output=logs/%x-%j.out
#SBATCH --error=logs/%x-%j.err

set -euo pipefail

module load release/25.06
module load GCCcore/13.3.0
module load Python/3.12.3

PROJECT_ROOT="$(cd "${OLMO2IR_PROJECT_ROOT:-${SLURM_SUBMIT_DIR:-$PWD}}" && pwd)"
if [[ ! -d "$PROJECT_ROOT/02_vocabulary" || ! -d "$PROJECT_ROOT/slurm" ]]; then
  echo "Project root not found: $PROJECT_ROOT" >&2
  exit 1
fi

cd "$PROJECT_ROOT"
mkdir -p logs
source "$PROJECT_ROOT/slurm/hf_cache_env.sh"
source "${OLMO2IR_VENV:-$PROJECT_ROOT/../.venv}/bin/activate"
source "$PROJECT_ROOT/slurm/weborganizer_fasttext_model.sh"

: "${OLMO2IR_FACT_BLOCK_DIR:=02_vocabulary/topicClassificationInputData}"
: "${OLMO2IR_FACT_BLOCK_GLOB:=*.jsonl}"
: "${OLMO2IR_FACT_TOPIC_DIR:=02_vocabulary/outputs/facts_topic_collection}"

python -u 02_vocabulary/create_facts_topic_collection.py \
  --input-dir "$OLMO2IR_FACT_BLOCK_DIR" \
  --input-glob "$OLMO2IR_FACT_BLOCK_GLOB" \
  --output-dir "$OLMO2IR_FACT_TOPIC_DIR" \
  --fasttext-model "$OLMO2IR_WEBORGANIZER_FASTTEXT_MODEL" \
  --top-k "${OLMO2IR_TOPIC_TOP_K:-2}" \
  --min-score "${OLMO2IR_TOPIC_MIN_SCORE:-0.0}"
