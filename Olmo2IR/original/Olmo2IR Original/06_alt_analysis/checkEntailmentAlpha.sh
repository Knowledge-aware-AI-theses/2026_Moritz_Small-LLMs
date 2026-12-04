#!/bin/bash
#SBATCH --job-name=qwen3-nli
#SBATCH --partition=alpha
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=100G
#SBATCH --gres=gpu:4
#SBATCH --gpus-per-task=4
#SBATCH --time=01:00:00
#SBATCH --output=logs/%x-%j.out
#SBATCH --error=logs/%x-%j.err

set -e

# ---------------------------------------------------------------------
# Modules
# ---------------------------------------------------------------------

module load release/25.06
module load CUDA/12.8.0
module load GCCcore/13.3.0
module load Python/3.12.3

PROJECT_ROOT="$(cd "${OLMO2IR_PROJECT_ROOT:-${SLURM_SUBMIT_DIR:-$PWD}}" && pwd)"
if [[ ! -d "$PROJECT_ROOT/04_index" || ! -d "$PROJECT_ROOT/slurm" ]]; then
  echo "Project root not found: $PROJECT_ROOT" >&2
  echo "Submit from the Olmo2IR repository root or set OLMO2IR_PROJECT_ROOT." >&2
  exit 1
fi

cd "$PROJECT_ROOT"

source 06_alt_analysis/vllmVenv/bin/activate

echo "Environment activated"

# ---------------------------------------------------------------------
# Project root / HuggingFace cache
# ---------------------------------------------------------------------

export ROOT="$PROJECT_ROOT"

export HF_HOME="$ROOT/hf_home"
export TRANSFORMERS_CACHE="$HF_HOME/transformers"
export HF_HUB_CACHE="$HF_HOME/hub"

echo "ROOT = $ROOT"
echo "HF_HOME = $HF_HOME"

# ---------------------------------------------------------------------
# Environment
# ---------------------------------------------------------------------

which python
python --version

which vllm
vllm --version

nvidia-smi

# ---------------------------------------------------------------------
# vLLM settings
# ---------------------------------------------------------------------

export VLLM_WORKER_MULTIPROC_METHOD=spawn
export TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS=1

# ---------------------------------------------------------------------
# Input / output
# ---------------------------------------------------------------------

MODEL="Qwen/Qwen3-32B"

INPUT_FILE="${OLMO2IR_ENTAILMENT_INPUT_FILE:-05_alt_tracing/outputs_complete/sentence_reranked_complete.jsonl}"
OUTPUT_FILE="${OLMO2IR_ENTAILMENT_OUTPUT_FILE:-05_alt_tracing/outputs_complete/nliQwen3_32B.jsonl}"

mkdir -p finalOutput
mkdir -p logs

# ---------------------------------------------------------------------
# Run
# ---------------------------------------------------------------------

echo "Starting Qwen3 NLI inference..."

python -u 06_alt_analysis/checkEntailment.py \
    --model "$MODEL" \
    --input_file_path "$INPUT_FILE" \
    --output_file_path "$OUTPUT_FILE" \
    --tensor_parallel_size 4 \
    --max_new_tokens 8192 \
    --gpu_memory_utilization 0.90 \
    --max_model_len 16384 \
    --test_set triplesBabylon32BHelpRel1B

echo "NLI inference finished."