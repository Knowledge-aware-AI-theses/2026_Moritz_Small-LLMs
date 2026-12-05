#!/bin/bash
#SBATCH --job-name=gemma4-nli
#SBATCH --partition=capella
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=100G
#SBATCH --gres=gpu:2
#SBATCH --gpus-per-task=2
#SBATCH --time=6:00:00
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

# Gemma 4 needs vLLM >= 0.19 and transformers >= 5. If the existing venv is older,
# create a SEPARATE one (so the Qwen setup keeps working) and point to it:
#   OLMO2IR_VENV=06_alt_analysis/vllmVenvGemma4 sbatch <this script>
VENV_DIR="${OLMO2IR_VENV:-06_alt_analysis/vllmVenv}"
source "$VENV_DIR/bin/activate"

echo "Environment activated: $VENV_DIR"
python -c "import vllm, transformers; print('vllm', vllm.__version__, '| transformers', transformers.__version__)"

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

# Model + output tag are overridable so different models never share/overwrite output files:
#   OLMO2IR_MODEL=google/gemma-4-26B-A4B-it OLMO2IR_MODEL_TAG=Gemma4_26B_A4B sbatch <this script>
#MODEL="${OLMO2IR_MODEL:-google/gemma-4-31B-it}"   # Apache-2.0; 31B dense, ~62 GB in BF16
#MODEL_TAG="${OLMO2IR_MODEL_TAG:-Gemma4_31B}"
MODEL="${OLMO2IR_MODEL:-google/gemma-4-26B-A4B-it}"
MODEL_TAG="${OLMO2IR_MODEL_TAG:-Gemma4_26B_A4B}"

INPUT_FILE="${OLMO2IR_ENTAILMENT_INPUT_FILE:-05_alt_tracing/outputs_complete/sentence_reranked_complete.jsonl}"
OUTPUT_FILE="${OLMO2IR_ENTAILMENT_OUTPUT_FILE:-05_alt_tracing/outputs_complete/nli${MODEL_TAG}.jsonl}"

mkdir -p finalOutput
mkdir -p logs

# ---------------------------------------------------------------------
# Run
# ---------------------------------------------------------------------

echo "Starting Gemma 4 NLI inference..."

python -u 06_alt_analysis/checkEntailmentGemma4.py \
    --model "$MODEL" \
    --input_file_path "$INPUT_FILE" \
    --output_file_path "$OUTPUT_FILE" \
    --tensor_parallel_size 2 \
    --max_new_tokens 4096 \
    --gpu_memory_utilization 0.92 \
    --max_model_len 32768 \
    --batch_size 4096 \
    --max_num_seqs 256 \
    --max_premise_chars 60000 \
    ${OLMO2IR_EXTRA_ARGS:-}

# the raw input shows as the natural cliff between real sentences and
# corrupted outliers (e.g. a vocabulary word list dumped into
# matched_sentence instead of an actual sentence). Anything over this is
# permanently marked FILTERED_TOO_LONG and never generated on - this is
# for genuinely corrupted data, not merely long premises (those should
# rely on --max_model_len deferral + a later long pass instead, see
# below).

# No --test_set: every distinct source_file in $INPUT_FILE is now
# processed into its own output file (OUTPUT_FILE with '_<source_file>'
# appended), and each is checkpointed independently:
#   - a source_file whose output already covers every one of its rows
#     is skipped entirely, before the model is even loaded
#   - a partially-written output file resumes from where it left off,
#     at row (query) granularity, via --checkpoint_key (default
#     query_text)
# This means a timed-out/resubmitted job (see the 1h timeout in your
# job stats) picks up where it stopped instead of redoing everything.
# To process just one source_file (e.g. for testing), pass
# --test_set <name> as before.

# Throughput tuning notes (H100 x2):
#   --batch_size    only bounds how many requests are queued between
#                   disk flushes/progress logs (llm.generate() is
#                   synchronous, so it does NOT control GPU concurrency
#                   on its own) - keep it >> --max_num_seqs.
#   --max_num_seqs  the real concurrency lever; raise until you hit KV
#                   cache OOM, then step back down. Watch GPU FLOPS
#                   utilization on the dashboard - it should sit much
#                   higher than ~0.1-0.15 once this is tuned.
#   --quantization fp8   try this on H100 to roughly halve weight memory
#                   and free room for a larger --max_num_seqs; may also
#                   let you drop --tensor_parallel_size to 1 and run two
#                   data-parallel replicas instead.
#   --no_thinking   test on a small labeled sample first. If label
#                   accuracy holds up without the reasoning trace, pair
#                   it with a much lower --max_new_tokens, e.g.:
#                     --no_thinking --max_new_tokens 512
#                   Most of the current 8192-token budget is spent on
#                   reasoning, not the final label, so this can be a
#                   large per-request latency win.

echo "Gemma 4 NLI inference finished."