#!/bin/bash
#SBATCH --job-name=gemma4-concat-nli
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
#
# IMPORTANT: `logs/` must already exist in the submission directory
# BEFORE you run `sbatch` on this file. SLURM opens the --output/--error
# files above as part of launching the job, before a single line of this
# script's body runs - so `mkdir -p logs` further down cannot create it
# in time on a fresh checkout. If `logs/` is missing, the job fails
# instantly with NO log file at all (nothing to write the failure to),
# which looks like the job vanished. Run `mkdir -p logs` once from the
# repo root before your first submission.

set -e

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

export ROOT="$PROJECT_ROOT"
export HF_HOME=$ROOT/hf_home
export TRANSFORMERS_CACHE=$HF_HOME/transformers
export HF_HUB_CACHE=$HF_HOME/hub

echo "ROOT = $ROOT"
echo "HF_HOME = $HF_HOME"

export VLLM_WORKER_MULTIPROC_METHOD=spawn
export TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS=1

# Model + output tag are overridable so different models never share/overwrite output files:
#   OLMO2IR_MODEL=google/gemma-4-26B-A4B-it OLMO2IR_MODEL_TAG=Gemma4_26B_A4B sbatch <this script>
#MODEL="${OLMO2IR_MODEL:-google/gemma-4-31B-it}"   # Apache-2.0; 31B dense, ~62 GB in BF16
#MODEL_TAG="${OLMO2IR_MODEL_TAG:-Gemma4_31B}"
MODEL="${OLMO2IR_MODEL:-google/gemma-4-26B-A4B-it}"
MODEL_TAG="${OLMO2IR_MODEL_TAG:-Gemma4_26B_A4B}"
INPUT_FILE="${OLMO2IR_ENTAILMENT_INPUT_FILE:-05_alt_tracing/outputs_complete/sentence_reranked_complete.jsonl}"
OUTPUT_FILE="${OLMO2IR_ENTAILMENT_OUTPUT_FILE:-05_alt_tracing/outputs_complete/nliConcat${MODEL_TAG}.jsonl}"

mkdir -p finalOutput
mkdir -p logs

echo "Starting Gemma 4 Concatenated NLI inference..."

python -u 06_alt_analysis/checkEntailmentConcatenatedGemma4.py \
    --model "$MODEL" \
    --input_file_path "$INPUT_FILE" \
    --output_file_path "$OUTPUT_FILE" \
    --top_k 3 \
    --tensor_parallel_size 2 \
    --batch_size 2048 \
    --max_num_seqs 64 \
    --max_new_tokens 8192 \
    --gpu_memory_utilization 0.92 \
    --max_model_len 32768 \
    --max_premise_chars 60000 \
    ${OLMO2IR_EXTRA_ARGS:-}

# --max_premise_chars 60000: same threshold chosen for checkEntailment.sh,
# since both scripts read from the same underlying input and hit the same
# corrupted data (e.g. a vocabulary word list dumped into matched_sentence
# instead of an actual sentence). Here it's applied per candidate sentence
# BEFORE concatenation - a record proceeds with whatever valid sentences
# remain after filtering, or resolves as NO_VALID_SENTENCES if none do.
# Re-verify this threshold still makes sense for this script's own data if
# results look off - the concatenated premises being longer overall (up to
# --top_k sentences joined together) doesn't change the per-sentence
# filtering logic, but is worth keeping in mind.

# No --test_set: every distinct source_file in $INPUT_FILE is processed
# into its own output file (OUTPUT_FILE with '_<source_file>' appended),
# each checkpointed independently - a source_file whose output already
# covers every one of its rows is skipped before the model is even
# loaded, and a partially-written output resumes from where it left off
# at row (query) granularity. Pass --test_set <name> to process just one
# source_file, e.g. for testing.
#
# Throughput tuning notes (H100 x2), carried over from checkEntailment.sh:
#   --batch_size      only bounds how many requests are queued/flushed
#                     at once - keep it well above --max_num_seqs.
#   --max_num_seqs    a ceiling, not necessarily the binding constraint;
#                     vLLM can't exceed what its KV cache can hold for
#                     the given --max_model_len regardless of this value.
#                     Check the "Maximum concurrency for N tokens per
#                     request: Yx" line vLLM prints at startup.
#   --kv_cache_dtype fp8   roughly doubles the concurrency ceiling above
#                     for the same --max_model_len.
#   --max_model_len   NOT copied down from checkEntailment.py's tuned
#                     value - this script concatenates up to --top_k
#                     premises into ONE prompt with ONE reasoning trace,
#                     so both prompt and generation length behave
#                     differently. Measure this script's own output with
#                     analyzeNliLengthsConcatenated.py before lowering
#                     this from 32768.

echo "Gemma 4 Concatenated NLI inference finished."