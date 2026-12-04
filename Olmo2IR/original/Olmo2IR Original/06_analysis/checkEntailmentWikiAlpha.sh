#!/bin/bash
#SBATCH --job-name=qwen3-nli-Wiki-alpha
#SBATCH --partition=alpha
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=200G
#SBATCH --gres=gpu:4
#SBATCH --gpus-per-task=4
#SBATCH --time=02:00:00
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

# NOTE: this venv was built for Capella. Alpha (AMD EPYC + A100, sm_80) is
# also x86_64 and stock vLLM wheels include sm_80 kernels, so it should
# work. If the module load lines above fail on Alpha, check what exists
# there with: module spider CUDA ; module spider Python
# (each ZIH cluster has its own module tree, and the A100s need CUDA >= 11).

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

OUTPUT_FILE="${OLMO2IR_ENTAILMENT_OUTPUT_FILE:-06_analysis/WikiEntailmentResultsQwen/nliQwen3_32B.jsonl}"

mkdir -p finalOutput
mkdir -p logs

# ---------------------------------------------------------------------
# Run
# ---------------------------------------------------------------------

echo "Starting Qwen3 NLI inference..."

python -u 06_analysis/checkEntailmentWiki.py \
    --model "$MODEL" \
    --input_file_paths \
        06_analysis/outputs/evaluation_filtered/semantic_top3_matches.jsonl \
        06_analysis/outputs/missing_evaluation_filtered/semantic_top3_matches.jsonl \
    --output_file_path "$OUTPUT_FILE" \
    --tensor_parallel_size 4 \
    --max_new_tokens 4096 \
    --gpu_memory_utilization 0.90 \
    --max_model_len 32768 \
    --batch_size 4096 \
    --max_num_seqs 128 \
    --max_premise_chars 60000

# the raw input shows as the natural cliff between real sentences and
# corrupted outliers (e.g. a vocabulary word list dumped into
# the match 'sentence' field). Anything over this is
# permanently marked FILTERED_TOO_LONG and never generated on - this is
# for genuinely corrupted data, not merely long premises (those should
# rely on --max_model_len deferral + a later long pass instead, see
# below).

# No --test_set: every distinct source_file across the input files is now
# processed into its own output file (OUTPUT_FILE with '_<source_file>'
# appended), and each is checkpointed independently:
#   - a source_file whose output already covers every one of its rows
#     is skipped entirely, before the model is even loaded
#   - a partially-written output file resumes from where it left off,
#     at row (query) granularity, via --checkpoint_key (default
#     query_text)
# This means a timed-out/resubmitted job picks up where it stopped
# instead of redoing everything. The default OUTPUT_FILE is the same as in
# the Capella script, so a run started on Capella can be continued on
# Alpha (and vice versa) - but don't run both at the same time.
# To process just one source_file (e.g. for testing), pass
# --test_set <name> as before.

# Throughput tuning notes (A100-40GB x4, tensor parallel 4):
#   --batch_size    only bounds how many requests are queued between
#                   disk flushes/progress logs (llm.generate() is
#                   synchronous, so it does NOT control GPU concurrency
#                   on its own) - keep it >> --max_num_seqs.
#   --max_num_seqs  the real concurrency lever, but here it is bounded by
#                   the KV cache: after ~65 GB of weights, 4x 40 GiB at
#                   0.90 utilization leaves roughly 60-70 GB for KV cache
#                   (Qwen3-32B needs ~256 KiB of KV per token), i.e. only a
#                   few hundred thousand tokens in flight - much less than
#                   on 2x H100. 128 is a conservative start; check the
#                   "Maximum concurrency for N tokens per request" line
#                   vLLM prints at startup and raise it if there is room.
#                   If you hit CUDA OOM at startup, lower
#                   --gpu_memory_utilization to 0.85.
#   --quantization fp8   NOT recommended on A100: Ampere has no native FP8
#                   compute, so you would not get the H100 speedup.
#   --no_thinking   test on a small labeled sample first. If label
#                   accuracy holds up without the reasoning trace, pair
#                   it with a much lower --max_new_tokens, e.g.:
#                     --no_thinking --max_new_tokens 512
#                   Most of the current 4096-token budget is spent on
#                   reasoning, not the final label, so this can be a
#                   large per-request latency win.

echo "NLI inference finished."