#!/usr/bin/env bash
#SBATCH --job-name=olmo2ir-topic-partition
#SBATCH --partition=romeo
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --array=0-31            # 32 array jobs for better resource management
#SBATCH --time=08:00:00
#SBATCH --cpus-per-task=34     # 32 workers + overhead
#SBATCH --mem=256G
#SBATCH --hint=nomultithread
#SBATCH --output=logs/%x-%A_%a.out
#SBATCH --error=logs/%x-%A_%a.err

set -euo pipefail

# 1. Environment Modules & Paths
module load release/25.06
module load GCCcore/13.3.0
module load Python/3.12.3

PROJECT_ROOT="$(cd "${OLMO2IR_PROJECT_ROOT:-${SLURM_SUBMIT_DIR:-$PWD}}" && pwd)"
if [[ ! -d "$PROJECT_ROOT/03_alt_subcorpus" || ! -d "$PROJECT_ROOT/slurm" ]]; then
  echo "Project root not found: $PROJECT_ROOT" >&2
  echo "Submit from the Olmo2IR repository root or set OLMO2IR_PROJECT_ROOT." >&2
  exit 1
fi

cd "$PROJECT_ROOT"
mkdir -p logs

# Set Hugging Face cache directories
source "$PROJECT_ROOT/slurm/hf_cache_env.sh"

# Activate Python virtual environment FIRST -- weborganizer_fasttext_model.sh
# (sourced below) resolves the model via the huggingface_hub package, which
# only exists inside the venv, not the bare module-loaded system Python.
VENV_PATH="${OLMO2IR_VENV:-$PROJECT_ROOT/../.venv}"
echo "Activating virtual environment from: $VENV_PATH"
if [[ ! -d "$VENV_PATH" ]]; then
  echo "ERROR: Virtual environment not found at: $VENV_PATH" >&2
  echo "Please create it with: python -m venv $VENV_PATH" >&2
  echo "Then install requirements: source $VENV_PATH/bin/activate && pip install -r requirements.txt" >&2
  exit 1
fi

source "$VENV_PATH/bin/activate"
echo "Virtual environment activated: $VIRTUAL_ENV"
echo "Python path: $(which python)"
echo "Python version: $(python --version)"

# Load WebOrganizer fastText model path (needs huggingface_hub -- venv must
# already be active, see above)
source "$PROJECT_ROOT/slurm/weborganizer_fasttext_model.sh"

# Check for required packages -- FAIL FAST rather than auto-install. With
# --array=0-31, up to 32 array tasks could start close together and each
# independently run `pip install` against the SAME shared .venv if a package
# were missing -- a real race that can leave site-packages half-installed
# (torn files, partial .dist-info), a much worse failure mode than a clean
# "package missing" error. Install missing packages manually once, yourself,
# before submitting: `source $VENV_PATH/bin/activate && pip install <pkg>`.
echo "Checking for required packages..."
MISSING_PKGS=()
for pkg_check in "huggingface_hub" "fasttext" "pandas" "zstandard" "pyarrow"; do
  python -c "import ${pkg_check}" 2>/dev/null || MISSING_PKGS+=("$pkg_check")
done
if (( ${#MISSING_PKGS[@]} > 0 )); then
  echo "ERROR: missing packages in $VENV_PATH: ${MISSING_PKGS[*]}" >&2
  echo "Install them once, manually, before submitting (NOT from inside this array job):" >&2
  echo "  source $VENV_PATH/bin/activate && pip install ${MISSING_PKGS[*]}" >&2
  exit 1
fi
echo "All required packages present."

# 2. Environment Variables & Defaults
OLMO2IR_DATA_ROOT="${OLMO2IR_DATA_ROOT:-$PROJECT_ROOT/../olmo-mix-1124}"
if [[ ! -d "$OLMO2IR_DATA_ROOT/data" ]]; then
    echo "ERROR: Dataset root does not contain a data/ directory:" >&2
    echo "  $OLMO2IR_DATA_ROOT" >&2
    exit 1
fi

echo "Dataset root: $OLMO2IR_DATA_ROOT"

: "${OLMO2IR_TOPIC_COLLECTION:=02_vocabulary/outputs/facts_topic_collection}"
: "${OLMO2IR_LEXICAL_SUBCORPUS_DIR:=03_alt_subcorpus/outputs/topic_filter}"
: "${OLMO2IR_TOPIC_SYNTACTIC_WORKERS:=32}"  # Max 32 workers per job

# Topic filtering parameters (matching 03_topic_syntactic_filter.sh)
: "${OLMO2IR_MAX_TARGET_TOPICS:=8}"
: "${OLMO2IR_TOPIC_TOP_K:=2}"
: "${OLMO2IR_TOPIC_MIN_SCORE:=0.0}"

# Multi-node sharding: derived automatically from the Slurm array
: "${OLMO2IR_NODE_ID:=${SLURM_ARRAY_TASK_ID:-0}}"
#: "${OLMO2IR_NUM_NODES:=${SLURM_ARRAY_TASK_COUNT:-32}}"  # Match array size
: "${OLMO2IR_NUM_NODES:=32}"

# CPU Thread limits to prevent thread contention during multiprocessing
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export NUMEXPR_NUM_THREADS=1

echo "[node ${OLMO2IR_NODE_ID}/${OLMO2IR_NUM_NODES}] workers=${OLMO2IR_TOPIC_SYNTACTIC_WORKERS}"
echo "[node ${OLMO2IR_NODE_ID}] topic_collection=${OLMO2IR_TOPIC_COLLECTION}"
echo "[node ${OLMO2IR_NODE_ID}] max_target_topics=${OLMO2IR_MAX_TARGET_TOPICS}, top_k=${OLMO2IR_TOPIC_TOP_K}, min_score=${OLMO2IR_TOPIC_MIN_SCORE}"

# Check if fasttext model exists
if [[ ! -f "$OLMO2IR_WEBORGANIZER_FASTTEXT_MODEL" ]]; then
  echo "ERROR: FastText model not found at: $OLMO2IR_WEBORGANIZER_FASTTEXT_MODEL" >&2
  echo "Please check OLMO2IR_WEBORGANIZER_FASTTEXT_MODEL environment variable." >&2
  exit 1
fi

# Check if topic collection exists
if [[ ! -f "$OLMO2IR_TOPIC_COLLECTION" ]]; then
  echo "WARNING: Topic collection not found at: $OLMO2IR_TOPIC_COLLECTION" >&2
  # Try alternative path
  ALT_TOPIC_COLLECTION="$PROJECT_ROOT/02_vocabulary/outputs/topic_collection.json"
  if [[ -f "$ALT_TOPIC_COLLECTION" ]]; then
    echo "Found topic collection at: $ALT_TOPIC_COLLECTION" >&2
    OLMO2IR_TOPIC_COLLECTION="$ALT_TOPIC_COLLECTION"
  else
    echo "ERROR: Could not find topic collection. Please check the path." >&2
    exit 1
  fi
fi

# 3. Run FastText Topic Partitioning (no syntactic matching)
echo "Starting topic-based filtering..."
python -u 03_alt_subcorpus/topic_based_filter.py \
  --input-dir "$OLMO2IR_DATA_ROOT" \
  --output-dir "$OLMO2IR_LEXICAL_SUBCORPUS_DIR" \
  --fasttext-model "$OLMO2IR_WEBORGANIZER_FASTTEXT_MODEL" \
  --topic-collection "$OLMO2IR_TOPIC_COLLECTION" \
  --max-target-topics "$OLMO2IR_MAX_TARGET_TOPICS" \
  --top-k "$OLMO2IR_TOPIC_TOP_K" \
  --min-score "$OLMO2IR_TOPIC_MIN_SCORE" \
  --workers "$OLMO2IR_TOPIC_SYNTACTIC_WORKERS" \
  --node-id "$OLMO2IR_NODE_ID" \
  --num-nodes "$OLMO2IR_NUM_NODES" \
  --multiprocessing-start-method spawn