#!/usr/bin/env bash
#SBATCH --job-name=olmo2ir-compute-filter-stats
#SBATCH --partition=romeo
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=3       # Sufficient for fast I/O scanning
#SBATCH --mem=64G               # Ample RAM for loading kept doc_ids into a set
#SBATCH --time=04:00:00
#SBATCH --hint=nomultithread
#SBATCH --output=logs/%x-%j.out
#SBATCH --error=logs/%x-%j.err

set -euo pipefail

# Directly initialize Lmod for non-interactive Slurm subshells
if [[ -f /usr/share/lmod/lmod/init/bash ]]; then
  source /usr/share/lmod/lmod/init/bash
fi

# Clear inherited module state and load standard stack
module --force purge
module load release/25.06
module load GCCcore/13.3.0
module load Python/3.12.3

PROJECT_ROOT="$(cd "${OLMO2IR_PROJECT_ROOT:-${SLURM_SUBMIT_DIR:-$PWD}}" && pwd)"
if [[ ! -d "$PROJECT_ROOT/03_alt_subcorpus" ]]; then
  echo "Project root not found: $PROJECT_ROOT" >&2
  echo "Submit from the Olmo2IR repository root or set OLMO2IR_PROJECT_ROOT." >&2
  exit 1
fi

cd "$PROJECT_ROOT"
mkdir -p logs

# 2. Activate Python Virtual Environment
VENV_PATH="${OLMO2IR_VENV:-$PROJECT_ROOT/../.venv}"
echo "Activating virtual environment from: $VENV_PATH"
if [[ ! -d "$VENV_PATH" ]]; then
  echo "ERROR: Virtual environment not found at: $VENV_PATH" >&2
  exit 1
fi

source "$VENV_PATH/bin/activate"
echo "Virtual environment activated: $VIRTUAL_ENV"

# Check for required packages
echo "Checking for required packages..."
MISSING_PKGS=()
for pkg_check in "pyarrow" "zstandard"; do
  python -c "import ${pkg_check}" 2>/dev/null || MISSING_PKGS+=("$pkg_check")
done
if (( ${#MISSING_PKGS[@]} > 0 )); then
  echo "ERROR: missing packages in $VENV_PATH: ${MISSING_PKGS[*]}" >&2
  exit 1
fi

# 3. Environment Variables & Defaults
OLMO2IR_DATA_ROOT="${OLMO2IR_DATA_ROOT:-$PROJECT_ROOT/../olmo-mix-1124}"
: "${OLMO2IR_LEXICAL_SUBCORPUS_DIR:=03_alt_subcorpus/outputs/topic_filter}"

if [[ ! -d "$OLMO2IR_DATA_ROOT" ]]; then
    echo "ERROR: Dataset root directory does not exist: $OLMO2IR_DATA_ROOT" >&2
    exit 1
fi

# Optional output path if you want to export discarded doc IDs to a file
EXPORT_DISCARDED_PATH="$PROJECT_ROOT/03_alt_subcorpus/outputs/discarded_docs.jsonl"

# 4. Execute Stats Calculation
echo "Starting filtering statistics calculation..."
python -u 03_alt_subcorpus/step03_filtered_amount.py \
  --input-dir "$OLMO2IR_DATA_ROOT" \
  --total-kept 14136503

echo "Job completed successfully."