#!/bin/bash
#SBATCH --job-name=cloze-pll-eval
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=64G
#SBATCH --gres=gpu:1
#SBATCH --gpus-per-task=1
#SBATCH --time=03:00:00
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err

mkdir -p logs

module load release/25.06
module load CUDA/12.8.0
module load GCCcore/13.3.0
module load Python/3.12.3
source ../../materializationVenv/bin/activate

echo "Environment activated"

export ROOT=$(dirname $(dirname $PWD))

# use existing HF cache in project root
export HF_HOME=$ROOT/hf_home
export TRANSFORMERS_CACHE=$HF_HOME/transformers
export HF_HUB_CACHE=$HF_HOME/hub

echo "ROOT = $ROOT"
echo "HF_HOME = $HF_HOME"
ls $HF_HOME

# Check Python path
which python
python --version

# Confirm GPU visibility
nvidia-smi --query-gpu=name,memory.total --format=csv

echo "Starting PLL cloze evaluation"

python -u eval_cloze_prompts_bert.py\
    --probes-parquet entity_extraction_output/cloze_probes.parquet \
    --output-token-parquet entity_extraction_output/cloze_evaluation_pll_tokens.parquet \
    --output-entity-parquet entity_extraction_output/cloze_evaluation_pll_entities.parquet \
    --model-name BabyLM-community/babylm-baseline-100m-gpt-bert-mixed \
    --batch-size 256 \
    --top-k 1 5 10 \
    --mask-mode single \
    --store-top-k \
    --max-seq-length 512 \
