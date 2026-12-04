#!/bin/bash
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=100G
#SBATCH --gres=gpu:2
#SBATCH --gpus-per-task=2
#SBATCH --time=02:00:00

module load release/25.06
module load CUDA/12.8.0
module load GCCcore/13.3.0
module load Python/3.12.3
source ../../../materializationVenv/bin/activate  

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

# Run your Python script
echo "Running pipeline..."

python noVLLMStrongRelCheck.py --topic Naruto --depth 2 --query_model allenai/OLMo-2-0425-1B-Instruct --ne_model allenai/Olmo-3.1-32B-Instruct