#!/bin/bash -l
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=100G
#SBATCH --gres=gpu:1
#SBATCH --gpus-per-task=1
#SBATCH --time=02:00:00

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

# setting the API Key
source ../../api_key

# Check Python path
which python
python --version

# Run your Python script
echo "Running pipeline..."

python ConfigParser.py --config_path instantTriplificationEnqueuingSubjects.yaml