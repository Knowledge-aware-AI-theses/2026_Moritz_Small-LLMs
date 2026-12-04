#!/bin/bash
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=200G
#SBATCH --gres=gpu:2
#SBATCH --gpus-per-task=2
#SBATCH --time=02:00:00

module load release/24.04 
module load GCCcore/13.3.0
module load Python/3.12.3
source ../../tinyLLMVenvFaithful/bin/activate  


echo "Environment activated"

# Check Python path
which python
python --version

# Run your Python script
echo "Running pipeline..."

# Run your script with arguments
python pipeline.py --model allenai/OLMo-2-0325-32B-Instruct