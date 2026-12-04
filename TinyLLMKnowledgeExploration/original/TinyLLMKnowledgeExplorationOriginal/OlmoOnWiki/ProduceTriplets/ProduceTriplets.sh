#!/bin/bash
#SBATCH --nodes=1
#SBATCH --ntasks=2
#SBATCH --cpus-per-task=1
#SBATCH --mem=200G
#SBATCH --gres=gpu:2
#SBATCH --gpus-per-task=1
#SBATCH --gpu-bind=single:1
#SBATCH --time=12:00:00

module load release/24.04 
module load GCCcore/13.3.0
module load Python/3.12.3
source ../../../tinyLLMVenvFaithful/bin/activate  


echo "Environment activated"

# Check Python path
which python
python --version

# Run your Python script
echo "Running pipeline..."

# Run your script with arguments
srun --gpu-bind=single:1 python ProduceTriplets.py --model allenai/OLMo-2-0325-32B-Instruct
