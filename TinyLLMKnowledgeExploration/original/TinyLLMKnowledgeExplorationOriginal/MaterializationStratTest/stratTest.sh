#!/bin/bash
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1 
#SBATCH --mem=50G
#SBATCH --gres=gpu:1
#SBATCH --gpus-per-task=1
#SBATCH --time=00:30:00

module load release/25.06
module load GCCcore/13.3.0
module load Python/3.12.3
source ../../materializationVenv/bin/activate  


echo "Environment activated"

# Check Python path
which python
python --version

# Run your Python script
echo "Running pipeline..."

python StratTest.py 