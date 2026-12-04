#!/bin/bash
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --mem=10G 
#SBATCH --cpus-per-task=4
#SBATCH --time=1:00:00

module load release/24.04 
module load GCCcore/13.3.0
module load Python/3.12.3
source ../../../newVenvOldBroken/bin/activate  

echo "Environment activated"

which python
python --version

echo "start to perform the evaluation"
srun python rfGenAndEval.py -p short -f Both -n 30
echo "results produced"