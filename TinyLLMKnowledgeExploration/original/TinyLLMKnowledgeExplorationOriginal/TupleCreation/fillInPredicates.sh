#!/bin/bash
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=200G
#SBATCH --gres=gpu:2
#SBATCH --gpus-per-task=2
#SBATCH --time=01:00:00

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


which python
python --version

echo "start the triplification process"

python fillInPredicateTriples.py --model allenai/OLMo-2-0425-1B-Instruct --input_file_path ../MaterializationPipeline/output/facts/worker_0_output_corrected_decoding_results.jsonl --outputfile_name triplifiedFactsMoreCanonical.jsonl --batch_size 4