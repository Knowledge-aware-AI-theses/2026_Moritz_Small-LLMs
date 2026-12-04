#!/bin/bash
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
source ../../../../materializationVenv/bin/activate  

echo "Environment activated"

export ROOT=$(dirname $(dirname $PWD))

export HF_HOME=$ROOT/hf_home
export TRANSFORMERS_CACHE=$HF_HOME/transformers
export HF_HUB_CACHE=$HF_HOME/hub

export VLLM_WORKER_MULTIPROC_METHOD=spawn
export TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS=1        

python -u confidenceAnnotateSentences.py \
    --model allenai/OLMo-2-0425-1B-Instruct \
    --input_files \
        ./cleanedOutput/triplesBabylon32BHelpRel1B.jsonl \
        ./cleanedOutput/triplesBabylonExpRel1B.jsonl \
        ./cleanedOutput/triplesBabylonLooseRel1B.jsonl \
        ./cleanedOutput/triplesDAX1B.jsonl \
        ./cleanedOutput/triplesFromSents1BCleanFormat.jsonl \
        ./cleanedOutput/triplesTBBT1B.jsonl \
    --output_dir ./annotated_results \
    --batch_size 2048 \
    --num_cpu_workers 4 \
    --tensor_parallel_size 1