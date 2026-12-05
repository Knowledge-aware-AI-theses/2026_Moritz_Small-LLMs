#!/bin/bash
#SBATCH --job-name=query-entity-example-canonicalization
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=20G
#SBATCH --gres=gpu:1
#SBATCH --gpus-per-task=1
#SBATCH --time=03:00:00
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err

mkdir -p logs
mkdir -p canonicalizationOutputEx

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

echo "ROOT = $ROOT"
echo "HF_HOME = $HF_HOME"
ls $HF_HOME

which python
python --version

nvidia-smi --query-gpu=name,memory.total --format=csv

echo "Starting query-entity canonicalization with triple examples"

python -u caseStudyCanonicalizationQERE.py \
    --input cleanedOutput/triplesBabylonLooseRel1B.jsonl \
    --output canonicalizationOutputEx/query_entity_relation_synonyms_1B_loose_rel_clean_examples.json \
    --synonym-cache canonicalizationOutputEx/query_entity_relation_synonym_cache_1B_loose_rel_clean_examples.json \
    --verification-log canonicalizationOutputEx/query_entity_relation_verification_log_1B_loose_rel_clean_examples.jsonl \
    --embedding-cache canonicalizationOutputEx/triple_embeddings_bge_small.npz \
    --model-name allenai/OLMo-2-0425-1B-Instruct \
    --embedding-model BAAI/bge-small-en-v1.5 \
    --max-iterations 10 \
    --generation-batch-size 2048 \
    --verification-batch-size 512 \
    --embedding-batch-size 256 \
    --num-examples 3 \
    --max-new-tokens 256 \
    --verification-max-new-tokens 200

echo "Canonicalization finished"