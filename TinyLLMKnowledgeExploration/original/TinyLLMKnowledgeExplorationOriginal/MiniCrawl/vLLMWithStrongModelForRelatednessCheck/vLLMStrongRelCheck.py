import os
import multiprocessing as mp

mp.set_start_method("spawn", force=True)

os.environ["VLLM_WORKER_MULTIPROC_METHOD"] = "spawn"

from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig, LogitsProcessor
import torch
import json
from collections import defaultdict
import argparse
from vllm import LLM, SamplingParams
import re
import os
import numpy as np
import random

def main():
    SEED = 0
    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    torch.cuda.manual_seed_all(SEED)

    parser = argparse.ArgumentParser(description="MiniCrawl")
    parser.add_argument("--topic", type=str, default="Naruto", help="Sub-crawl topic")
    parser.add_argument("--depth", type=int, default=3, help="Max depth")
    parser.add_argument("--query_model", type=str, default="allenai/OLMo-2-0425-1B-Instruct", help="Model for query generation and relatedness checks")
    parser.add_argument("--ne_model", type=str, default="allenai/Olmo-3.1-32B-Instruct", help="Model for named entity recognition")
    args = parser.parse_args()

    subcrawlTopic = args.topic
    maxDepth = args.depth
    queryModelName = args.query_model
    neModelName = args.ne_model

    query_tokenizer = AutoTokenizer.from_pretrained(queryModelName, use_fast=False) # use_fast=False because the fast tokenizer is sometimes weird


    query_tokenizer.padding_side = "left"
    query_tokenizer.pad_token = query_tokenizer.eos_token

    query_model_vllm = LLM(
        model=queryModelName,
        tensor_parallel_size=1,
        gpu_memory_utilization=0.05,
        max_model_len=1360,
        seed=SEED
    )

    ne_tokenizer = AutoTokenizer.from_pretrained(
        neModelName,
        use_fast=False
    )

    ne_tokenizer.padding_side = "left"
    ne_tokenizer.pad_token = ne_tokenizer.eos_token

    ne_model = LLM(
        model=neModelName,
        tensor_parallel_size=2,
        gpu_memory_utilization=0.6,
        max_model_len=1360,
        seed=SEED,
        #**quant_args
    )

    #Steps: 
    # 1. Generate bullet points
    # 2. Identify NEs in the generated bullet points
    # 3. check if the bullet point is related to the crawl topic
    # 4. if it is related, repeat step 1

    bulletPointPromptPrefix = '''What are facts in the form of bullet points about '''
    # + Entity +
    bulletPointPromptSuffix = '''?

    1. ''' # think about adding the 1. back to the output for the sake of parsing

    #neDetectionPrompt = f'''Given a text: extract all named entities which belong to the topic {subcrawlTopic} as a numbered list.
    #This is the text: '''
    neDetectionPrompt = f'''Given a text: extract all named entities which are related to the topic of {subcrawlTopic} as a numbered list. Don't give any explanations. This is the text:'''

        
    #here we will use a new usePrompt function using vLLM and batches
    sampling_params = SamplingParams(
        temperature=0.0,
        top_p=1.0,
        top_k=-1,
        max_tokens=1024
    )

    def usePromptBatch(prompts, model):

        outputs = model.generate(
            prompts,
            sampling_params
        )

        return [
            output.outputs[0].text
            for output in outputs
        ]

    results = defaultdict(list) #structure: entity: [Occurrences:  depth, response, child entities]
    workingSet = [(subcrawlTopic, 0)]

    def buildOccurence(depth, response, childEntities):
        return {
            "depth": depth, #should be int
            "response": response, #should be a string
            "childEntities": childEntities #should be a list of strings
        }

    #note: in this test run we don't use any dedup or canonicalization
    #DOES THIS TERMINATE??? -> it should 
    while len(workingSet) > 0:
        currentDepth = workingSet[0][1]
        if currentDepth > maxDepth:
            break
        currentEntities = [e for e, d in workingSet if d == currentDepth]
        workingSet = [(e, d) for e, d in workingSet if d != currentDepth]
        bulletPointPrompts = [bulletPointPromptPrefix + entity + bulletPointPromptSuffix for entity in currentEntities]

        bulletPointsList = usePromptBatch(bulletPointPrompts, model=query_model_vllm)
        bulletPointList = ['1. ' + bp for bp in bulletPointsList]
        neDetectionToUseList = [neDetectionPrompt + '\n\n' + bp for bp in bulletPointList]

        neListUnparsedList = usePromptBatch(neDetectionToUseList, model=ne_model)
        
        neListList = [
            [
                re.sub(r"^\s*[\-\*\d\.\)\:]+\s*", "", ne).strip()
                for ne in neListUnparsed.split('\n')
                if ne.strip()
            ]
            for neListUnparsed in neListUnparsedList
        ]

        flatNEList = [
            ne
            for sublist in neListList
            for ne in sublist
        ]

        for ne in flatNEList:
            workingSet.append((ne, currentDepth + 1))
        for entity, bp, ne in zip(currentEntities, bulletPointList, neListList):
            results[entity].append(buildOccurence(currentDepth, bp, ne))

    with open("vLLMStrongModelRelCheckMiniCrawl" + subcrawlTopic + ".json", "w") as f: 
        json.dump(results, f, indent=4)

if __name__ == "__main__":
    main()