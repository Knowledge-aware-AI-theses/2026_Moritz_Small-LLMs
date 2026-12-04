from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig, LogitsProcessor
import torch
import json
from collections import defaultdict
import argparse
import re
import os
import pandas as pd
from lmformatenforcer import RegexParser
from lmformatenforcer.integrations.transformers import (
    build_transformers_prefix_allowed_tokens_fn
)

def main():

    parser = argparse.ArgumentParser(description="Triplification")
    parser.add_argument("--model", type=str, default="allenai/OLMo-2-0325-32B-Instruct", help="Model for query generation and relatedness checks")
    parser.add_argument("--input_file_path", type=str, default="input.txt", help="Path to the input file containing sentences to be triplified")
    parser.add_argument("--outputfile_name", type=str, default="triplifiedFacts.txt", help="Name of the output file where the generated triples will be saved")
    parser.add_argument("--batch_size", type=int, default=8, help="(Max) batch size for processing sentences")
    parser.add_argument("--start_index", type=int, default=0, help="Index of flatMapping to resume generation from")
    args = parser.parse_args()

    modelName = args.model

    tokenizer = AutoTokenizer.from_pretrained(modelName, use_fast=True) 
    tokenizer.padding_side = "left"
    tokenizer.pad_token = tokenizer.eos_token

    model = AutoModelForCausalLM.from_pretrained(
        modelName,
        device_map="auto",
        do_sample=False,
        torch_dtype=torch.bfloat16
    )

    data = pd.read_json(args.input_file_path, lines=True) #note: this is a jsonl

    flatMapping = []
    seen_sentences = set()

    for index, row in data.iterrows():
        for idx, sent in enumerate(row["sentences"]):

            if sent in seen_sentences:
                continue

            seen_sentences.add(sent)

            nes = [child["child"] for child in row["child_contexts"] if child["idx"] == idx]
            flatMapping.append((sent, nes))

    batch_size = args.batch_size

    total_items = len(flatMapping)
    print(f"Total processing items discovered: {total_items}")

    if args.start_index > 0:
        print(f"Resuming pipeline from index: {args.start_index}/{total_items}")
        file_mode = "a"
    else:
        file_mode = "w"
    
    prompt = '''You are an information extraction system.

Your task is to extract relational triples in the form:

(subject, predicate, object)

from the provided sentence.

Input:
You will be given:
1. A sentence
2. A list of candidate named entities (NER candidates)

Task:
Extract all relational triples explicitly expressed in the sentence.

Rules:
- Use only information explicitly stated in the sentence.
- Split the sentence into multiple triples if multiple relations exist.
- Prefer using entities from the provided candidate entity list when applicable.
- If an entity is not in the candidate list but clearly appears in the sentence, you may still use it.
- Predicates should be short and normalized relation phrases (e.g., "works_for", "located_in", "part_of", "born_in", "owns").
- Do not add explanations, comments, or extra text.
- If nothing can be extracted then return an empty list.
- You might add an optional time tuple if it is contained in the sentence.

Candidate Entities:
{Candidates}

Sentence:
{Sentence}

Output Format:
Return ONLY a list of triples:

[
    (subject, predicate, object)
    (subject, predicate, object)
]

Answer:
'''
    current_absolute_index = args.start_index
    for i in range(0, total_items, batch_size):
        if i + batch_size <= args.start_index:
            continue
            
        batch = flatMapping[i:i+batch_size]
        
        if i < args.start_index:
            cutoff = args.start_index - i
            batch = batch[cutoff:]
            if not batch:
                continue

        prompts = []
        prefix_fns = []
        triple_regex = r"\[\s*(\(\s*[^,\[\]\(\)]+\s*,\s*[^,\[\]\(\)]+\s*,\s*[^,\[\]\(\)]+\s*\)(\s*,\s*)?)*\]?"

        for sentence, candidates in batch:
            formatted_prompt = prompt.format(Candidates=candidates, Sentence=sentence)
            prompts.append(formatted_prompt)
            
            local_parser = RegexParser(triple_regex)
            local_prefix_fn = build_transformers_prefix_allowed_tokens_fn(tokenizer, local_parser)
            prefix_fns.append(local_prefix_fn)
        
        responses = usePromptBatchWithPrefixFns(prompts, prefix_fns, model, tokenizer)
        
        result = []
        for sentAndNes, response in zip(batch, responses):
            compound = {
                "sentence": sentAndNes[0],
                "nes": sentAndNes[1],
                "raw_response": response,
                "triples": parseResponse(response)
            }
            result.append(compound)

        with open(args.outputfile_name, file_mode) as f:
            for compound in result:
                f.write(json.dumps(compound) + "\n")
        
        file_mode = "a"

        current_absolute_index = min(i + batch_size, total_items)
        print(f"Processed up to index: {current_absolute_index}/{total_items} ({(current_absolute_index/total_items)*100:.2f}%)", flush=True)

def usePromptBatchWithPrefixFns(prompts, prefix_fns, model, tokenizer, max_new_tokens=1024):
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token_id = tokenizer.eos_token_id

    inputs = tokenizer(
        prompts, 
        return_tensors="pt", 
        padding=True, 
        truncation=True
    ).to(model.device)

    def batch_prefix_allowed_tokens_fn(batch_id, input_ids):
        # Retrieve the specific prefix function for this item in the batch
        current_prefix_fn = prefix_fns[batch_id]
        return current_prefix_fn(batch_id, input_ids)

    with torch.no_grad():
        output_tokens = model.generate(
            **inputs,             
            max_new_tokens=max_new_tokens,  
            do_sample=False,      
            pad_token_id=tokenizer.pad_token_id,
            # Pass the batched wrapper function here
            prefix_allowed_tokens_fn=batch_prefix_allowed_tokens_fn 
        )

    
    decoded_outputs = []
    input_length = inputs["input_ids"].shape[1] 
    for i, tokens in enumerate(output_tokens):
        generated_tokens = tokens[input_length:] 
        
        decoded_text = tokenizer.decode(generated_tokens, skip_special_tokens=True).strip()
        decoded_outputs.append(decoded_text)

    return decoded_outputs

def parseResponse(response):
    triples = []

    for match in re.finditer(r"\((.*?)\)", response, re.DOTALL):
        parts = [p.strip() for p in match.group(1).split(",")]

        if len(parts) == 3:
            triples.append({
                "subject": parts[0],
                "predicate": parts[1],
                "object": parts[2]
            })
    return triples

if __name__ == "__main__":
    main()