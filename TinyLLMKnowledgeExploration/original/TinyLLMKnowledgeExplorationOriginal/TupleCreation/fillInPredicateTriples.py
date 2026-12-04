from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig, LogitsProcessor
import torch
import json
from collections import defaultdict
import argparse
import re
import os
import pandas as pd
from pydantic import BaseModel
from typing import List, Tuple, Set


#the major issue is that I don't store the source sentence when detecting NEs
#however this can be reconstructed
#(this is just an experiment)
#However: I should really adapt what I store in the "main"-pipeline, so that I don't
#need to reconstruct data later on. 

def main():

    parser = argparse.ArgumentParser(description="Triplification")
    parser.add_argument("--model", type=str, default="allenai/OLMo-2-0325-32B-Instruct", help="Model for query generation and relatedness checks")
    parser.add_argument("--input_file_path", type=str, default="input.txt", help="Path to the input file containing sentences to be triplified")
    parser.add_argument("--outputfile_name", type=str, default="triplifiedFacts.jsonl", help="Name of the output file where the generated triples will be saved")
    parser.add_argument("--batch_size", type=int, default=8, help="(Max) batch size for processing sentences")
    args = parser.parse_args()

    modelName = args.model

    tokenizer = AutoTokenizer.from_pretrained(modelName, use_fast=False) # use_fast=False because the fast tokenizer is sometimes weird
    tokenizer.padding_side = "left"
    tokenizer.pad_token = tokenizer.eos_token

    model = AutoModelForCausalLM.from_pretrained(
        modelName,
        device_map="auto",
        do_sample=False,
    )

    data = pd.read_json(args.input_file_path, lines=True) #note: this is a jsonl

    batch_size = args.batch_size

    entityToSentences = []

    data["sentences"] = None

    for index, row in data.iterrows():
        facts_text = row["facts"]
        parts = re.split(r'\s*\d+\.\s*', facts_text)
        sentences = [p.strip() for p in parts if p.strip()]
        data.at[index, "sentences"] = sentences

    for index, row in data.iterrows():
        for child in row["children"]:
            for sentence in row["sentences"]:
                if child == "Entities:":
                    continue

                pattern = rf"\b{re.escape(child)}\b" #we are useing boundaries to only get exact matches. 

                if re.search(pattern, sentence):
                    entityToSentences.append(
                        (row["query_entity"], child, sentence)
                    )
    
    final_output = []
    for i in range(0, len(entityToSentences), batch_size):
        batch = entityToSentences[i:i+batch_size]
        prompts = [
            f"""
            Given the entities "{someTuple[0]}" and "{someTuple[1]}": which knowledge-graph style predicate that can be extracted from the following sentence connects those entities? 
            Sentence: "{someTuple[2]}" 
            Your answer should only contain the predicate. 
            
            Predicate: """
            for someTuple in batch
        ]
        predicates = usePromptBatch(prompts, model, tokenizer)
        for someTuple, pred_str in zip(batch, predicates):
            entity_record = {
                "subject": someTuple[0],
                "predicate": pred_str,
                "object": someTuple[1],
                "source_sentence": someTuple[2]
            }
            final_output.append(entity_record)
   
    #write back the results
    with open(args.outputfile_name, "w") as f:
        for record in final_output:
            f.write(json.dumps(record) + "\n")


def usePromptBatch(prompts, model, tokenizer, max_new_tokens=128):
    inputs = tokenizer(
        prompts, 
        return_tensors="pt", 
        padding=True, 
        truncation=True
    ).to(model.device)

    with torch.no_grad():
        output_tokens = model.generate(
            **inputs,             
            max_new_tokens=max_new_tokens,  
            do_sample=False,      
            pad_token_id=tokenizer.pad_token_id
        )

        prompt_length = inputs["input_ids"].shape[1]

    decoded_outputs = [
        tokenizer.decode(
            tokens[prompt_length:],
            skip_special_tokens=True
        ).strip()
        for tokens in output_tokens
    ]

    return decoded_outputs

if __name__ == "__main__":
    main()