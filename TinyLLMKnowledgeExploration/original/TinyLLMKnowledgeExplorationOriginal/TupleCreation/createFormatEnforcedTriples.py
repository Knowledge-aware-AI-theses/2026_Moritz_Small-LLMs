from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig, LogitsProcessor
import torch
import json
from collections import defaultdict
import argparse
import re
import os
import pandas as pd
from pydantic import BaseModel
from typing import List
from lmformatenforcer import JsonSchemaParser
from lmformatenforcer.integrations.transformers import build_transformers_prefix_allowed_tokens_fn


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

    class Fact(BaseModel):
        Subject: str
        Predicate: str
        Object: str #capitalized so that Object is not confused with object

    class Output(BaseModel):
        facts: List[Fact]

    schema = Output.model_json_schema()

    prefix_fn = None
    parser = JsonSchemaParser(schema)
    prefix_fn = build_transformers_prefix_allowed_tokens_fn(
        tokenizer,
        parser
    )

    batch_size = args.batch_size
    entityToSentences = defaultdict(set) #mapping from entity name to a list of sentences wrt that entity
    for index, row in data.iterrows():
        facts_text = row["facts"]
        parts = re.split(r'\s*\d+\.\s*', facts_text)
        sentences = [p.strip() for p in parts if p.strip()]
        entityToSentences[row["query_entity"]].update(sentences)
    
    #we used the dict for decuplication
    #actually we do this in the pipeline, but the first entity is typically not deduplicated
    #also we try to avoid logic errors

    flatMapping = []
    for entity, sentences in entityToSentences.items():
        for sentence in sentences:
            flatMapping.append((entity, sentence))
    
    sentenceToTriples = defaultdict(list)
    for i in range(0, len(flatMapping), batch_size):
        batch = flatMapping[i:i+batch_size]
        #prompts = [f'''Given a sentence, create a triples of the form (subject, predicate object) were the subject is "{entity}". This is the sentence: "{sentence}" Triples:''' for entity, sentence in batch]
        prompts = [
            f"""
            Extract all factual triples from the sentence.

            Return ONLY valid JSON.

            The output must follow this structure:

            {{
            "facts": [
                {{
                "Subject": "...",
                "Predicate": "...",
                "Object": "..."
                }}
            ]
            }}

            The subject should always be "{entity}".

            Sentence:
            "{sentence}"
            """
            for entity, sentence in batch
        ]
        triples = usePromptBatch(prompts, model, tokenizer, prefix_fn=prefix_fn)
        for (entity, sentence), triple_str in zip(batch, triples):
            try:
                parsed_json = json.loads(triple_str)
                facts_list = parsed_json.get("facts", [])
                sentenceToTriples[sentence].extend(facts_list)
            except Exception as e:
                print(f"Failed to parse JSON for sentence: {sentence}. Error: {e}")
                sentenceToTriples[sentence].append({"Subject": entity, "Predicate": "Error", "Object": "Failed to parse"})
   
    #write back the results

    final_output = []

    for entity, sentences in entityToSentences.items():
        entity_record = {
            "entity": entity,
            "sentences": []
        }
        
        for sentence in sentences:
            entity_record["sentences"].append({
                "sentence": sentence,
                "triples": sentenceToTriples[sentence]
            })
            
        final_output.append(entity_record)

    with open(args.outputfile_name, "w") as f:
        for record in final_output:
            f.write(json.dumps(record) + "\n")


        


def usePromptBatch(prompts, model, tokenizer, prefix_fn, max_new_tokens=128):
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
            pad_token_id=tokenizer.pad_token_id,
            prefix_allowed_tokens_fn=prefix_fn,
            use_cache=True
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