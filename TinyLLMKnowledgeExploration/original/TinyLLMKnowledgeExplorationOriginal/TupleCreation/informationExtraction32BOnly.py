
#Here we will try to do "basic" information extraction
#We will use spacy for getting NEs and noun phrases
#Then we will use a 1B model for reference resolution
#After that we will take a 32B model for the triple extraction itself.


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
import spacy


def main():

    parser = argparse.ArgumentParser(description="Triplification")
    parser.add_argument("--model", type=str, default="allenai/OLMo-2-0325-32B-Instruct", help="Model for query generation and relatedness checks")
    parser.add_argument("--input_file_path", type=str, default="input.txt", help="Path to the input file containing sentences to be triplified")
    parser.add_argument("--outputfile_name", type=str, default="extractedTriples.jsonl", help="Name of the output file where the generated triples will be saved")
    parser.add_argument("--batch_size", type=int, default=4, help="(Max) batch size for processing sentences")
    args = parser.parse_args()

    nlp = spacy.load("en_core_web_trf")

    model_name = args.model

    tokenizer = AutoTokenizer.from_pretrained(model_name, use_fast=False) # use_fast=False because the fast tokenizer is sometimes weird
    tokenizer.padding_side = "left"
    tokenizer.pad_token = tokenizer.eos_token

    model = AutoModelForCausalLM.from_pretrained(
        model_name,
        device_map="auto",
        do_sample=False,
    )

    df = pd.read_json(args.input_file_path, lines=True) #note: this is a jsonl

    class Triple(BaseModel):
        Subject: str
        Predicate: str
        Object: str #capitalized so that Object is not confused with object

    class Output(BaseModel):
        rewritten: str
        triples: List[Triple]

    schema = Output.model_json_schema()

    prefix_fn = None
    schemaParser = JsonSchemaParser(schema)
    prefix_fn = build_transformers_prefix_allowed_tokens_fn(
        tokenizer,
        schemaParser
    )

    batch_size = args.batch_size

    df = df.drop_duplicates(subset=["query_entity"], keep="first")

    flat_df = df[["query_entity", "sentences"]].explode("sentences")

    flatMapping = list(flat_df[["query_entity", "sentences"]].itertuples(index=False, name=None))
    flatMapping = [{"entity": entity, "sentence": sentence} for entity, sentence in flatMapping]
    
    #actually: I don't enqueue anything here. Therefore I also don't need to filter anything
    #however: if this works and I integrate it into the real pipeline, then I might need to filter stuff
    #EXCLUDED = {
    #    "DATE",
    #    "TIME",
    #    "CARDINAL",
    #    "ORDINAL",
    #    "MONEY",
    #    "PERCENT",
    #    "QUANTITY"
    #}
   
    for record in flatMapping:
        doc = nlp(record["sentence"])
        nesFound = {record["entity"]}  # always seed with the topic entity
        for ent in doc.ents:
            nesFound.add(ent.text)
        for chunk in doc.noun_chunks:
            # Add meaningful noun chunks (not just stopwords)
            if len(chunk.text.split()) > 1 or chunk.root.pos_ == "NOUN":
                nesFound.add(chunk.text)
        record["candidates"] = list(nesFound)

    for i in range(0, len(flatMapping), batch_size):
        batch = flatMapping[i:i+batch_size]
        prompts = [
            f"""
            You have two tasks. 
            Task 1: Rewrite the sentence by replacing any pronouns or vague references with the topic "{record["entity"]}" where appropriate. If nothing needs changing, return the sentence as-is.
            Task 2: Extract (subject, predicate, object) triples from the rewritten sentence.
            Follow these steps: 
            1. Identify named entities in the sentence.
            2. Use the provided candidates as the pool of possible subjects and objects.
            3. Extract relations between the identified subjects and objects to form triples.
            4. Always split conjunctions into separate triples.
            5. Return only the rewritten sentence and the final triples. 
            6.1 Don't be to wordy. 
            6.2 Don't correct the triples. Don't correct the sentence. Don't explain your answer. 

            Return ONLY valid JSON.

            The output must follow this structure:

            {{
            "rewritten": "...",
            "triples": [
                {{
                "Subject": "...",
                "Predicate": "...",
                "Object": "..."
                }}
            ]
            }}

            Topic: "{record["entity"]}" 
            Sentence: "{record["sentence"]}" 
            Candidates: "{', '.join(record["candidates"])}"
            Triples:
            """
            for record in batch
        ]
        triples = usePromptBatch(prompts, model, tokenizer, prefix_fn=prefix_fn)

        for record, triple_str in zip(batch, triples):
            try:
                parsed_json = json.loads(triple_str)
                rewritten_sentence = parsed_json.get("rewritten", record["sentence"]) # default to original sentence if "rewritten" is not present
                record["rewritten_sentence"] = rewritten_sentence
                facts_list = parsed_json.get("triples", [])
                record["triples"] = facts_list
            except Exception as e:
                print(f"Failed to parse JSON for sentence: {record['sentence']}. Error: {e}")
                record["rewritten_sentence"] = record["sentence"]
                record["triples"] = []

    
    #write back the results
    with open(args.outputfile_name, "w") as f:
        for record in flatMapping:
            f.write(json.dumps(record) + "\n")

def usePromptBatch(prompts, model, tokenizer, prefix_fn=None, max_new_tokens=512):
    inputs = tokenizer(
        prompts, 
        return_tensors="pt", 
        padding=True, 
        truncation=True
    ).to(model.device)

    # Base generation arguments
    gen_kwargs = {
        "max_new_tokens": max_new_tokens,
        "do_sample": False,
        "pad_token_id": tokenizer.pad_token_id,
        "use_cache": True
    }

    # Only inject the prefix function if it is actually provided
    if prefix_fn is not None:
        gen_kwargs["prefix_allowed_tokens_fn"] = prefix_fn

    with torch.no_grad():
        output_tokens = model.generate(
            **inputs,
            **gen_kwargs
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