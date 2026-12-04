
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
    parser.add_argument("--reference_resolution_model", type=str, default="allenai/OLMo-2-0425-1B-Instruct", help="Model for reference resolution")
    parser.add_argument("--triple_model", type=str, default="allenai/OLMo-2-0325-32B-Instruct", help="Model for query generation and relatedness checks")
    parser.add_argument("--input_file_path", type=str, default="input.txt", help="Path to the input file containing sentences to be triplified")
    parser.add_argument("--outputfile_name", type=str, default="extractedTriples.jsonl", help="Name of the output file where the generated triples will be saved")
    parser.add_argument("--ref_res_batch_size", type=int, default=12, help="(Max) batch size for processing sentences")
    parser.add_argument("--inf_ex_batch_size", type=int, default=6, help="(Max) batch size for processing sentences")
    args = parser.parse_args()

    nlp = spacy.load("en_core_web_trf")

    reference_resolution_model_name = args.reference_resolution_model

    reference_resolution_model_tokenizer = AutoTokenizer.from_pretrained(reference_resolution_model_name, use_fast=False) # use_fast=False because the fast tokenizer is sometimes weird
    reference_resolution_model_tokenizer.padding_side = "left"
    reference_resolution_model_tokenizer.pad_token = reference_resolution_model_tokenizer.eos_token

    reference_resolution_model = AutoModelForCausalLM.from_pretrained(
        reference_resolution_model_name,
        device_map="auto",
        do_sample=False,
    )

    triple_model_name = args.triple_model

    triple_model_tokenizer = AutoTokenizer.from_pretrained(triple_model_name, use_fast=False) # use_fast=False because the fast tokenizer is sometimes weird
    triple_model_tokenizer.padding_side = "left"
    triple_model_tokenizer.pad_token = triple_model_tokenizer.eos_token

    triple_model = AutoModelForCausalLM.from_pretrained(
        triple_model_name,
        device_map="auto",
        do_sample=False,
    )

    df = pd.read_json(args.input_file_path, lines=True) #note: this is a jsonl
    #note here we need to extract the topics (query entities) and sentences
    #then we will first create a mapping sentences to resolved sentences
    #then we will create a mapping from sentences to triples

    class Triple(BaseModel):
        Subject: str
        Predicate: str
        Object: str #capitalized so that Object is not confused with object

    class Output(BaseModel):
        triples: List[Triple]

    schema = Output.model_json_schema()

    prefix_fn = None
    parser = JsonSchemaParser(schema)
    prefix_fn = build_transformers_prefix_allowed_tokens_fn(
        triple_model_tokenizer,
        parser
    )

    ref_res_batch_size = args.ref_res_batch_size
    inf_ex_batch_size = args.inf_ex_batch_size
    entityToSentences = defaultdict(list)

    df = df.drop_duplicates(subset=["query_entity"], keep="first")

    flat_df = df[["query_entity", "sentences"]].explode("sentences")

    flatMapping = list(flat_df[["query_entity", "sentences"]].itertuples(index=False, name=None))
    
    resolvedSentences = []
    for i in range(0, len(flatMapping), ref_res_batch_size):
        batch = flatMapping[i:i+ref_res_batch_size]
        #prompts = [f'''Given a sentence, create a triples of the form (subject, predicate object) were the subject is "{entity}". This is the sentence: "{sentence}" Triples:''' for entity, sentence in batch]
        prompts = [
            f"""
            You are given a sentence and a topic. 
            Your task is to identify references and pronouns and substitute them with the topic of the sentence if they are likely to reference the topic. 
            If there is nothing to be changed, then just return the original sentence.
            Don't give explanations. 
            Topic {entity} 
            Sentence: "{sentence}"

            Possibly edited Sentence:
            """
            for entity, sentence in batch
        ]
        modifiedSentences = usePromptBatch(prompts, reference_resolution_model, reference_resolution_model_tokenizer)
        for (entity, sentence), modifiedSentence in zip(batch, modifiedSentences):
            #resolvedSentences.append((entity, sentence, modifiedSentence))
            resolvedSentences.append(
                {
                    "entity": entity,
                    "sentence": sentence,
                    "modifiedSentence": modifiedSentence,
                    "candidates": [] #we will fill this in later, but we need it for the triple extraction prompt
                }
            )

    EXCLUDED = {
        "DATE",
        "TIME",
        "CARDINAL",
        "ORDINAL",
        "MONEY",
        "PERCENT",
        "QUANTITY"
    }
   
    for record in resolvedSentences:
        doc = nlp(record["modifiedSentence"])
        nesFound = set()
        for ent in doc.ents:
            if ent.label_ in EXCLUDED:
                continue

            replacement = ent.text

            for chunk in doc.noun_chunks:
                if chunk.start <= ent.start and ent.end <= chunk.end:
                    replacement = chunk.text
                    break

            nesFound.add(replacement)
        record["candidates"] = list(nesFound)

    for i in range(0, len(resolvedSentences), inf_ex_batch_size):
        batch = resolvedSentences[i:i+inf_ex_batch_size]
        prompts = [
            f"""
            Given a topic, a sentence and a list of candidate named entities, it is you task to extract (subject, predicate, object) triples from the sentence. Follow these steps: 
            1. Identify named entities in the sentence. 
            2. Resolve pronouns and referring noun phrases to their antecedents. 
            3. Extract factual (subject, predicate, object) triples using the resolved entities. 
            3.1 You may split up complex objects into multiple triples with one object each, e.g. if the sentence has subclauses or conjunctions. 
            4. Return only the final triples. 
            4.1 Don't be to wordy. 
            4.2 Don't correct the triples. Don't correct the sentence. Don't explain your answer. 

            Return ONLY valid JSON.

            The output must follow this structure:

            {{
            "triples": [
                {{
                "Subject": "...",
                "Predicate": "...",
                "Object": "..."
                }}
            ]
            }}

            Topic: "{record["entity"]}" 
            Sentence: "{record["modifiedSentence"]}" 
            Candidates: "{', '.join(record["candidates"])}"
            Triples:
            """
            for record in batch
        ]
        triples = usePromptBatch(prompts, triple_model, triple_model_tokenizer, prefix_fn=prefix_fn)

        for record, triple_str in zip(batch, triples):
            try:
                parsed_json = json.loads(triple_str)
                facts_list = parsed_json.get("triples", [])
                record["triples"] = facts_list
            except Exception as e:
                print(f"Failed to parse JSON for sentence: {record["sentence"]}. Error: {e}")

    
    #write back the results
    with open(args.outputfile_name, "w") as f:
        for record in resolvedSentences:
            f.write(json.dumps(record) + "\n")

def usePromptBatch(prompts, model, tokenizer, prefix_fn=None, max_new_tokens=128):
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