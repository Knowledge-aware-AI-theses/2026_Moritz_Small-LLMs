from transformers import AutoModelForCausalLM, AutoTokenizer, pipeline
from pydantic import BaseModel
from typing import List
import json
from langchain_experimental.llms import LMFormatEnforcer
import argparse

class Triplet(BaseModel):
    subject: str
    predicate: str
    object: str

class TripletList(BaseModel):
    triples: List[Triplet]

def main():
    parser = argparse.ArgumentParser(description="Run prompt test pipeline")
    parser.add_argument("--model", "-m",
                        default="allenai/OLMo-2-0425-1B-Instruct",
                        help="HuggingFace model name")
    args = parser.parse_args()

    model_name = args.model #"allenai/OLMo-2-0425-1B-Instruct"

    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForCausalLM.from_pretrained(
        model_name,
        device_map="auto",
        do_sample=False,
    )

    tokens = model.config.max_position_embeddings; 
    #should this be max_new_tokens - input_length or something?

    #Note: temperature is not a valid parameter, but do_sample is.
    #Also it must be set in the pipeline, not the model
    #When using a model without a pipeline, then it is deterministic by default. Atleast as it seems
    pipe = pipeline("text-generation", model=model, tokenizer=tokenizer, max_length=tokens, do_sample=False, temperature=0.0 ,return_full_text=False)

    lm_format_enforcer = LMFormatEnforcer(
        json_schema=TripletList.model_json_schema(),  
        pipeline=pipe                       
    )

    template_file_path = "promptTemplate.json"
    entity_file_path = "Entities.json"

    #this is not very safe but I go with the flow
    with open(template_file_path, "r") as f:
        templates = json.load(f)

    with open(entity_file_path, "r") as f:
        entities = json.load(f)

    file_path = "prompts.jsonl"

    with open(file_path, "a") as f:  # append mode
        for category in entities:
            for popularity in entities[category]:
                for entity in entities[category][popularity]:
                    for t in templates:
                        p = t["Prefix"] + entity + t["Suffix"]
                        response = lm_format_enforcer.invoke(p)

                        entry = {
                            "promptTemplate": t["Tag"],
                            "entity": entity,
                            "category": category,
                            "popularity": popularity,
                            "response": response,
                            "model": model_name
                        }

                        f.write(json.dumps(entry) + "\n")   # write immediately
                        f.flush() 

if __name__ == "__main__":
    main()

