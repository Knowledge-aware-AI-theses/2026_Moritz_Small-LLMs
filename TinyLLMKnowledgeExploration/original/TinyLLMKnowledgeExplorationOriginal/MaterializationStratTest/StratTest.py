from transformers import AutoModelForCausalLM, AutoTokenizer
from pydantic import BaseModel
from typing import List
from lmformatenforcer import JsonSchemaParser
from lmformatenforcer.integrations.transformers import build_transformers_prefix_allowed_tokens_fn
import json

tokenizer = AutoTokenizer.from_pretrained("allenai/OLMo-2-0425-1B-Instruct", force_download=True, use_fast=False)
model = AutoModelForCausalLM.from_pretrained(
    "allenai/OLMo-2-0425-1B-Instruct",
    device_map="auto",
    do_sample=False,
)

class Fact(BaseModel):
    number: int
    text: str

class Output(BaseModel):
    facts: List[Fact]

def run(prompt, required_json_schema=None):

    inputs = tokenizer(
        prompt,
        return_tensors='pt',
        add_special_tokens=False
    ).to(model.device)

    prefix_fn = None
    if required_json_schema:
        parser = JsonSchemaParser(required_json_schema)
        prefix_fn = build_transformers_prefix_allowed_tokens_fn(
            tokenizer,
            parser
        )

    output = model.generate(
        **inputs,
        max_new_tokens=model.config.max_position_embeddings,
        do_sample=False,          
        num_beams=1,
        prefix_allowed_tokens_fn=prefix_fn,
        return_dict_in_generate=True,
    )

    sequence = output.sequences[0]

    # remove prompt
    generated = sequence[inputs["input_ids"].shape[-1]:]
    text = tokenizer.decode(generated, skip_special_tokens=True)

    return text

prompts = [
    ('''Please generate facts in the form of a list of simple sentences about the entity Paris.''', None),
    ('''Please generate facts in the form of a list of simple sentences about the entity Paris.''', Output.model_json_schema()),
    ('''Please generate facts in the form of short sentences about Egypt. Mark every entity or concept with [[name]]. For example: [[Paris]] is a [[city]].''', None),
    ('''Please generate facts in the form of short sentences about Egypt. Mark every entity or concept with [[name]]. For example: [[Paris]] is a [[city]].''', Output.model_json_schema()),
    ('''Please generate facts in the form of short sentences about Egypt. Mark every entity or concept with _name. For example: _Paris is a _city.''', None),
    ('''Please generate facts in the form of short sentences about Egypt. Mark every entity or concept with _name. For example: _Paris is a _city.''', Output.model_json_schema()),
    ('''Please generate a JSON file containing facts about Paris.''', None),
    ('''Please generate a JSON file about Paris.''', None),
    ('''Please generate a wiki entry about Paris.''', None),
    ('''Please generate a YAML file about Paris.''', None),
    ('''Please generate a YAML file containing facts about Paris.''', None),
    ('''Generate a JSON schema for the concept "city".''', None),
    ('''"type": "object", "properties": { "name": { "type": "string", "description": "The name of the city." }, "population": { "type": "number", "description": "The population of the city." }, "geography": { "type": "object", "properties": { "latitude": { "type": "number", "description": "The latitude of the city." }, "longitude": { "type": "number", "description": "The longitude of the city." }, "altitude": { "type": "number", "description": "The height above sea level in meters." } } }, "transportation": { "type": "object", "properties": { "metro_area": { "type": "number", "description": "The metro area size (e.g., city, county, etc.)" }, "railway_network": { "type": "string", "description": "The name of the railway network (e.g., 'Amtrak', 'HSR', etc.)" }, "airports": { "type": "array", "items": { "type": "string", "description": "A list of airports in the city." } } } } } } Use this schema to describe Paris.
    ''', None)
]

def main():
    results = []
    for prompt, schema in prompts:
        result = run(prompt, required_json_schema=schema)
        results.append({
            "prompt": prompt,
            "schema": schema,
            "response": result
        })

    with open("FirstStratTest.jsonl", "w") as f:
        for entry in results:
            f.write(json.dumps(entry) + "\n")

if __name__ == "__main__":
    main()