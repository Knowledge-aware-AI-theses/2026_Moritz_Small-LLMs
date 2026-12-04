from transformers import AutoModelForCausalLM, AutoTokenizer, pipeline
from pydantic import BaseModel
from typing import List
import json
from langchain_experimental.llms import LMFormatEnforcer
import argparse
import os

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

    rank = int(os.environ.get("SLURM_PROCID", 0))
    world_size = int(os.environ.get("SLURM_NTASKS", 1))

    if rank == 0:
        print(f"Running with {world_size} shard(s)")

    print(
        f"[PID {os.getpid()}] "
        f"Rank={rank}, "
        f"World={world_size}, "
        f"CUDA_VISIBLE_DEVICES={os.environ.get('CUDA_VISIBLE_DEVICES')}"
    )

    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForCausalLM.from_pretrained(
        model_name,
        torch_dtype="auto"
    )

    tokens = model.config.max_position_embeddings; 
    #tokens = 512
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
    entity_file_path = "../SampleFromClusters/entities.jsonl"

    #this is not very safe but I go with the flow
    with open(template_file_path, "r") as f:
        templates = json.load(f)

    entities = []
    with open(entity_file_path, "r") as f:
        for line in f:
            line = line.strip()
            if line:
                entities.append(json.loads(line))

    #file_path = "responses.jsonl"

    jobs = []

    for row in entities:
        for entity in row["samples"]:
            for t in templates:
                prompt = t["Prefix"] + entity + t["Suffix"]
                jobs.append({
                    "prompt": prompt,
                    "promptTemplate": t["Tag"],
                    "entity": entity,
                    "category": row["category_name"],
                })
    
    jobs = jobs[rank::world_size]

    print(f"[Rank {rank}] Processing {len(jobs)} jobs")

    BATCH_SIZE = 4
    file_path = f"responses_rank{rank}.jsonl"
    with open(file_path, "a") as f:
        for i in range(0, len(jobs), BATCH_SIZE):
            batch = jobs[i:i+BATCH_SIZE]
            prompts = [job["prompt"] for job in batch]

            #responses = lm_format_enforcer.invoke(prompts)
            responses = lm_format_enforcer.batch(prompts)

            for job, response in zip(batch, responses):
                entry = {
                    "promptTemplate": job["promptTemplate"],
                    "entity": job["entity"],
                    "category": job["category"],
                    "response": response,
                    "model": model_name
                }

                f.write(json.dumps(entry) + "\n")

            f.flush()


if __name__ == "__main__":
    main()

