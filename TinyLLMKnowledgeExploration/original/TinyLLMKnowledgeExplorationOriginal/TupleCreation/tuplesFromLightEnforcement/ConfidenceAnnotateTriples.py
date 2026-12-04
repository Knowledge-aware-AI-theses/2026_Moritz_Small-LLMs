
import argparse
import json
import os
import re
from concurrent.futures import ProcessPoolExecutor
import pandas as pd
import vllm
from vllm import LLM, SamplingParams
from vllm.sampling_params import StructuredOutputsParams

prompt = '''You are an AI assistant that evaluates its confident it is about a the correctness of a factual claim in the form of a triple.
For further context the source sentence of the triple is provided.

Your task is to output a confidence score between 0.0 and 1.0 indicating how correct the given triple is.
- Use 1.0 you are absolutely sure about the triple being correct.
- Use 0.0 if you are totally unsure wether the given triple is correct.
- Use a decimal (e.g., 0.5) if you have a notion wether it could or could not be correct.

### Task Evaluation

Sentence:
{Sentence}

Triple:
{Triple}

Output:'''

confidence_regex = r'^confidence_score = "(0(\.\d+)?|1(\.0+)?|\.\d+)"$'

def build_prompt(tuple_data):
    # Unpack the specific triple instead of candidates
    sentence, triple_str, query_entity, depth = tuple_data
    user_content = prompt.format(Triple=triple_str, Sentence=sentence)
    return [{"role": "user", "content": user_content}]

def parse_confidence(response: str) -> float:
    # Extracts the numeric value inside the quotes
    match = re.search(r'confidence_score = "([^"]+)"', response)
    if match:
        try:
            return float(match.group(1))
        except ValueError:
            return -1.0
    return -1.0


def main():
    parser = argparse.ArgumentParser(description="Triplification")
    parser.add_argument(
        "--model",
        type=str,
        default="allenai/OLMo-2-0425-1B-Instruct",
        help="HuggingFace model id",
    )
    parser.add_argument(
        "--input_file_path",
        type=str,
        default="input.jsonl",
        help="Path to the JSONL input file",
    )
    parser.add_argument(
        "--outputfile_name",
        type=str,
        default="triplifiedFacts.jsonl",
        help="Output JSONL file",
    )
    parser.add_argument(
        "--batch_size",
        type=int,
        default=128,  
        help="Number of prompts submitted to vLLM at once",
    )
    parser.add_argument(
        "--tensor_parallel_size",
        type=int,
        default=1,  
        help="Number of GPUs for tensor parallelism",
    )
    parser.add_argument(
        "--num_cpu_workers",
        type=int,
        default=4,  # matches --cpus-per-task=4
        help="Worker processes for CPU-side prompt building",
    )
    args = parser.parse_args()

    data = pd.read_json(args.input_file_path, lines=True)

    flat_mapping: list[tuple[str, str, str, int]] = []

    seen_triples = set()

    for _, row in data.iterrows():
        sentence = row["sentence"]
        query_entity = row["query_entity"]
        depth = row["depth"]
        
        for triple_obj in row["triples"]:
            triple_str = f"({triple_obj['subject']}, {triple_obj['predicate']}, {triple_obj['object']})"
            
            if triple_str in seen_triples:
                continue
            seen_triples.add(triple_str)
            
            flat_mapping.append((sentence, triple_str, query_entity, depth))

    total_items = len(flat_mapping)
    print(f"Total items to evaluate: {total_items}")

    file_mode = "w"

    sampling_params = SamplingParams(
        temperature=0,
        max_tokens=32, # Lower max_new_tokens since regex forces a tiny 1-line response
        structured_outputs=StructuredOutputsParams(regex=confidence_regex),
    )

    llm = LLM(
        model=args.model,
        tensor_parallel_size=args.tensor_parallel_size,
        dtype="bfloat16",
        gpu_memory_utilization=0.90,
        max_num_seqs=256,        # continuous batching concurrency
        trust_remote_code=True,  # required for OLMo
    )

    batch_size = args.batch_size

    with open(args.outputfile_name, file_mode) as out_f:
        with ProcessPoolExecutor(max_workers=args.num_cpu_workers) as executor:
            for batch_start in range(0, len(flat_mapping), batch_size):
                batch = flat_mapping[batch_start : batch_start + batch_size]

                message_batches = list(executor.map(build_prompt, batch))

                templated_prompts = [
                    llm.get_tokenizer().apply_chat_template(
                        msg, 
                        tokenize=False, 
                        add_generation_prompt=True
                    )
                    for msg in message_batches
                ]

                outputs = llm.generate(templated_prompts, sampling_params)

                # Process and save the evaluation scores
                for (sentence, triple_str, query_entity, depth), out in zip(batch, outputs):
                    raw = out.outputs[0].text.strip()
                    score = parse_confidence(raw)
                    
                    compound = {
                        "query_entity": query_entity,
                        "depth": depth,
                        "sentence": sentence,
                        "triple_evaluated": triple_str,
                        "raw_response": raw,
                        "confidence_score": score,
                    }
                    out_f.write(json.dumps(compound) + "\n")

                out_f.flush()  

                processed = batch_start + len(batch)
                pct = processed / total_items * 100
                print(f"Processed {processed}/{total_items} ({pct:.1f}%)", flush=True)


if __name__ == "__main__":
    main()
