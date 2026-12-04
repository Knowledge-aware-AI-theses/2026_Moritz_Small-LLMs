
import argparse
import json
import os
import re
from concurrent.futures import ProcessPoolExecutor
import pandas as pd
import vllm
from vllm import LLM, SamplingParams
from vllm.sampling_params import StructuredOutputsParams

prompt = '''You are an information extraction system.

Your task is to extract relational triples of the form:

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
Return ONLY a list of triples matching this exact structural format:
[
    (subject, predicate, object)
    (subject, predicate, object)
]'''

tripleRegex = (
    r"\[\s*"
    r"(\(\s*[^,\[\]\(\)]+\s*,\s*[^,\[\]\(\)]+\s*,\s*[^,\[\]\(\)]+\s*\)"
    r"(\s*,\s*)?)*"
    r"\s*\]?"
)


def build_prompt(tuple_data):
    sentence, candidates, query_entity, depth = tuple_data
    user_content = prompt.format(Candidates=candidates, Sentence=sentence)
    return [{"role": "user", "content": user_content}]


def parse_response(response: str) -> list[dict]:
    triples = []
    for match in re.finditer(r"\((.*?)\)", response, re.DOTALL):
        parts = [p.strip() for p in match.group(1).split(",")]
        if len(parts) == 3:
            triples.append(
                {"subject": parts[0], "predicate": parts[1], "object": parts[2]}
            )
    return triples


def main():
    parser = argparse.ArgumentParser(description="Triplification")
    parser.add_argument(
        "--model",
        type=str,
        default="allenai/OLMo-2-0325-32B-Instruct",
        help="HuggingFace model id",
    )
    parser.add_argument(
        "--input_file_path",
        type=str,
        default="input.jsonl",
        help="Path to the JSONL input file",
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        default="tripleOutput",
        help="Directory to save the output JSONL file",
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
        "--start_index",
        type=int,
        default=0,
        help="Resume from this flat-mapping index",
    )
    parser.add_argument(
        "--max_new_tokens",
        type=int,
        default=1024,
        help="Maximum tokens to generate per item",
    )
    parser.add_argument(
        "--tensor_parallel_size",
        type=int,
        default=2,  # matches --gres=gpu:2 in the SLURM script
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

    flat_mapping: list[tuple[str, list]] = []
    seen_sentences: set[str] = set()

    for _, row in data.iterrows():
        for idx, sent in enumerate(row["sentences"]):
            if sent in seen_sentences:
                continue
            seen_sentences.add(sent)
            nes = [
                child["child"]
                for child in row["child_contexts"]
                if child["idx"] == idx
            ]
            flat_mapping.append((sent, nes, row["query_entity"], row["depth"]))

    total_items = len(flat_mapping)
    print(f"Total items: {total_items}")

    if args.start_index > 0:
        print(f"Resuming from index {args.start_index}/{total_items}")
        flat_mapping = flat_mapping[args.start_index :]
        file_mode = "a"
    else:
        file_mode = "w"

    sampling_params = SamplingParams(
        temperature=0,
        max_tokens=args.max_new_tokens,
        structured_outputs=StructuredOutputsParams(regex=tripleRegex),
    )

    os.makedirs(args.output_dir, exist_ok=True)
    output_path = os.path.join(args.output_dir, args.outputfile_name)

    llm = LLM(
        model=args.model,
        tensor_parallel_size=args.tensor_parallel_size,
        dtype="bfloat16",
        gpu_memory_utilization=0.90,
        max_num_seqs=256,        # continuous batching concurrency
        trust_remote_code=True,  # required for OLMo
    )

    batch_size = args.batch_size

    with open(output_path, file_mode) as out_f:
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

                for (sentence, nes, query_entity, depth), out in zip(batch, outputs):
                    raw = out.outputs[0].text.strip()
                    compound = {
                        "query_entity": query_entity,
                        "depth": depth,
                        "sentence": sentence,
                        "nes": nes,
                        "raw_response": raw,
                        "triples": parse_response(raw),
                    }
                    out_f.write(json.dumps(compound) + "\n")

                out_f.flush()  

                processed = args.start_index + batch_start + len(batch)
                pct = processed / total_items * 100
                print(
                    f"Processed {processed}/{total_items} ({pct:.1f}%)",
                    flush=True,
                )


if __name__ == "__main__":
    main()
    print("Triplification completed successfully.", flush=True)
