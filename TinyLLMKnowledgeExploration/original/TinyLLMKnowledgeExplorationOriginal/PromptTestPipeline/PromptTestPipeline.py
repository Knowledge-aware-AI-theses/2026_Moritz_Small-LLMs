from transformers import AutoModelForCausalLM, AutoTokenizer
import torch
import json
import argparse

def main():
    parser = argparse.ArgumentParser(description="Run prompt test pipeline")
    parser.add_argument("--model", "-m",
                        default="allenai/OLMo-2-0425-1B-Instruct",
                        help="HuggingFace model name")
    parser.add_argument("--tokens", "-t",
                        type=int,
                        default=200,
                        help="max number of new tokens to generate")
    args = parser.parse_args()

    print(f"Passed args: {args}")  # print parsed arguments

    model_name = args.model
    tokens = args.tokens

    # file paths (unchanged)
    template_file_path = "promptTemplate.json"
    entity_file_path = "Entities.json"
    file_path = "prompts.json"

    # load model & tokenizer
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForCausalLM.from_pretrained(model_name, device_map="auto")

    # load templates & entities
    with open(template_file_path, "r") as f:
        templates = json.load(f)

    with open(entity_file_path, "r") as f:
        entities = json.load(f)

    with open(file_path, "a") as f:  # append mode
        for category in entities:
            for popularity in entities[category]:
                for entity in entities[category][popularity]:
                    for t in templates:
                        p = t["Prefix"] + entity + t["Suffix"]
                        inputs = tokenizer(p, return_tensors="pt").to(model.device)
                        with torch.no_grad():
                            outputs = model.generate(**inputs, max_new_tokens=tokens)
                        response = tokenizer.decode(outputs[0], skip_special_tokens=True)

                        entry = {
                            "promptTemplate": t["Tag"],
                            "entity": entity,
                            "category": category,
                            "popularity": popularity,
                            "response": response,
                            "model": model_name
                        }

                        f.write(json.dumps(entry) + "\n")
                        f.flush()

if __name__ == "__main__":
    main()
