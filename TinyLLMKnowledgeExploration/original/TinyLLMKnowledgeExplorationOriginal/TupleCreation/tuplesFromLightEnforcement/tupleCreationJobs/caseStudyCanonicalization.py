import os

os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"

import argparse
import json
import re
from collections import defaultdict

import pandas as pd
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM

DEFAULT_MODEL = "allenai/OLMo-2-0425-1B-Instruct"

DEFAULT_MAX_ITERATIONS = 10

DEFAULT_GENERATION_BATCH_SIZE = 128
DEFAULT_VERIFICATION_BATCH_SIZE = 256

DEFAULT_MAX_NEW_TOKENS = 256

ENTITY_SYNONYM_PROMPT = """Given the entity "{item}", please give me a list of alternative names, aliases, abbreviations, or other ways this entity is commonly referred to.
"""

RELATION_SYNONYM_PROMPT = """Given the predicate "{item}", please give me a list of synonyms.
"""

ENTITY_VERIFICATION_PROMPT = """Decide whether the two entities refer to the same real-world entity.

Entity A: {item_a}
Entity B: {item_b}

Question: Do "{item_a}" and "{item_b}" refer to the same entity, based on your beliefs?
Answer with exactly "yes" or "no".
"""

RELATION_VERIFICATION_PROMPT = """Question: Are "{item_a}" and "{item_b}" synonyms?
Answer with exactly "yes" or "no".
"""

class UnionFind:

    def __init__(self, items):
        self.parent = {item: item for item in items}

    def find(self, x):
        while self.parent[x] != x:
            self.parent[x] = self.parent[self.parent[x]]
            x = self.parent[x]
        return x

    def union(self, a, b):
        root_a = self.find(a)
        root_b = self.find(b)

        if root_a == root_b:
            return False

        self.parent[root_b] = root_a
        return True

    def groups(self):
        result = defaultdict(list)

        for item in self.parent:
            result[self.find(item)].append(item)

        return dict(result)

def load_model(model_name):

    print(f"Loading model: {model_name}")

    tokenizer = AutoTokenizer.from_pretrained(model_name)

    model = AutoModelForCausalLM.from_pretrained(model_name, torch_dtype=torch.bfloat16, device_map="auto",)

    model.eval()

    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token

    return tokenizer, model

def build_generation_prompt(item, item_type):

    if item_type == "entity":
        return ENTITY_SYNONYM_PROMPT.format(item=item)

    if item_type == "relation":
        return RELATION_SYNONYM_PROMPT.format(item=item)

    raise ValueError(f"Unknown item type: {item_type}")


def build_verification_prompt(item_a, item_b, item_type):

    if item_type == "entity":
        return ENTITY_VERIFICATION_PROMPT.format(item_a=item_a, item_b=item_b)

    if item_type == "relation":
        return RELATION_VERIFICATION_PROMPT.format(item_a=item_a, item_b=item_b)

    raise ValueError(f"Unknown item type: {item_type}")

def generate_batch(items, item_type, tokenizer, model, batch_size, max_new_tokens):

    results = {}

    for start in range(0, len(items), batch_size):

        batch_items = items[start:start + batch_size]

        print(
            f"  Generating {item_type}s "
            f"{start + 1}-{start + len(batch_items)} "
            f"/ {len(items)}"
        )

        messages_batch = []

        for item in batch_items:

            prompt = build_generation_prompt(item, item_type)

            messages_batch.append([{"role": "user", "content": prompt,}])

        encoded = tokenizer.apply_chat_template(
            messages_batch,
            add_generation_prompt=True,
            tokenize=True,
            padding=True,
            return_dict=True,
            return_tensors="pt",
        )

        encoded = {key: value.to(model.device) for key, value in encoded.items()}

        input_lengths = encoded["attention_mask"].sum(dim=1)

        with torch.inference_mode():

            output_ids = model.generate(
                **encoded,
                max_new_tokens=max_new_tokens,
                do_sample=False,
                pad_token_id=tokenizer.eos_token_id,
            )

        for i, item in enumerate(batch_items):

            prompt_len = input_lengths[i].item()

            generated_ids = output_ids[i, prompt_len:]

            text = tokenizer.decode(generated_ids, skip_special_tokens=True).strip()

            results[item] = text

        del encoded
        del output_ids

        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    return results

def parse_synonym_list(text):

    synonyms = {}

    for line in text.splitlines():

        line = line.strip()

        if not line:
            continue

        line = re.sub(r"^\s*(?:[-*•]|\d+[.)])\s*", "", line)
        line = line.strip("\"'` ")

        if not line:
            continue

        line = line.rstrip(".,;:").strip()

        if not line:
            continue

        # Ignore likely prose.
        if len(line.split()) > 8:
            continue

        # The surface form is kept exactly as produced by the
        # model. It is used when querying the model later.
        surface_form = line

        # Only the internal representation is case-folded.
        normalized_form = surface_form.casefold()

        if normalized_form not in synonyms:
            synonyms[normalized_form] = surface_form

    return synonyms

def save_synonym_cache(path, entity_synonyms, relation_synonyms):

    output = {
        "entities": {
            item: sorted(synonyms.values())
            for item, synonyms in sorted(entity_synonyms.items())
        },
        "relations": {
            item: sorted(synonyms.values())
            for item, synonyms in sorted(relation_synonyms.items())
        },
    }

    with open(path, "w", encoding="utf-8") as f:
        json.dump(output, f, indent=2, ensure_ascii=False)

def build_synonym_index(synonym_sets):

    inverted = defaultdict(set)

    for item, synonyms in synonym_sets.items():
        for normalized_synonym in synonyms:
            inverted[normalized_synonym].add(item)

    return inverted


def synonym_candidate_edges(synonym_sets, union_find):

    inverted = build_synonym_index(synonym_sets)

    edges = set()

    for normalized_synonym, matching_items in inverted.items():

        if len(matching_items) < 2:
            continue

        matching_items = sorted(matching_items)

        for i in range(len(matching_items)):

            for j in range(i + 1, len(matching_items)):

                a = matching_items[i]
                b = matching_items[j]

                # Do not ask the model to verify pairs that
                # are already in the same cluster.
                if union_find.find(a) == union_find.find(b):
                    continue

                edges.add((a, b))

    return edges

def build_candidate_evidence(candidate_edges, synonym_sets):

    evidence = {}

    for a, b in candidate_edges:

        shared_normalized = (synonym_sets[a].keys() & synonym_sets[b].keys())
        evidence[(a, b)] = sorted(synonym_sets[a][normalized] for normalized in shared_normalized)

    return evidence

def extract_yes_no(text):

    match = re.search(r"\b(yes|no)\b", text, re.IGNORECASE)

    if match is None:
        return False

    return match.group(1).lower() == "yes"

def verify_candidates_batch(candidate_edges, item_type, tokenizer, model, batch_size):

    candidate_edges = sorted(candidate_edges)

    decisions = {}

    for start in range(0, len(candidate_edges), batch_size):

        batch_edges = candidate_edges[start:start + batch_size]

        print(
            f"  Verifying {item_type} candidates "
            f"{start + 1}-{start + len(batch_edges)} "
            f"/ {len(candidate_edges)}"
        )

        messages_batch = []

        for item_a, item_b in batch_edges:

            prompt = build_verification_prompt(
                item_a,
                item_b,
                item_type,
            )

            messages_batch.append([
                {
                    "role": "user",
                    "content": prompt,
                }
            ])

        encoded = tokenizer.apply_chat_template(
            messages_batch,
            add_generation_prompt=True,
            tokenize=True,
            padding=True,
            return_dict=True,
            return_tensors="pt",
        )

        encoded = {
            key: value.to(model.device)
            for key, value in encoded.items()
        }

        input_lengths = encoded["attention_mask"].sum(dim=1)

        with torch.inference_mode():

            output_ids = model.generate(
                **encoded,
                max_new_tokens=16,
                do_sample=False,
                pad_token_id=tokenizer.eos_token_id,
            )

        for i, edge in enumerate(batch_edges):

            prompt_len = input_lengths[i].item()

            generated_ids = output_ids[i, prompt_len:]

            answer = tokenizer.decode(generated_ids, skip_special_tokens=True).strip()

            decisions[edge] = extract_yes_no(answer)

        del encoded
        del output_ids

        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    return decisions

def apply_merges(union_find, decisions):

    changed = False
    merges = []

    for (a, b), is_same in decisions.items():

        if not is_same:
            continue

        if union_find.find(a) == union_find.find(b):
            continue

        if union_find.union(a, b):

            changed = True
            merges.append((a, b))

    return changed, merges

def build_clusters(union_find):

    groups = union_find.groups()

    clusters = [
        sorted(members)
        for members in groups.values()
    ]

    return sorted(
        clusters,
        key=lambda cluster: cluster[0],
    )

def save_results(output_path, entity_synonyms, relation_synonyms, entity_uf, relation_uf, iterations):

    output = {
        "iterations": iterations,
        # Preserve the model's surface forms in the output.
        "entities": {
            item: sorted(synonyms.values())
            for item, synonyms
            in sorted(entity_synonyms.items())
        },

        "relations": {
            item: sorted(synonyms.values())
            for item, synonyms
            in sorted(relation_synonyms.items())
        },

        "entity_clusters": build_clusters(entity_uf),

        "relation_clusters": build_clusters(relation_uf),
    }

    with open(
        output_path,
        "w",
        encoding="utf-8",
    ) as f:

        json.dump(
            output,
            f,
            indent=2,
            ensure_ascii=False,
        )
        
def run_fixed_point(
    df,
    tokenizer,
    model,
    max_iterations,
    generation_batch_size,
    verification_batch_size,
    max_new_tokens,
    output_path,
    synonym_cache_path,
):

    entities = sorted(set(df["subject"].dropna().astype(str)) | set(df["object"].dropna().astype(str)))

    relations = sorted(set(df["predicate"].dropna().astype(str)))

    print()
    print(f"Number of entities : {len(entities)}")
    print(f"Number of relations: {len(relations)}")

    print()
    print("=" * 70)
    print("ONE-TIME SYNONYM GENERATION")
    print("=" * 70)

    print()
    print("--- Generating entity alternatives ---")

    raw_entity_results = generate_batch(
        entities,
        "entity",
        tokenizer,
        model,
        generation_batch_size,
        max_new_tokens,
    )

    entity_synonyms = {
        item: parse_synonym_list(text)
        for item, text in raw_entity_results.items()
    }

    print()
    print("--- Generating relation synonyms ---")

    raw_relation_results = generate_batch(relations, "relation", tokenizer, model, generation_batch_size, max_new_tokens,)

    relation_synonyms = {item: parse_synonym_list(text) for item, text in raw_relation_results.items()}

    print()
    print(f"Saving synonym cache to: {synonym_cache_path}")

    save_synonym_cache(synonym_cache_path, entity_synonyms, relation_synonyms,)

    entity_uf = UnionFind(entities)
    relation_uf = UnionFind(relations)

    for iteration in range(1, max_iterations + 1):

        print()
        print("=" * 70)
        print(f"FIXED-POINT ITERATION {iteration}")
        print("=" * 70)

        print()
        print("--- Entity candidate generation ---")

        entity_candidates = synonym_candidate_edges(
            entity_synonyms,
            entity_uf,
        )

        print(f"Entity candidates: {len(entity_candidates)}")

        print()
        print("--- Entity verification ---")

        entity_decisions = verify_candidates_batch( entity_candidates, "entity", tokenizer, model, verification_batch_size,)

        entity_changed, entity_merges = apply_merges(entity_uf, entity_decisions)

        print(f"Entity merges: {len(entity_merges)}")

        for a, b in entity_merges:
            print(f"  [ENTITY MERGE] {a} <-> {b}")

        print()
        print("--- Relation candidate generation ---")

        relation_candidates = synonym_candidate_edges(relation_synonyms, relation_uf)

        print(f"Relation candidates: {len(relation_candidates)}")

        print()
        print("--- Relation verification ---")

        relation_decisions = verify_candidates_batch(relation_candidates, "relation", tokenizer, model, verification_batch_size)

        relation_changed, relation_merges = apply_merges(relation_uf, relation_decisions,)

        print(f"Relation merges: {len(relation_merges)}")

        for a, b in relation_merges:
            print(f"  [RELATION MERGE] {a} <-> {b}")

        print()
        print(f"Entity changed  : {entity_changed}")
        print(f"Relation changed: {relation_changed}")

        if not entity_changed and not relation_changed:

            print()
            print("Fixed point reached.")

            save_results(output_path, entity_synonyms, relation_synonyms, entity_uf, relation_uf, iteration)

            return

    print()
    print("Maximum number of iterations reached.")

    save_results(output_path, entity_synonyms, relation_synonyms, entity_uf, relation_uf, max_iterations)

def parse_args():

    parser = argparse.ArgumentParser()

    parser.add_argument("--input", default="finalOutput/triplesBabylonLooseRel1B.jsonl")

    parser.add_argument("--output", default="finalOutput/entity_relation_synonyms_1B.json")

    parser.add_argument("--synonym-cache", default="finalOutput/entity_relation_synonym_cache_1B.json")

    parser.add_argument("--model-name", default=DEFAULT_MODEL)

    parser.add_argument("--max-iterations", type=int, default=DEFAULT_MAX_ITERATIONS)

    parser.add_argument("--generation-batch-size", type=int, default=DEFAULT_GENERATION_BATCH_SIZE)

    parser.add_argument("--verification-batch-size", type=int, default=DEFAULT_VERIFICATION_BATCH_SIZE)

    parser.add_argument("--max-new-tokens", type=int, default=DEFAULT_MAX_NEW_TOKENS)

    return parser.parse_args()

def main():

    args = parse_args()

    print(f"Loading data: {args.input}")

    raw_df = pd.read_json(args.input, lines=True)

    df = pd.json_normalize(raw_df["triples"].explode().dropna())

    tokenizer, model = load_model(args.model_name)

    run_fixed_point(
        df=df,
        tokenizer=tokenizer,
        model=model,
        max_iterations=args.max_iterations,
        generation_batch_size=args.generation_batch_size,
        verification_batch_size=args.verification_batch_size,
        max_new_tokens=args.max_new_tokens,
        output_path=args.output,
        synonym_cache_path=args.synonym_cache,
    )


if __name__ == "__main__":
    main()