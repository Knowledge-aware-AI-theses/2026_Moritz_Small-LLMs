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
DEFAULT_VERIFICATION_MAX_NEW_TOKENS = 200

ENTITY_SYNONYM_PROMPT = """Given the entity "{item}", please give me a list of synonyms, alternative names, aliases, abbreviations, or other ways this entity is commonly referred to.
"""

# The model is required to reason before committing to an answer, and the
# answer must be given on its own clearly-marked final line. This is
# intentional: a bare "yes"/"no" verdict from a small model is unreliable on
# hard pairs (e.g. "Old Babylonian period" vs "Babylonian"), and scanning
# free text for the first "yes"/"no" token is fragile since the reasoning
# itself will often contain phrases like "not the same". Requiring an
# explicit "Final Answer:" line, and parsing only that line, avoids both
# problems and leaves an inspectable trail of *why* the model merged (or
# didn't merge) a given pair.
ENTITY_VERIFICATION_PROMPT = """Decide whether the two entities refer to the same real-world entity.

Entity A: "{item_a}"
Entity B: "{item_b}"

Think step by step:
- What does each entity most plausibly refer to?
- Are they the same thing under different names, or merely related/similar?
- Only decline the match if you are not confident they are the same entity ("related", "part of", "type of", "located in", or "similar to" is NOT the same as "is the same as").

Reasoning: <your brief reasoning>
Final Answer: <yes or no>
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

def build_generation_prompt(item):
    return ENTITY_SYNONYM_PROMPT.format(item=item)

def build_verification_prompt(item_a, item_b):
    return ENTITY_VERIFICATION_PROMPT.format(item_a=item_a, item_b=item_b)

def generate_batch(items, tokenizer, model, batch_size, max_new_tokens):

    results = {}

    for start in range(0, len(items), batch_size):

        batch_items = items[start:start + batch_size]

        print(
            f"  Generating entities "
            f"{start + 1}-{start + len(batch_items)} "
            f"/ {len(items)}"
        )

        messages_batch = []

        for item in batch_items:

            prompt = build_generation_prompt(item)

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

LIST_MARKER_RE = re.compile(r"^\s*(?:[-*•+]|\d+[.)])\s+(.+)$")

def parse_synonym_list(text, original_item=None):
    synonyms = {}

    # 1. Always include the original entity as its own synonym
    if original_item:
        synonyms[original_item.casefold()] = original_item

    for line in text.splitlines():
        line = line.strip()
        if not line:
            continue

        match = LIST_MARKER_RE.match(line)
        
        # IF IT IS NOT A BULLET POINT / LIST ITEM, SKIP IT.
        # This automatically drops intro sentences ("Here are some...")
        # and trailing text ("Note: ...").
        if not match:
            continue

        # Extract only the content after the bullet marker
        clean_entry = match.group(1).strip()

        # Strip quotes, markdown bolding/italics, and trailing punctuation
        clean_entry = clean_entry.strip("\"'`*_ ").rstrip(".,;:").strip()

        if not clean_entry:
            continue

        # Discard prose or entries that are too long to be genuine entities
        if len(clean_entry.split()) > 8:
            continue

        normalized_form = clean_entry.casefold()

        if normalized_form not in synonyms:
            synonyms[normalized_form] = clean_entry

    return synonyms

def save_synonym_cache(path, entity_synonyms):

    output = {
        "entities": {
            item: sorted(synonyms.values())
            for item, synonyms in sorted(entity_synonyms.items())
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

FINAL_ANSWER_RE = re.compile(r"final\s*answer\s*[:\-]?\s*\**\s*(yes|no)\b", re.IGNORECASE)


def extract_final_answer(text):
    match = FINAL_ANSWER_RE.search(text)
    if match:
        return match.group(1).lower() == "yes"

    # Fallback check on the last 50 characters if "Final Answer:" was missing/truncated
    tail = text.lower()[-50:]
    if "yes" in tail and "no" not in tail:
        return True
    if "no" in tail and "yes" not in tail:
        return False

    return None

def verify_candidates_batch(candidate_edges, tokenizer, model, batch_size, max_new_tokens):
    """Runs reasoning-based verification for each candidate edge.

    Returns a dict mapping edge -> {"answer": bool or None, "reasoning": str}.
    "answer" is None when the model failed to produce a parseable
    "Final Answer: yes/no" line within the token budget; such edges are
    NOT merged and are reported separately so they can be inspected rather
    than silently treated as "no".
    """

    candidate_edges = sorted(candidate_edges)

    decisions = {}

    for start in range(0, len(candidate_edges), batch_size):

        batch_edges = candidate_edges[start:start + batch_size]

        print(
            f"  Verifying entity candidates "
            f"{start + 1}-{start + len(batch_edges)} "
            f"/ {len(candidate_edges)}"
        )

        messages_batch = []

        for item_a, item_b in batch_edges:

            prompt = build_verification_prompt(item_a, item_b)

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
                max_new_tokens=max_new_tokens,
                do_sample=False,
                pad_token_id=tokenizer.eos_token_id,
            )

        for i, edge in enumerate(batch_edges):

            prompt_len = input_lengths[i].item()

            generated_ids = output_ids[i, prompt_len:]

            reasoning_text = tokenizer.decode(generated_ids, skip_special_tokens=True).strip()

            decisions[edge] = {
                "answer": extract_final_answer(reasoning_text),
                "reasoning": reasoning_text,
            }

        del encoded
        del output_ids

        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    return decisions

def apply_merges(union_find, decisions):

    changed = False
    merges = []
    unresolved = []

    for (a, b), decision in decisions.items():

        is_same = decision["answer"]

        if is_same is None:
            # Model didn't produce a parseable "Final Answer:" line.
            # Treated as "not merged" but tracked separately so it can be
            # inspected instead of silently counted as a confident "no".
            unresolved.append((a, b))
            continue

        if not is_same:
            continue

        if union_find.find(a) == union_find.find(b):
            continue

        if union_find.union(a, b):

            changed = True
            merges.append((a, b))

    return changed, merges, unresolved


def append_verification_log(path, iteration, decisions):
    """Appends one JSON line per verified edge with the full reasoning trace."""

    with open(path, "a", encoding="utf-8") as f:

        for (a, b), decision in sorted(decisions.items()):

            record = {
                "iteration": iteration,
                "entity_a": a,
                "entity_b": b,
                "answer": decision["answer"],
                "reasoning": decision["reasoning"],
            }

            f.write(json.dumps(record, ensure_ascii=False) + "\n")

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

def save_results(output_path, entity_synonyms, entity_uf, iterations):

    output = {
        "iterations": iterations,
        # Preserve the model's surface forms in the output.
        "entities": {
            item: sorted(synonyms.values())
            for item, synonyms
            in sorted(entity_synonyms.items())
        },

        "entity_clusters": build_clusters(entity_uf),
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
    entities,
    tokenizer,
    model,
    max_iterations,
    generation_batch_size,
    verification_batch_size,
    max_new_tokens,
    verification_max_new_tokens,
    output_path,
    synonym_cache_path,
    verification_log_path,
):

    print()
    print(f"Number of query entities : {len(entities)}")

    print()
    print("=" * 70)
    print("ONE-TIME SYNONYM GENERATION")
    print("=" * 70)

    print()
    print("--- Generating entity alternatives ---")

    raw_entity_results = generate_batch(
        entities,
        tokenizer,
        model,
        generation_batch_size,
        max_new_tokens,
    )

    entity_synonyms = {
        item: parse_synonym_list(text, original_item=item)
        for item, text in raw_entity_results.items()
    }

    print()
    print(f"Saving synonym cache to: {synonym_cache_path}")

    save_synonym_cache(synonym_cache_path, entity_synonyms)

    entity_uf = UnionFind(entities)

    # Start the verification log fresh for this run.
    open(verification_log_path, "w", encoding="utf-8").close()

    print(f"Verification reasoning log: {verification_log_path}")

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

        entity_decisions = verify_candidates_batch(
            entity_candidates,
            tokenizer,
            model,
            verification_batch_size,
            verification_max_new_tokens,
        )

        append_verification_log(verification_log_path, iteration, entity_decisions)

        entity_changed, entity_merges, entity_unresolved = apply_merges(entity_uf, entity_decisions)

        print(f"Entity merges    : {len(entity_merges)}")
        print(f"Entity unresolved: {len(entity_unresolved)} (no parseable Final Answer; not merged)")

        for a, b in entity_merges:
            print(f"  [ENTITY MERGE] {a} <-> {b}")

        for a, b in entity_unresolved:
            print(f"  [UNRESOLVED]   {a} <-> {b}")

        print()
        print(f"Entity changed  : {entity_changed}")

        if not entity_changed:

            print()
            print("Fixed point reached.")

            save_results(output_path, entity_synonyms, entity_uf, iteration)

            return

    print()
    print("Maximum number of iterations reached.")

    save_results(output_path, entity_synonyms, entity_uf, max_iterations)

def parse_args():

    parser = argparse.ArgumentParser()

    parser.add_argument("--input", default="cleanedOutput/triplesBabylonLooseRel1B.jsonl")

    parser.add_argument("--output", default="canonicalizationOutput/query_entity_synonyms_1B.json")

    parser.add_argument("--synonym-cache", default="canonicalizationOutput/query_entity_synonym_cache_1B.json")

    parser.add_argument(
        "--verification-log",
        default="canonicalizationOutput/query_entity_verification_log_1B.jsonl",
        help="JSONL file recording every verification prompt's full reasoning trace and final answer, for auditing merges.",
    )

    parser.add_argument("--model-name", default=DEFAULT_MODEL)

    parser.add_argument("--max-iterations", type=int, default=DEFAULT_MAX_ITERATIONS)

    parser.add_argument("--generation-batch-size", type=int, default=DEFAULT_GENERATION_BATCH_SIZE)

    parser.add_argument("--verification-batch-size", type=int, default=DEFAULT_VERIFICATION_BATCH_SIZE)

    parser.add_argument("--max-new-tokens", type=int, default=DEFAULT_MAX_NEW_TOKENS)

    parser.add_argument(
        "--verification-max-new-tokens",
        type=int,
        default=DEFAULT_VERIFICATION_MAX_NEW_TOKENS,
        help="Token budget for verification reasoning + final answer. Must be large enough to fit the reasoning, not just yes/no.",
    )

    return parser.parse_args()

def main():

    args = parse_args()

    print(f"Loading data: {args.input}")

    raw_df = pd.read_json(args.input, lines=True)

    # Only the query_entity column is trusted/controlled input. subject/object
    # values are noisy free-text extractions and are intentionally not used
    # here.
    entities = sorted(set(raw_df["query_entity"].dropna().astype(str)))

    tokenizer, model = load_model(args.model_name)

    run_fixed_point(
        entities=entities,
        tokenizer=tokenizer,
        model=model,
        max_iterations=args.max_iterations,
        generation_batch_size=args.generation_batch_size,
        verification_batch_size=args.verification_batch_size,
        max_new_tokens=args.max_new_tokens,
        verification_max_new_tokens=args.verification_max_new_tokens,
        output_path=args.output,
        synonym_cache_path=args.synonym_cache,
        verification_log_path=args.verification_log,
    )


if __name__ == "__main__":
    main()