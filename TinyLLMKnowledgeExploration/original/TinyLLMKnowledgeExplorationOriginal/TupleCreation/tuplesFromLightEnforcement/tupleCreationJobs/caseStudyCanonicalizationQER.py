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


# Relations deliberately use a much more conservative prompt.
RELATION_SYNONYM_PROMPT = """Given the relation "{item}", list alternative relation labels that express the SAME semantic relation.
Only provide genuinely interchangeable alternatives."""


RELATION_VERIFICATION_PROMPT = """Decide whether the two relation labels express the same semantic relation.

Relation A: "{item_a}"
Relation B: "{item_b}"

Think step by step:
- What semantic relation does A express?
- What semantic relation does B express?
- Are they genuinely interchangeable with the same subject/object direction?
- Would merging them risk collapsing distinct relations?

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

    model = AutoModelForCausalLM.from_pretrained(
        model_name,
        torch_dtype=torch.bfloat16,
        device_map="auto",
    )

    model.eval()

    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token

    return tokenizer, model

def build_entity_generation_prompt(item):
    return ENTITY_SYNONYM_PROMPT.format(item=item)


def build_entity_verification_prompt(item_a, item_b):
    return ENTITY_VERIFICATION_PROMPT.format(
        item_a=item_a,
        item_b=item_b,
    )


def build_relation_generation_prompt(item):
    normalized_item = normalize_predicate(item)

    return RELATION_SYNONYM_PROMPT.format(
        item=normalized_item
    )


def build_relation_verification_prompt(item_a, item_b):
    normalized_a = normalize_predicate(item_a)
    normalized_b = normalize_predicate(item_b)

    return RELATION_VERIFICATION_PROMPT.format(
        item_a=normalized_a,
        item_b=normalized_b,
    )

def normalize_predicate(predicate):
    """
    Convert machine-style predicate labels into natural-language
    predicate phrases for the LLM.

    Examples:
        LOCATED_IN       -> located in
        located_in       -> located in
        LOCATED-IN       -> located in
        LOCATED IN       -> located in
        born_in          -> born in
    """

    predicate = str(predicate).strip()

    # Replace common separators with spaces.
    predicate = re.sub(r"[_\-]+", " ", predicate)

    # Collapse repeated whitespace.
    predicate = re.sub(r"\s+", " ", predicate)

    # Natural language casing.
    predicate = predicate.casefold()

    return predicate

def generate_batch(
    items,
    tokenizer,
    model,
    batch_size,
    max_new_tokens,
    prompt_builder,
    item_type,
):

    results = {}

    for start in range(0, len(items), batch_size):

        batch_items = items[start:start + batch_size]

        print(
            f"  Generating {item_type} alternatives "
            f"{start + 1}-{start + len(batch_items)} "
            f"/ {len(items)}"
        )

        messages_batch = []

        for item in batch_items:

            prompt = prompt_builder(item)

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

        for i, item in enumerate(batch_items):

            prompt_len = input_lengths[i].item()

            generated_ids = output_ids[i, prompt_len:]

            text = tokenizer.decode(
                generated_ids,
                skip_special_tokens=True,
            ).strip()

            results[item] = text

        del encoded
        del output_ids

        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    return results

LIST_MARKER_RE = re.compile(
    r"^\s*(?:[-*•+]|\d+[.)])\s+(.+)$"
)


def parse_synonym_list(text, original_item=None):

    synonyms = {}

    # Always include the original item.
    if original_item:
        synonyms[original_item.casefold()] = original_item

    for line in text.splitlines():

        line = line.strip()

        if not line:
            continue

        match = LIST_MARKER_RE.match(line)

        # Ignore prose that isn't a list item.
        if not match:
            continue

        clean_entry = match.group(1).strip()

        clean_entry = (
            clean_entry
            .strip("\"'`*_ ")
            .rstrip(".,;:")
            .strip()
        )

        if not clean_entry:
            continue

        # Prevent long generated prose from becoming synonyms.
        if len(clean_entry.split()) > 8:
            continue

        normalized_form = clean_entry.casefold()

        if normalized_form not in synonyms:
            synonyms[normalized_form] = clean_entry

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
        json.dump(
            output,
            f,
            indent=2,
            ensure_ascii=False,
        )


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

                if union_find.find(a) == union_find.find(b):
                    continue

                edges.add((a, b))

    return edges

FINAL_ANSWER_RE = re.compile(
    r"final\s*answer\s*[:\-]?\s*\**\s*(yes|no)\b",
    re.IGNORECASE,
)


def extract_final_answer(text):

    match = FINAL_ANSWER_RE.search(text)

    if match:
        return match.group(1).lower() == "yes"

    # Fallback for truncated outputs.
    tail = text.lower()[-50:]

    if "yes" in tail and "no" not in tail:
        return True

    if "no" in tail and "yes" not in tail:
        return False

    return None


def verify_candidates_batch(
    candidate_edges,
    tokenizer,
    model,
    batch_size,
    max_new_tokens,
    prompt_builder,
    item_type,
):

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

            prompt = prompt_builder(
                item_a,
                item_b,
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
                max_new_tokens=max_new_tokens,
                do_sample=False,
                pad_token_id=tokenizer.eos_token_id,
            )

        for i, edge in enumerate(batch_edges):

            prompt_len = input_lengths[i].item()

            generated_ids = output_ids[i, prompt_len:]

            reasoning_text = tokenizer.decode(
                generated_ids,
                skip_special_tokens=True,
            ).strip()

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

def append_verification_log(
    path,
    iteration,
    item_type,
    decisions,
):

    with open(path, "a", encoding="utf-8") as f:

        for (a, b), decision in sorted(decisions.items()):

            record = {
                "iteration": iteration,
                "type": item_type,
                "item_a": a,
                "item_b": b,
                "answer": decision["answer"],
                "reasoning": decision["reasoning"],
            }

            f.write(
                json.dumps(
                    record,
                    ensure_ascii=False,
                )
                + "\n"
            )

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

def save_results(
    output_path,
    entity_synonyms,
    relation_synonyms,
    entity_uf,
    relation_uf,
    iterations,
):

    output = {
        "iterations": iterations,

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

def run_entity_round(
    iteration,
    entity_synonyms,
    entity_uf,
    tokenizer,
    model,
    verification_batch_size,
    verification_max_new_tokens,
    verification_log_path,
):

    print()
    print("--- Entity candidate generation ---")

    entity_candidates = synonym_candidate_edges(
        entity_synonyms,
        entity_uf,
    )

    print(
        f"Entity candidates: {len(entity_candidates)}"
    )

    print()
    print("--- Entity verification ---")

    entity_decisions = verify_candidates_batch(
        entity_candidates,
        tokenizer,
        model,
        verification_batch_size,
        verification_max_new_tokens,
        build_entity_verification_prompt,
        "entity",
    )

    append_verification_log(
        verification_log_path,
        iteration,
        "entity",
        entity_decisions,
    )

    entity_changed, entity_merges, entity_unresolved = apply_merges(
        entity_uf,
        entity_decisions,
    )

    print(f"Entity merges    : {len(entity_merges)}")
    print(
        f"Entity unresolved: "
        f"{len(entity_unresolved)} "
        f"(no parseable Final Answer; not merged)"
    )

    for a, b in entity_merges:
        print(
            f"  [ENTITY MERGE] {a} <-> {b}"
        )

    for a, b in entity_unresolved:
        print(
            f"  [ENTITY UNRESOLVED] {a} <-> {b}"
        )

    print(f"Entity changed    : {entity_changed}")

    return entity_changed


def run_relation_round(
    iteration,
    relation_synonyms,
    relation_uf,
    tokenizer,
    model,
    verification_batch_size,
    verification_max_new_tokens,
    verification_log_path,
):

    print()
    print("--- Relation candidate generation ---")

    relation_candidates = synonym_candidate_edges(
        relation_synonyms,
        relation_uf,
    )

    print(
        f"Relation candidates: {len(relation_candidates)}"
    )

    print()
    print("--- Conservative relation verification ---")

    relation_decisions = verify_candidates_batch(
        relation_candidates,
        tokenizer,
        model,
        verification_batch_size,
        verification_max_new_tokens,
        build_relation_verification_prompt,
        "relation",
    )

    append_verification_log(
        verification_log_path,
        iteration,
        "relation",
        relation_decisions,
    )

    relation_changed, relation_merges, relation_unresolved = apply_merges(
        relation_uf,
        relation_decisions,
    )

    print(f"Relation merges    : {len(relation_merges)}")
    print(
        f"Relation unresolved: "
        f"{len(relation_unresolved)} "
        f"(no parseable Final Answer; not merged)"
    )

    for a, b in relation_merges:
        print(
            f"  [RELATION MERGE] {a} <-> {b}"
        )

    for a, b in relation_unresolved:
        print(
            f"  [RELATION UNRESOLVED] {a} <-> {b}"
        )

    print(f"Relation changed    : {relation_changed}")

    return relation_changed

def run_fixed_point(
    entities,
    relations,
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
    print(f"Number of relations      : {len(relations)}")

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
        build_entity_generation_prompt,
        "entities",
    )

    entity_synonyms = {
        item: parse_synonym_list(
            text,
            original_item=item,
        )
        for item, text in raw_entity_results.items()
    }

    print()
    print("--- Generating relation alternatives ---")

    raw_relation_results = generate_batch(
        relations,
        tokenizer,
        model,
        generation_batch_size,
        max_new_tokens,
        build_relation_generation_prompt,
        "relations",
    )

    relation_synonyms = {
        item: parse_synonym_list(
            text,
            original_item=item,
        )
        for item, text in raw_relation_results.items()
    }

    print()
    print(
        f"Saving synonym cache to: {synonym_cache_path}"
    )

    save_synonym_cache(
        synonym_cache_path,
        entity_synonyms,
        relation_synonyms,
    )

    entity_uf = UnionFind(entities)
    relation_uf = UnionFind(relations)

    # Start verification log fresh.
    open(
        verification_log_path,
        "w",
        encoding="utf-8",
    ).close()

    print(
        f"Verification reasoning log: "
        f"{verification_log_path}"
    )

    for iteration in range(1, max_iterations + 1):

        print()
        print("=" * 70)
        print(f"FIXED-POINT ITERATION {iteration}")
        print("=" * 70)


        entity_changed = run_entity_round(
            iteration=iteration,
            entity_synonyms=entity_synonyms,
            entity_uf=entity_uf,
            tokenizer=tokenizer,
            model=model,
            verification_batch_size=verification_batch_size,
            verification_max_new_tokens=verification_max_new_tokens,
            verification_log_path=verification_log_path,
        )

        relation_changed = run_relation_round(
            iteration=iteration,
            relation_synonyms=relation_synonyms,
            relation_uf=relation_uf,
            tokenizer=tokenizer,
            model=model,
            verification_batch_size=verification_batch_size,
            verification_max_new_tokens=verification_max_new_tokens,
            verification_log_path=verification_log_path,
        )

        changed = entity_changed or relation_changed

        print()
        print("-" * 70)
        print(
            f"Iteration {iteration} summary:"
        )
        print(
            f"  Entity changes  : {entity_changed}"
        )
        print(
            f"  Relation changes: {relation_changed}"
        )
        print(
            f"  Any change      : {changed}"
        )
        print("-" * 70)

        if not changed:

            print()
            print(
                "Fixed point reached: "
                "neither entity nor relation disambiguation "
                "produced a new merge."
            )

            save_results(
                output_path,
                entity_synonyms,
                relation_synonyms,
                entity_uf,
                relation_uf,
                iteration,
            )

            return

    print()
    print(
        "Maximum number of iterations reached."
    )

    save_results(
        output_path,
        entity_synonyms,
        relation_synonyms,
        entity_uf,
        relation_uf,
        max_iterations,
    )


def parse_args():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--input",
        default="cleanedOutput/triplesBabylonLooseRel1B.jsonl",
    )

    parser.add_argument(
        "--output",
        default="canonicalizationOutput/query_entity_relation_synonyms_1B.json",
    )

    parser.add_argument(
        "--synonym-cache",
        default="canonicalizationOutput/query_entity_relation_synonym_cache_1B.json",
    )

    parser.add_argument(
        "--verification-log",
        default="canonicalizationOutput/query_entity_relation_verification_log_1B.jsonl",
        help=(
            "JSONL file recording every entity/relation "
            "verification prompt, reasoning trace, and answer."
        ),
    )

    parser.add_argument(
        "--model-name",
        default=DEFAULT_MODEL,
    )

    parser.add_argument(
        "--max-iterations",
        type=int,
        default=DEFAULT_MAX_ITERATIONS,
    )

    parser.add_argument(
        "--generation-batch-size",
        type=int,
        default=DEFAULT_GENERATION_BATCH_SIZE,
    )

    parser.add_argument(
        "--verification-batch-size",
        type=int,
        default=DEFAULT_VERIFICATION_BATCH_SIZE,
    )

    parser.add_argument(
        "--max-new-tokens",
        type=int,
        default=DEFAULT_MAX_NEW_TOKENS,
    )

    parser.add_argument(
        "--verification-max-new-tokens",
        type=int,
        default=DEFAULT_VERIFICATION_MAX_NEW_TOKENS,
        help=(
            "Token budget for verification reasoning + final answer."
        ),
    )

    return parser.parse_args()

def main():

    args = parse_args()

    print(
        f"Loading data: {args.input}"
    )

    raw_df = pd.read_json(
        args.input,
        lines=True,
    )

    # As in the original script, query_entity is the trusted entity input.
    entities = sorted(
        set(
            raw_df["query_entity"]
            .dropna()
            .astype(str)
        )
    )

    relations = sorted(
        {
            str(triple["predicate"])
            for triples in raw_df["triples"].dropna()
            for triple in triples
            if isinstance(triple, dict)
            and "predicate" in triple
            and triple["predicate"] is not None
        }
    )

    tokenizer, model = load_model(
        args.model_name
    )

    run_fixed_point(
        entities=entities,
        relations=relations,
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