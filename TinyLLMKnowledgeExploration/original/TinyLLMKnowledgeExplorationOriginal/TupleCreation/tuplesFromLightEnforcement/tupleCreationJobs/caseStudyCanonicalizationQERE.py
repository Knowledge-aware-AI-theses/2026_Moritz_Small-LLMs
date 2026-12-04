import os

os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"

import argparse
import json
import re
from collections import defaultdict

import numpy as np
import pandas as pd
import torch
from sentence_transformers import SentenceTransformer
from transformers import AutoTokenizer, AutoModelForCausalLM


DEFAULT_MODEL = "allenai/OLMo-2-0425-1B-Instruct"
DEFAULT_EMBEDDING_MODEL = "BAAI/bge-small-en-v1.5"

DEFAULT_MAX_ITERATIONS = 10
DEFAULT_GENERATION_BATCH_SIZE = 128
DEFAULT_VERIFICATION_BATCH_SIZE = 256

DEFAULT_MAX_NEW_TOKENS = 256
DEFAULT_VERIFICATION_MAX_NEW_TOKENS = 200

DEFAULT_NUM_EXAMPLES = 3
DEFAULT_EMBEDDING_BATCH_SIZE = 256


ENTITY_SYNONYM_PROMPT = """Given the entity "{item}", please give me a list of synonyms, alternative names, aliases, abbreviations, or other ways this entity is commonly referred to.
"""

RELATION_SYNONYM_PROMPT = """Given the predicate "{item}", list alternative predicate labels that express the SAME semantic relation.
Only provide genuinely interchangeable alternatives.
"""

ENTITY_VERIFICATION_PROMPT = """Decide whether the two entities refer to the same real-world entity.

Entity A: "{item_a}"
Entity B: "{item_b}"

Supporting examples:
{examples}

Think step by step:
- What does each entity most plausibly refer to?
- Are they the same thing under different names, or merely related/similar?
- Only merge them if you are confident they are the same entity.

Reasoning: <your brief reasoning>
Final Answer: <yes or no>
"""

RELATION_VERIFICATION_PROMPT = """Decide whether the two predicates express the same semantic relation.

Predicate A: "{item_a}"
Predicate B: "{item_b}"

Think step by step:
- What semantic relation does each predicate express?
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

    tokenizer = AutoTokenizer.from_pretrained(model_name, padding_side="left")
    model = AutoModelForCausalLM.from_pretrained(model_name, torch_dtype=torch.bfloat16, device_map="auto")

    model.eval()

    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token

    return tokenizer, model


def normalize_predicate(predicate):
    predicate = str(predicate).strip()
    predicate = re.sub(r"[_\-]+", " ", predicate)
    predicate = re.sub(r"\s+", " ", predicate)
    return predicate.casefold()


def triple_to_text(triple):
    return " | ".join([
        str(triple.get("subject", "")).strip(),
        str(triple.get("predicate", "")).strip(),
        str(triple.get("object", "")).strip(),
    ])


def collect_triples(raw_df):
    entity_triples = defaultdict(list)

    for _, row in raw_df.iterrows():
        query_entity = row.get("query_entity")

        if pd.isna(query_entity):
            continue

        query_entity = str(query_entity)
        triples = row.get("triples")

        if not isinstance(triples, list):
            continue

        for triple in triples:
            if not isinstance(triple, dict):
                continue

            if not all(key in triple for key in ("subject", "predicate", "object")):
                continue

            text = triple_to_text(triple)

            if text == " |  | ":
                continue

            entity_triples[query_entity].append(text)

    return dict(entity_triples)


def build_unique_triple_list(entity_triples):
    return sorted({triple for triples in entity_triples.values() for triple in triples})


def embed_triples(triples, embedding_model, batch_size, cache_path=None):
    if cache_path and os.path.exists(cache_path):
        print(f"Loading cached triple embeddings: {cache_path}")

        data = np.load(cache_path, allow_pickle=True)
        cached_triples = data["triples"].tolist()
        embeddings = data["embeddings"]

        if cached_triples == triples:
            return embeddings

        print("Embedding cache does not match current triples. Recomputing.")

    print(f"Embedding {len(triples)} unique triples...")

    embeddings = embedding_model.encode(
        triples,
        batch_size=batch_size,
        normalize_embeddings=True,
        convert_to_numpy=True,
        show_progress_bar=True,
    ).astype(np.float32)

    if cache_path:
        os.makedirs(os.path.dirname(cache_path) or ".", exist_ok=True)
        np.savez_compressed(cache_path, triples=np.array(triples, dtype=object), embeddings=embeddings)
        print(f"Saved triple embeddings to: {cache_path}")

    return embeddings


def build_entity_triple_ids(entity_triples, triple_to_id):
    return {
        entity: [triple_to_id[triple] for triple in triples if triple in triple_to_id]
        for entity, triples in entity_triples.items()
    }


def get_cluster_triple_ids(entity, union_find, entity_triple_ids):
    root = union_find.find(entity)

    return sorted({
        triple_id
        for member in union_find.parent
        if union_find.find(member) == root
        for triple_id in entity_triple_ids.get(member, [])
    })


def find_best_triple_examples(
    item_a,
    item_b,
    entity_uf,
    entity_triple_ids,
    embeddings,
    triple_lookup,
    relation_uf,
    triple_predicates,
    num_examples,
):
    ids_a = get_cluster_triple_ids(item_a, entity_uf, entity_triple_ids)
    ids_b = get_cluster_triple_ids(item_b, entity_uf, entity_triple_ids)

    if not ids_a or not ids_b:
        return []

    root_a = entity_uf.find(item_a)
    root_b = entity_uf.find(item_b)

    # 1. Exact Canonical Match Search
    canonical_map_a = defaultdict(list)
    canonical_map_b = defaultdict(list)

    def extract_canonical_pattern(t_id, target_root):
        parts = triple_lookup[t_id].split(" | ")
        s, p, o = parts[0], parts[1], parts[2]

        c_s = entity_uf.find(s) if s in entity_uf.parent else s
        c_p = relation_uf.find(p) if relation_uf and p in relation_uf.parent else p
        c_o = entity_uf.find(o) if o in entity_uf.parent else o

        if c_s == target_root:
            return ("<QUERY>", c_p, c_o)
        elif c_o == target_root:
            return (c_s, c_p, "<QUERY>")
        return None

    for tid in ids_a:
        pat = extract_canonical_pattern(tid, root_a)
        if pat:
            canonical_map_a[pat].append(tid)

    for tid in ids_b:
        pat = extract_canonical_pattern(tid, root_b)
        if pat:
            canonical_map_b[pat].append(tid)

    shared_patterns = set(canonical_map_a.keys()) & set(canonical_map_b.keys())
    exact_examples = []

    for pattern in shared_patterns:
        tid_a = canonical_map_a[pattern][0]
        tid_b = canonical_map_b[pattern][0]

        source_triple = triple_lookup[tid_a]
        target_triple = triple_lookup[tid_b]

        if relation_uf is not None:
            s_parts = source_triple.split(" | ")
            t_parts = target_triple.split(" | ")
            s_parts[1] = relation_uf.find(triple_predicates[tid_a])
            t_parts[1] = relation_uf.find(triple_predicates[tid_b])
            source_triple = " | ".join(s_parts)
            target_triple = " | ".join(t_parts)

        exact_examples.append((source_triple, target_triple, 1.0))
        if len(exact_examples) >= num_examples:
            return exact_examples

    # 2. Direct Dot-Product Vector Comparison within Clusters
    emb_a = embeddings[ids_a]
    emb_b = embeddings[ids_b]

    sim_matrix = np.dot(emb_a, emb_b.T)

    candidates = []
    for i, source_id in enumerate(ids_a):
        for j, target_id in enumerate(ids_b):
            candidates.append((float(sim_matrix[i, j]), source_id, target_id))

    candidates.sort(reverse=True)
    examples = list(exact_examples)

    for score, source_id, target_id in candidates:
        source_triple = triple_lookup[source_id]
        target_triple = triple_lookup[target_id]

        if relation_uf is not None:
            source_parts = source_triple.split(" | ")
            target_parts = target_triple.split(" | ")
            source_parts[1] = relation_uf.find(triple_predicates[source_id])
            target_parts[1] = relation_uf.find(triple_predicates[target_id])
            source_triple = " | ".join(source_parts)
            target_triple = " | ".join(target_parts)

        examples.append((source_triple, target_triple, score))
        if len(examples) >= num_examples:
            break

    return examples


def build_verification_prompt(item_a, item_b, examples, relation=False):
    if examples:
        example_text = "\n\n".join(
            f"Example {i + 1}:\n{a}\n{b}"
            for i, (a, b, _) in enumerate(examples)
        )
    else:
        example_text = "No supporting examples available."

    if relation:
        return RELATION_VERIFICATION_PROMPT.format(item_a=normalize_predicate(item_a), item_b=normalize_predicate(item_b))

    return ENTITY_VERIFICATION_PROMPT.format(item_a=item_a, item_b=item_b, examples=example_text)


def generate_batch(items, tokenizer, model, batch_size, max_new_tokens, relation=False):
    results = {}

    for start in range(0, len(items), batch_size):
        batch_items = items[start:start + batch_size]

        print(f"Generating {'predicates' if relation else 'entities'} "
              f"{start + 1}-{start + len(batch_items)} / {len(items)}")

        messages_batch = []

        for item in batch_items:
            prompt = (
                RELATION_SYNONYM_PROMPT.format(item=normalize_predicate(item))
                if relation
                else ENTITY_SYNONYM_PROMPT.format(item=item)
            )

            messages_batch.append([{"role": "user", "content": prompt}])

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
            generated_ids = output_ids[i, input_lengths[i].item():]
            results[item] = tokenizer.decode(
                generated_ids,
                skip_special_tokens=True,
            ).strip()

        del encoded
        del output_ids

        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    return results


LIST_MARKER_RE = re.compile(r"^\s*(?:[-*•+]|\d+[.)])\s+(.+)$")


def parse_synonym_list(text, original_item=None):
    synonyms = {}

    if original_item:
        synonyms[original_item.casefold()] = original_item

    for line in text.splitlines():
        match = LIST_MARKER_RE.match(line.strip())

        if not match:
            continue

        clean_entry = match.group(1).strip()
        clean_entry = clean_entry.strip("\"'`*_ ").rstrip(".,;:").strip()

        if not clean_entry or len(clean_entry.split()) > 8:
            continue

        synonyms.setdefault(clean_entry.casefold(), clean_entry)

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

    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)

    with open(path, "w", encoding="utf-8") as f:
        json.dump(output, f, indent=2, ensure_ascii=False)


def build_synonym_index(synonym_sets):
    inverted = defaultdict(set)

    for item, synonyms in synonym_sets.items():
        for synonym in synonyms:
            inverted[synonym].add(item)

    return inverted

def synonym_candidate_edges(synonym_sets, union_find):
    inverted = build_synonym_index(synonym_sets)
    edges = set()

    for matching_items in inverted.values():
        if len(matching_items) < 2:
            continue

        matching_items = sorted(matching_items)

        for i in range(len(matching_items)):
            for j in range(i + 1, len(matching_items)):
                a = matching_items[i]
                b = matching_items[j]

                if union_find.find(a) != union_find.find(b):
                    edges.add((a, b))

    return edges

FINAL_ANSWER_RE = re.compile(r"final\s*answer\s*[:\-]?\s*\**\s*(yes|no)\b", re.IGNORECASE)

def extract_final_answer(text):
    match = FINAL_ANSWER_RE.search(text)

    if match:
        return match.group(1).lower() == "yes"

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
    entity_uf=None,
    entity_triple_ids=None,
    embeddings=None,
    triple_lookup=None,
    relation_uf=None,
    triple_predicates=None,
    num_examples=0,
    relation=False,
):
    candidate_edges = sorted(candidate_edges)
    decisions = {}

    for start in range(0, len(candidate_edges), batch_size):
        batch_edges = candidate_edges[start:start + batch_size]

        print(f"Verifying {'relation' if relation else 'entity'} candidates "
              f"{start + 1}-{start + len(batch_edges)} / {len(candidate_edges)}")

        messages_batch = []

        for item_a, item_b in batch_edges:
            if relation:
                prompt = build_verification_prompt(
                    item_a,
                    item_b,
                    [],
                    relation=True,
                )
            else:
                examples = find_best_triple_examples(
                    item_a,
                    item_b,
                    entity_uf,
                    entity_triple_ids,
                    embeddings,
                    triple_lookup,
                    relation_uf,
                    triple_predicates,
                    num_examples,
                )

                prompt = build_verification_prompt(item_a, item_b, examples)

            messages_batch.append([{"role": "user", "content": prompt}])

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

        for i, edge in enumerate(batch_edges):
            generated_ids = output_ids[i, input_lengths[i].item():]

            reasoning = tokenizer.decode(
                generated_ids,
                skip_special_tokens=True,
            ).strip()

            decisions[edge] = {
                "answer": extract_final_answer(reasoning),
                "reasoning": reasoning,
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
        answer = decision["answer"]

        if answer is None:
            unresolved.append((a, b))
            continue

        if not answer:
            continue

        if union_find.find(a) == union_find.find(b):
            continue

        if union_find.union(a, b):
            changed = True
            merges.append((a, b))

    return changed, merges, unresolved

def append_verification_log(path, iteration, decisions, item_type):
    with open(path, "a", encoding="utf-8") as f:
        for (a, b), decision in sorted(decisions.items()):
            f.write(json.dumps({
                "iteration": iteration,
                "type": item_type,
                "item_a": a,
                "item_b": b,
                "answer": decision["answer"],
                "reasoning": decision["reasoning"],
            }, ensure_ascii=False) + "\n")

def build_clusters(union_find):
    return sorted(
        [sorted(members) for members in union_find.groups().values()],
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
            for item, synonyms in sorted(entity_synonyms.items())
        },
        "relations": {
            item: sorted(synonyms.values())
            for item, synonyms in sorted(relation_synonyms.items())
        },
        "entity_clusters": build_clusters(entity_uf),
        "relation_clusters": build_clusters(relation_uf),
    }

    os.makedirs(os.path.dirname(output_path) or ".", exist_ok=True)

    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(output, f, indent=2, ensure_ascii=False)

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
    embeddings,
    triple_lookup,
    entity_triple_ids,
    triple_predicates,
    num_examples,
):
    print(f"Number of query entities: {len(entities)}")
    print(f"Number of relations: {len(relations)}")
    print(f"Number of unique triples: {len(triple_lookup)}")

    print("=" * 70)
    print("ONE-TIME SYNONYM GENERATION")
    print("=" * 70)

    raw_entity_results = generate_batch(entities, tokenizer, model, generation_batch_size, max_new_tokens)

    entity_synonyms = {
        item: parse_synonym_list(text, item)
        for item, text in raw_entity_results.items()
    }

    raw_relation_results = generate_batch(
        relations,
        tokenizer,
        model,
        generation_batch_size,
        max_new_tokens,
        relation=True,
    )

    relation_synonyms = {
        item: parse_synonym_list(text, item)
        for item, text in raw_relation_results.items()
    }

    save_synonym_cache(synonym_cache_path, entity_synonyms, relation_synonyms)

    entity_uf = UnionFind(entities)
    relation_uf = UnionFind(relations)

    open(verification_log_path, "w", encoding="utf-8").close()

    for iteration in range(1, max_iterations + 1):
        print("=" * 70)
        print(f"FIXED-POINT ITERATION {iteration}")
        print("=" * 70)

        entity_candidates = synonym_candidate_edges(entity_synonyms, entity_uf)

        print(f"Entity candidates: {len(entity_candidates)}")

        entity_decisions = verify_candidates_batch(
            entity_candidates,
            tokenizer,
            model,
            verification_batch_size,
            verification_max_new_tokens,
            entity_uf,
            entity_triple_ids,
            embeddings,
            triple_lookup,
            relation_uf,
            triple_predicates,
            num_examples,
        )

        append_verification_log(verification_log_path, iteration, entity_decisions, "entity")

        entity_changed, entity_merges, entity_unresolved = apply_merges(entity_uf, entity_decisions)

        relation_candidates = synonym_candidate_edges(relation_synonyms, relation_uf)

        print(f"Relation candidates: {len(relation_candidates)}")

        relation_decisions = verify_candidates_batch(
            relation_candidates,
            tokenizer,
            model,
            verification_batch_size,
            verification_max_new_tokens,
            relation=True,
        )

        append_verification_log(verification_log_path, iteration, relation_decisions, "relation")

        relation_changed, relation_merges, relation_unresolved = apply_merges(relation_uf, relation_decisions)

        print(f"Entity merges: {len(entity_merges)}")
        print(f"Entity unresolved: {len(entity_unresolved)}")
        print(f"Relation merges: {len(relation_merges)}")
        print(f"Relation unresolved: {len(relation_unresolved)}")

        for a, b in entity_merges:
            print(f"[ENTITY MERGE] {a} <-> {b}")

        for a, b in relation_merges:
            print(f"[RELATION MERGE] {a} <-> {b}")

        if not entity_changed and not relation_changed:
            print("Fixed point reached.")
            save_results(
                output_path,
                entity_synonyms,
                relation_synonyms,
                entity_uf,
                relation_uf,
                iteration,
            )
            return

    print("Maximum number of iterations reached.")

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
    )

    parser.add_argument(
        "--embedding-cache",
        default="canonicalizationOutput/triple_embeddings_bge_small.npz",
    )

    parser.add_argument(
        "--model-name", default=DEFAULT_MODEL)

    parser.add_argument(
        "--embedding-model", default=DEFAULT_EMBEDDING_MODEL)

    parser.add_argument("--max-iterations", type=int, default=DEFAULT_MAX_ITERATIONS)

    parser.add_argument("--generation-batch-size", type=int, default=DEFAULT_GENERATION_BATCH_SIZE)

    parser.add_argument("--verification-batch-size", type=int, default=DEFAULT_VERIFICATION_BATCH_SIZE)

    parser.add_argument("--embedding-batch-size", type=int, default=DEFAULT_EMBEDDING_BATCH_SIZE)

    parser.add_argument("--max-new-tokens", type=int, default=DEFAULT_MAX_NEW_TOKENS)

    parser.add_argument("--verification-max-new-tokens", type=int, default=DEFAULT_VERIFICATION_MAX_NEW_TOKENS)

    parser.add_argument("--num-examples", type=int, default=DEFAULT_NUM_EXAMPLES)

    return parser.parse_args()

def main():
    args = parse_args()

    print(f"Loading data: {args.input}")

    raw_df = pd.read_json(args.input, lines=True)

    entities = sorted(set(raw_df["query_entity"].dropna().astype(str)))
    entity_triples = collect_triples(raw_df)

    relations = sorted({
        str(triple["predicate"])
        for triples in raw_df["triples"].dropna()
        for triple in triples
        if isinstance(triple, dict)
        and triple.get("predicate") is not None
    })

    triples = build_unique_triple_list(entity_triples)
    triple_lookup = dict(enumerate(triples))
    triple_to_id = {triple: i for i, triple in triple_lookup.items()}

    triple_predicates = {
        i: triple.split(" | ")[1]
        for i, triple in triple_lookup.items()
    }

    embedding_model = SentenceTransformer(args.embedding_model)

    embeddings = embed_triples(triples, embedding_model, args.embedding_batch_size, args.embedding_cache)

    entity_triple_ids = build_entity_triple_ids(entity_triples, triple_to_id)

    del embedding_model

    tokenizer, model = load_model(args.model_name)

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
        embeddings=embeddings,
        triple_lookup=triple_lookup,
        entity_triple_ids=entity_triple_ids,
        triple_predicates=triple_predicates,
        num_examples=args.num_examples,
    )

if __name__ == "__main__":
    main()