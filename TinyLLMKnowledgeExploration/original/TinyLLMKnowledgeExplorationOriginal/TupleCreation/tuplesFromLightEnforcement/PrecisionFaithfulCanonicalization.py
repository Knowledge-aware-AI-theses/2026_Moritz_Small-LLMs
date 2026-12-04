import os

os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"

import re
import json
import faiss
import torch
import numpy as np
import pandas as pd

from collections import defaultdict
from datasketch import MinHash, MinHashLSH
from sentence_transformers import SentenceTransformer
from transformers import AutoTokenizer, AutoModelForCausalLM


# ============================================================
# Models
# ============================================================

embedding_model = SentenceTransformer(
    "sentence-transformers/all-MiniLM-L6-v2"
)

llm_name = "allenai/OLMo-2-0425-1B-Instruct"

tokenizer = AutoTokenizer.from_pretrained(llm_name)

llm = AutoModelForCausalLM.from_pretrained(
    llm_name,
    torch_dtype=torch.float16 if torch.cuda.is_available()
    else torch.float32,
    device_map="auto"
)

llm.eval()


# ============================================================
# Helpers
# ============================================================

class UnionFind:
    def __init__(self, items):
        self.parent = {item: item for item in items}

    def find(self, x):
        while self.parent[x] != x:
            self.parent[x] = self.parent[self.parent[x]]
            x = self.parent[x]
        return x

    def union(self, a, b):
        ra = self.find(a)
        rb = self.find(b)

        if ra != rb:
            self.parent[rb] = ra
            return True

        return False


def extract_yes_no_default_no(text):
    match = re.search(
        r"\b(yes|no)\b",
        text,
        re.IGNORECASE
    )

    return match.group(1).lower() if match else "no"


def get_shingles(word, n=2):
    word = str(word).lower().strip()

    if len(word) < n:
        return {word}

    return {
        word[i:i+n]
        for i in range(len(word) - n + 1)
    }


# ============================================================
# Data preparation
# ============================================================

tripleData = pd.read_json(
    "triplifiedFactsBabylonSubcrawlLoose.jsonl",
    lines=True
)

triples = []

for _, row in tripleData.iterrows():
    query_entity = row["query_entity"].strip().lower()

    for triple in row["triples"]:
        if triple["subject"].strip().lower() == query_entity:
            triples.append(triple)


# Normalize triple strings
triples = [
    {
        "subject": t["subject"].strip(),
        "predicate": t["predicate"].strip(),
        "object": t["object"].strip(),
    }
    for t in triples
]


entities = sorted(
    set(
        [t["subject"] for t in triples]
        + [t["object"] for t in triples]
    )
)

relations = sorted(
    set(t["predicate"] for t in triples)
)


# ============================================================
# Canonical lookup
# ============================================================

def build_canonical_lookup(uf, items, evidence_counts=None):
    """
    Build:

        canonical_lookup[item] -> canonical representative

    and

        groups[root] -> all members
    """

    groups = defaultdict(list)

    for item in items:
        groups[uf.find(item)].append(item)

    canonical_lookup = {}

    for root, members in groups.items():

        if evidence_counts is None:
            canonical = max(
                members,
                key=lambda x: len(x)
            )
        else:
            canonical = max(
                members,
                key=lambda x: evidence_counts.get(x, 0)
            )

        for member in members:
            canonical_lookup[member] = canonical

    return canonical_lookup, groups


# ============================================================
# Dynamic triple representations
# ============================================================

def build_canonical_triples(
    entity_lookup,
    relation_lookup
):
    """
    Replace subjects, predicates and objects by their
    current canonical representatives.
    """

    canonical_triples = []

    for triple in triples:

        subject = entity_lookup.get(
            triple["subject"],
            triple["subject"]
        )

        predicate = relation_lookup.get(
            triple["predicate"],
            triple["predicate"]
        )

        obj = entity_lookup.get(
            triple["object"],
            triple["object"]
        )

        canonical_triples.append({
            "subject": subject,
            "predicate": predicate,
            "object": obj,
        })

    return canonical_triples


def build_entity_to_triples(canonical_triples):
    """
    Map each entity to the triples in which it occurs.
    """

    entity_to_triples = defaultdict(set)

    for triple in canonical_triples:

        s = triple["subject"]
        p = triple["predicate"]
        o = triple["object"]

        triple_str = f"{s} {p} {o}"

        entity_to_triples[s].add(triple_str)
        entity_to_triples[o].add(triple_str)

    return entity_to_triples


def build_relation_to_triples(canonical_triples):
    """
    Map each relation to the triples in which it occurs.
    """

    relation_to_triples = defaultdict(set)

    for triple in canonical_triples:

        s = triple["subject"]
        p = triple["predicate"]
        o = triple["object"]

        triple_str = f"{s} {p} {o}"

        relation_to_triples[p].add(triple_str)

    return relation_to_triples


# ============================================================
# Triple-level embedding index
# ============================================================

def build_triple_embedding_index(
    entity_to_triples,
    relation_to_triples
):
    all_triple_texts = sorted(
        set(
            t
            for triples_for_item in list(entity_to_triples.values())
            + list(relation_to_triples.values())
            for t in triples_for_item
        )
    )

    if not all_triple_texts:
        return [], np.empty((0, 384), dtype="float32"), {}

    embeddings = embedding_model.encode(
        all_triple_texts,
        convert_to_numpy=True,
        normalize_embeddings=True
    ).astype("float32")

    triple_to_idx = {
        triple: i
        for i, triple in enumerate(all_triple_texts)
    }

    return (
        all_triple_texts,
        embeddings,
        triple_to_idx
    )


# ============================================================
# Most similar evidence
# ============================================================

def most_similar_item_pairs(
    item_a,
    item_b,
    item_to_triples,
    triple_embeddings,
    triple_to_idx,
    k=3
):
    triples_a = list(
        item_to_triples.get(item_a, set())
    )

    triples_b = list(
        item_to_triples.get(item_b, set())
    )

    if not triples_a or not triples_b:
        return []

    idx_a = np.array([
        triple_to_idx[t]
        for t in triples_a
    ])

    idx_b = np.array([
        triple_to_idx[t]
        for t in triples_b
    ])

    emb_a = triple_embeddings[idx_a]
    emb_b = triple_embeddings[idx_b]

    sims = emb_a @ emb_b.T

    results = []

    for i in range(sims.shape[0]):
        for j in range(sims.shape[1]):

            results.append({
                "triple_a": triples_a[i],
                "triple_b": triples_b[j],
                "similarity": float(sims[i, j])
            })

    return sorted(
        results,
        key=lambda x: x["similarity"],
        reverse=True
    )[:k]


# ============================================================
# Entity LLM decision
# ============================================================

def entity_same_prompt(
    entity_a,
    entity_b,
    entity_to_triples,
    triple_embeddings,
    triple_to_idx,
    k=3
):
    similar_pairs = most_similar_item_pairs(
        entity_a,
        entity_b,
        entity_to_triples,
        triple_embeddings,
        triple_to_idx,
        k=k
    )

    if similar_pairs:

        evidence_text = "\n".join(
            f"- A: {p['triple_a']}\n"
            f"  B: {p['triple_b']}"
            for p in similar_pairs
        )

    else:
        evidence_text = (
            "No comparable triples available."
        )

    return f"""Decide whether the two entities refer to the same real-world entity.

Entity A: {entity_a}
Entity B: {entity_b}

Most similar triple evidence:
{evidence_text}

Question: Do "{entity_a}" and "{entity_b}" refer to the same entity, based on your beliefs?

Answer with 'yes' or 'no' and reason.
"""


# ============================================================
# Relation LLM decision
# ============================================================

def relation_same_prompt(
    relation_a,
    relation_b,
    relation_to_triples,
    triple_embeddings,
    triple_to_idx,
    k=3
):
    similar_pairs = most_similar_item_pairs(
        relation_a,
        relation_b,
        relation_to_triples,
        triple_embeddings,
        triple_to_idx,
        k=k
    )

    if similar_pairs:

        evidence_text = "\n".join(
            f"- A: {p['triple_a']}\n"
            f"  B: {p['triple_b']}"
            for p in similar_pairs
        )

    else:
        evidence_text = (
            "No comparable triples available."
        )

    return f"""Decide whether the two relations refer to the same semantic relation.

Relation A: {relation_a}
Relation B: {relation_b}

Most similar triple evidence:
{evidence_text}

Question: Do "{relation_a}" and "{relation_b}" express the same relation, based on your beliefs?

Answer with 'yes' or 'no' and reason.
"""


# ============================================================
# Generic LLM query
# ============================================================

def ask_llm_yes_no(prompt, m=32):

    messages = [
        {
            "role": "user",
            "content": prompt
        }
    ]

    inputs = tokenizer.apply_chat_template(
        messages,
        add_generation_prompt=True,
        tokenize=True,
        return_dict=True,
        return_tensors="pt",
    ).to(llm.device)

    with torch.no_grad():

        output_ids = llm.generate(
            **inputs,
            max_new_tokens=m,
            do_sample=False,
            pad_token_id=tokenizer.eos_token_id,
        )

    prompt_len = inputs["input_ids"].shape[1]

    generated_ids = output_ids[
        0,
        prompt_len:
    ]

    raw_answer = tokenizer.decode(
        generated_ids,
        skip_special_tokens=True
    ).strip()

    decision = extract_yes_no_default_no(
        raw_answer
    )

    return raw_answer, decision


# ============================================================
# Entity decision
# ============================================================

def ask_entity_same(
    entity_a,
    entity_b,
    entity_to_triples,
    triple_embeddings,
    triple_to_idx,
    m=32,
    k=3
):

    prompt = entity_same_prompt(
        entity_a,
        entity_b,
        entity_to_triples,
        triple_embeddings,
        triple_to_idx,
        k=k
    )

    raw_answer, decision = ask_llm_yes_no(
        prompt,
        m=m
    )

    return {
        "type": "entity",
        "entity_a": entity_a,
        "entity_b": entity_b,
        "raw_answer": raw_answer,
        "decision": decision,
        "is_same": decision == "yes",
    }


# ============================================================
# Relation decision
# ============================================================

def ask_relation_same(
    relation_a,
    relation_b,
    relation_to_triples,
    triple_embeddings,
    triple_to_idx,
    m=32,
    k=3
):

    prompt = relation_same_prompt(
        relation_a,
        relation_b,
        relation_to_triples,
        triple_embeddings,
        triple_to_idx,
        k=k
    )

    raw_answer, decision = ask_llm_yes_no(
        prompt,
        m=m
    )

    return {
        "type": "relation",
        "relation_a": relation_a,
        "relation_b": relation_b,
        "raw_answer": raw_answer,
        "decision": decision,
        "is_same": decision == "yes",
    }


# ============================================================
# Generic semantic candidate generation
# ============================================================

def semantic_candidate_edges(
    active_items,
    item_to_triples,
    top_k=5,
    threshold=0.85
):

    if len(active_items) < 2:
        return set()

    item_docs = [
        " | ".join(item_to_triples.get(item, set()))
        for item in active_items
    ]

    embeddings = embedding_model.encode(
        item_docs,
        convert_to_numpy=True,
        normalize_embeddings=True
    ).astype("float32")

    index = faiss.IndexFlatIP(
        embeddings.shape[1]
    )

    index.add(embeddings)

    distances, indices = index.search(
        embeddings,
        min(top_k + 1, len(active_items))
    )

    edges = set()

    for i, (dists, idxs) in enumerate(
        zip(distances, indices)
    ):

        for dist, j in zip(dists, idxs):

            if i == j:
                continue

            if dist >= threshold:

                a = active_items[i]
                b = active_items[j]

                edges.add(
                    tuple(sorted((a, b)))
                )

    return edges


# ============================================================
# Generic syntactic candidate generation
# ============================================================

def syntactic_candidate_edges(
    active_items,
    threshold=0.60,
    num_perm=256
):

    if len(active_items) < 2:
        return set()

    lsh = MinHashLSH(
        threshold=threshold,
        num_perm=num_perm
    )

    minhashes = {}

    for i, item in enumerate(active_items):

        m = MinHash(
            num_perm=num_perm
        )

        for shingle in get_shingles(
            item,
            n=2
        ):
            m.update(
                shingle.encode("utf8")
            )

        key = f"e{i}"

        minhashes[key] = m

        lsh.insert(
            key,
            m
        )

    edges = set()

    for i, item in enumerate(active_items):

        key = f"e{i}"

        matches = lsh.query(
            minhashes[key]
        )

        for match in matches:

            j = int(match[1:])

            if i == j:
                continue

            a = active_items[i]
            b = active_items[j]

            edges.add(
                tuple(sorted((a, b)))
            )

    return edges


# ============================================================
# Generic candidate generation
# ============================================================

def get_candidate_edges(
    active_items,
    item_to_triples,
    semantic_threshold=0.85,
    syntactic_threshold=0.60
):

    semantic_edges = semantic_candidate_edges(
        active_items,
        item_to_triples,
        top_k=5,
        threshold=semantic_threshold
    )

    syntactic_edges = syntactic_candidate_edges(
        active_items,
        threshold=syntactic_threshold,
        num_perm=256
    )

    return semantic_edges | syntactic_edges


# ============================================================
# Entity canonicalization pass
# ============================================================

def canonicalize_entities(
    entity_uf,
    relation_uf,
    debug_decisions
):

    # Build current canonical representations
    entity_lookup, _ = build_canonical_lookup(
        entity_uf,
        entities
    )

    relation_lookup, _ = build_canonical_lookup(
        relation_uf,
        relations
    )

    canonical_triples = build_canonical_triples(
        entity_lookup,
        relation_lookup
    )

    entity_to_triples = build_entity_to_triples(
        canonical_triples
    )

    relation_to_triples = build_relation_to_triples(
        canonical_triples
    )

    (
        _,
        triple_embeddings,
        triple_to_idx
    ) = build_triple_embedding_index(
        entity_to_triples,
        relation_to_triples
    )

    active_entities = sorted(
        set(entity_lookup.values())
    )

    candidate_edges = get_candidate_edges(
        active_entities,
        entity_to_triples,
        semantic_threshold=0.85,
        syntactic_threshold=0.60
    )

    active_edges = [
        (a, b)
        for a, b in candidate_edges
        if entity_uf.find(a) != entity_uf.find(b)
    ]

    print(
        f"Entity candidate pairs: "
        f"{len(active_edges)}"
    )

    changed = False

    for a, b in active_edges:

        result = ask_entity_same(
            a,
            b,
            entity_to_triples,
            triple_embeddings,
            triple_to_idx,
            m=32,
            k=3
        )

        debug_decisions.append(result)

        if result["is_same"]:

            did_merge = entity_uf.union(
                a,
                b
            )

            if did_merge:

                changed = True

                print(
                    f"[ENTITY MERGE] "
                    f"{a} <-> {b}"
                )

                print(
                    f"Raw answer: "
                    f"{result['raw_answer']}"
                )

    return changed


# ============================================================
# Relation canonicalization pass
# ============================================================

def canonicalize_relations(
    entity_uf,
    relation_uf,
    debug_decisions
):

    # Build current canonical representations
    entity_lookup, _ = build_canonical_lookup(
        entity_uf,
        entities
    )

    relation_lookup, _ = build_canonical_lookup(
        relation_uf,
        relations
    )

    canonical_triples = build_canonical_triples(
        entity_lookup,
        relation_lookup
    )

    entity_to_triples = build_entity_to_triples(
        canonical_triples
    )

    relation_to_triples = build_relation_to_triples(
        canonical_triples
    )

    (
        _,
        triple_embeddings,
        triple_to_idx
    ) = build_triple_embedding_index(
        entity_to_triples,
        relation_to_triples
    )

    active_relations = sorted(
        set(relation_lookup.values())
    )

    candidate_edges = get_candidate_edges(
        active_relations,
        relation_to_triples,
        semantic_threshold=0.85,
        syntactic_threshold=0.60
    )

    active_edges = [
        (a, b)
        for a, b in candidate_edges
        if relation_uf.find(a) != relation_uf.find(b)
    ]

    print(
        f"Relation candidate pairs: "
        f"{len(active_edges)}"
    )

    changed = False

    for a, b in active_edges:

        result = ask_relation_same(
            a,
            b,
            relation_to_triples,
            triple_embeddings,
            triple_to_idx,
            m=32,
            k=3
        )

        debug_decisions.append(result)

        if result["is_same"]:

            did_merge = relation_uf.union(
                a,
                b
            )

            if did_merge:

                changed = True

                print(
                    f"[RELATION MERGE] "
                    f"{a} <-> {b}"
                )

                print(
                    f"Raw answer: "
                    f"{result['raw_answer']}"
                )

    return changed


# ============================================================
# Main alternating fixed-point loop
# ============================================================

def run_fixed_point(max_iterations=20):

    entity_uf = UnionFind(entities)
    relation_uf = UnionFind(relations)

    debug_decisions = []

    for iteration in range(
        1,
        max_iterations + 1
    ):

        print(
            f"\n"
            f"============================================================"
        )

        print(
            f"FIXED-POINT ITERATION {iteration}"
        )

        print(
            f"============================================================"
        )

        # ----------------------------------------------------
        # 1. Entity canonicalization
        # ----------------------------------------------------

        print("\n--- Entity canonicalization ---")

        entity_changed = canonicalize_entities(
            entity_uf,
            relation_uf,
            debug_decisions
        )

        # ----------------------------------------------------
        # 2. Relation canonicalization
        # ----------------------------------------------------

        print("\n--- Relation canonicalization ---")

        relation_changed = canonicalize_relations(
            entity_uf,
            relation_uf,
            debug_decisions
        )

        # ----------------------------------------------------
        # Fixed-point test
        # ----------------------------------------------------

        if not entity_changed and not relation_changed:

            print(
                "\nFixed point reached."
            )

            break

        print(
            f"\nIteration {iteration} changed:"
        )

        print(
            f"  Entities : {entity_changed}"
        )

        print(
            f"  Relations: {relation_changed}"
        )

    else:

        print(
            "\nMaximum number of iterations reached."
        )

    # ========================================================
    # Final canonical mappings
    # ========================================================

    entity_lookup, entity_groups = (
        build_canonical_lookup(
            entity_uf,
            entities
        )
    )

    relation_lookup, relation_groups = (
        build_canonical_lookup(
            relation_uf,
            relations
        )
    )

    merged_entities = {
        root: members
        for root, members in entity_groups.items()
        if len(members) > 1
    }

    merged_relations = {
        root: members
        for root, members in relation_groups.items()
        if len(members) > 1
    }

    output = {
        "entity_canonical_lookup": entity_lookup,
        "relation_canonical_lookup": relation_lookup,

        "merged_entity_groups": merged_entities,
        "merged_relation_groups": merged_relations,

        "debug_decisions": debug_decisions,
    }

    with open(
        "entity_relation_canonicalization_fixed_point.json",
        "w",
        encoding="utf-8"
    ) as f:

        json.dump(
            output,
            f,
            indent=2,
            ensure_ascii=False
        )

    return output


# ============================================================
# Entry point
# ============================================================

if __name__ == "__main__":
    run_fixed_point(
        max_iterations=20
    )