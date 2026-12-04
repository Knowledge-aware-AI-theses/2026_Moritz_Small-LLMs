import os
import sys
import logging
import random
import json
from collections import defaultdict
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
import faiss
from datasketch import MinHash, MinHashLSH
from transformers import AutoTokenizer, AutoModelForCausalLM

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    handlers=[logging.StreamHandler(sys.stdout), logging.FileHandler("pipeline_hpc.log")]
)

logging.info("Loading model and tokenizer...")
model_name = "allenai/OLMo-2-0425-1B-Instruct"
tokenizer = AutoTokenizer.from_pretrained(model_name)
tokenizer.padding_side = "left" 
if tokenizer.pad_token_id is None:
    tokenizer.pad_token_id = tokenizer.eos_token_id
model = AutoModelForCausalLM.from_pretrained(model_name, torch_dtype=torch.float16 if torch.cuda.is_available() else torch.float32)
device = "cuda" if torch.cuda.is_available() else "cpu"
model.to(device)
model.eval()

YES_TOKEN_ID = tokenizer.encode(" yes", add_special_tokens=False)[0]
NO_TOKEN_ID = tokenizer.encode(" no", add_special_tokens=False)[0]

class UnionFind:
    def __init__(self, elements):
        self.parent = {el: el for el in elements}
    def find(self, x):
        path = []
        while self.parent[x] != x:
            path.append(x)
            x = self.parent[x]
        for node in path:
            self.parent[node] = x
        return x
    def union(self, a, b):
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            self.parent[rb] = ra

def extract_dense_embeddings(texts, batch_size=32):
    """Generates normalized pool embedding vectors using CausalLM backbone hidden states."""
    all_embeddings = []
    for i in range(0, len(texts), batch_size):
        batch = texts[i:i+batch_size]
        inputs = tokenizer(batch, return_tensors="pt", padding=True, truncation=True, max_length=128).to(device)
        with torch.no_grad():
            outputs = model(**inputs, output_hidden_states=True)
        # Target the absolute last hidden layer block
        hidden = outputs.hidden_states[-1] 
        mask = inputs['attention_mask'].unsqueeze(-1)
        pooled = (hidden * mask).sum(dim=1) / mask.sum(dim=1)
        pooled = F.normalize(pooled, p=2, dim=-1)
        all_embeddings.append(pooled.cpu().numpy())
    return np.vstack(all_embeddings).astype("float32")

def get_candidate_edges(items, item_strings, lsh_threshold=0.6, knn=5):
    """Combines LSH MinHash and FAISS indexing to find lexical/semantic similarities quickly."""
    edges = set()
    n = len(items)
    if n <= 1:
        return edges

    lsh = MinHashLSH(threshold=lsh_threshold, num_perm=128)
    minhashes = []
    for idx, s in enumerate(item_strings):
        m = MinHash(num_perm=128)
        shingles = set(s[i:i+2] for i in range(len(s) - 1))
        for sh in shingles:
            m.update(sh.encode("utf8"))
        lsh.insert(f"i{idx}", m)
        minhashes.append(m)

    for idx, m in enumerate(minhashes):
        for neighbor in lsh.query(m):
            n_idx = int(neighbor[1:])
            if idx != n_idx:
                edges.add(tuple(sorted((items[idx], items[n_idx]))))

    vectors = extract_dense_embeddings(item_strings)
    faiss.normalize_L2(vectors)
    dim = vectors.shape[1]
    index = faiss.IndexHNSWFlat(dim, 32)
    index.add(vectors)
    
    k_val = min(knn, n)
    _, I = index.search(vectors, k_val)
    for i in range(n):
        for j in I[i]:
            if j != -1 and i != j:
                edges.add(tuple(sorted((items[i], items[j]))))
                
    return edges

def ask_relation_oracle(rel_a, rel_b):
    messages = [
        {
            "role": "user",
            "content": f"Do these two relations have the exact same meaning?\n\nRelation A: {rel_a}\nRelation B: {rel_b}\n\nAnswer strictly with 'yes' or 'no'."
        }
    ]
    prompt = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    return run_inference(prompt)

def ask_entity_oracle(ent_a, features_a, ent_b, features_b):
    feat_str_a = " ".join([f"{p} -> {o}" for p, o in features_a[:4]])
    feat_str_b = " ".join([f"{p} -> {o}" for p, o in features_b[:4]])
    messages = [
        {
            "role": "user",
            "content": f"Are these two entities the same real-world entity?\n\nEntity A: {ent_a} Context: {feat_str_a}\nEntity B: {ent_b} Context: {feat_str_b}\n\nAnswer strictly with 'yes' or 'no'."
        }
    ]
    prompt = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    return run_inference(prompt)

def run_inference(prompt):
    inputs = tokenizer(prompt, return_tensors="pt", add_special_tokens=False).to(device)
    with torch.no_grad():
        outputs = model(**inputs)
    logits = outputs.logits[0, -1, :]
    return logits[YES_TOKEN_ID].item() > logits[NO_TOKEN_ID].item()

def build_canonical_structures(uf, initial_counts):
    """Compiles mapping lists and resolves the canonical form based on frequency."""
    cluster_groups = defaultdict(list)
    for original_node in uf.parent.keys():
        root = uf.find(original_node)
        cluster_groups[root].append(original_node)
        
    merged_with_dict = {}
    canonical_lookup = {}
    
    for root, members in cluster_groups.items():
        # Canonical choice is decided by highest raw baseline frequency
        canonical_choice = max(members, key=lambda x: initial_counts.get(x, 0))
        for member in members:
            merged_with_dict[member] = members
            canonical_lookup[member] = canonical_choice
            
    return merged_with_dict, canonical_lookup

def run_pipeline(data_path):
    df = pd.read_json(data_path, lines=True)
    
    initial_rel_counts = df["predicate"].value_counts().to_dict()
    all_ents = set(df["subject"].tolist() + df["object"].tolist())
    initial_ent_counts = defaultdict(int)
    for _, r in df.iterrows():
        initial_ent_counts[r["subject"]] += 1
        initial_ent_counts[r["object"]] += 1

    rel_uf = UnionFind(list(initial_rel_counts.keys()))
    ent_uf = UnionFind(list(all_ents))

    iteration = 0
    while True:
        iteration += 1
        logging.info(f"=== Starting Optimization Convergence Loop: Iteration {iteration} ===")
        any_changes = False

        rel_merged, rel_lookup = build_canonical_structures(rel_uf, initial_rel_counts)
        unique_relations = list(set(rel_lookup.values()))
        logging.info(f"Evaluating {len(unique_relations)} unique schema relations...")
        
        rel_candidate_edges = get_candidate_edges(unique_relations, unique_relations)
        for rel_a, rel_b in rel_candidate_edges:
            if rel_uf.find(rel_a) != rel_uf.find(rel_b):
                if ask_relation_oracle(rel_a, rel_b):
                    logging.info(f"[MERGE RELATION] '{rel_a}' <---> '{rel_b}'")
                    rel_uf.union(rel_a, rel_b)
                    any_changes = True

        rel_merged, rel_lookup = build_canonical_structures(rel_uf, initial_rel_counts)

        ent_merged, ent_lookup = build_canonical_structures(ent_uf, initial_ent_counts)
        unique_entities = list(set(ent_lookup.values()))
        logging.info(f"Evaluating {len(unique_entities)} active context entities...")

        entity_features = defaultdict(list)
        for _, row in df.iterrows():
            c_sub = ent_lookup[row["subject"]]
            c_obj = ent_lookup[row["object"]]
            c_pred = rel_lookup[row["predicate"]]
            entity_features[c_sub].append((c_pred, c_obj))
            entity_features[c_obj].append((f"inverse_{c_pred}", c_sub))

        ent_strings = []
        for ent in unique_entities:
            feat_list = [f"{p}->{o}" for p, o in entity_features[ent][:3]]
            ent_strings.append(f"{ent} context: " + " ".join(feat_list))

        ent_candidate_edges = get_candidate_edges(unique_entities, ent_strings)
        for ent_a, ent_b in ent_candidate_edges:
            if ent_uf.find(ent_a) != ent_uf.find(ent_b):
                if ask_entity_oracle(ent_a, entity_features[ent_a], ent_b, entity_features[ent_b]):
                    logging.info(f"[MERGE ENTITY] '{ent_a}' <---> '{ent_b}'")
                    ent_uf.union(ent_a, ent_b)
                    any_changes = True

        if not any_changes:
            logging.info(f"Fixed-point reached successfully after {iteration} execution intervals.")
            break

    final_rel_merged, final_rel_canonical = build_canonical_structures(rel_uf, initial_rel_counts)
    final_ent_merged, final_ent_canonical = build_canonical_structures(ent_uf, initial_ent_counts)

    output_payload = {
        "relations": {
            "canonical_lookup": final_rel_canonical,
            "merged_groups": final_rel_merged
        },
        "entities": {
            "canonical_lookup": final_ent_canonical,
            "merged_groups": final_ent_merged
        }
    }

    with open("canonicalization_mappings.json", "w", encoding="utf-8") as f:
        json.dump(output_payload, f, indent=4, ensure_ascii=False)
        
    logging.info("Processing complete. Final results saved to canonicalization_mappings.json")

if __name__ == "__main__":
    run_pipeline("cleaned_triples.jsonl")