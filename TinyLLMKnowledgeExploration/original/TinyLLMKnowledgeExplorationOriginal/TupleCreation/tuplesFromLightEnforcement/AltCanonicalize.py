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
from scipy import stats
from datasketch import MinHash, MinHashLSH
from transformers import AutoTokenizer, AutoModelForCausalLM
import time

# --- Logging Configuration ---
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    handlers=[logging.StreamHandler(sys.stdout), logging.FileHandler("pipeline_hpc.log")]
)

logging.info("Checking hardware environments...")
device = "cuda" if torch.cuda.is_available() else "cpu"
if device == "cuda":
    logging.info(f"==> ACTIVE HARDWARE ACCELERATION: GPU detected. Device Name: {torch.cuda.get_device_name(0)}")
else:
    logging.warning("==> WARNING: No CUDA GPU available. Falling back to CPU.")

# --- Environment & Model Setup ---
logging.info("Loading model and tokenizer...")
model_name = "allenai/OLMo-2-0425-1B-Instruct"
tokenizer = AutoTokenizer.from_pretrained(model_name)
tokenizer.padding_side = "left" 
if tokenizer.pad_token_id is None:
    tokenizer.pad_token_id = tokenizer.eos_token_id

model = AutoModelForCausalLM.from_pretrained(
    model_name, 
    torch_dtype=torch.float16 if torch.cuda.is_available() else torch.float32
)
model.to(device)
model.eval()

# --- Graph / Clustering Helpers ---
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

# --- Embedding Extraction Mechanics ---
def extract_dense_embeddings(texts, batch_size=32):
    """Generates normalized pool embedding vectors using CausalLM backbone hidden states."""
    all_embeddings = []
    for i in range(0, len(texts), batch_size):
        batch = texts[i:i+batch_size]
        inputs = tokenizer(batch, return_tensors="pt", padding=True, truncation=True, max_length=128).to(device)
        with torch.no_grad():
            outputs = model(**inputs, output_hidden_states=True)
        hidden = outputs.hidden_states[-1] 
        mask = inputs['attention_mask'].unsqueeze(-1)
        pooled = (hidden * mask).sum(dim=1) / mask.sum(dim=1)
        pooled = F.normalize(pooled, p=2, dim=-1)
        all_embeddings.append(pooled.cpu().numpy())
    return np.vstack(all_embeddings).astype("float32")

def get_span_from_padded_hidden(hidden_sequence, input_ids, target_span, tokenizer):
    """Helper to locate span sequences inside a left-padded model output tensor."""
    span_ids = tokenizer(target_span, add_special_tokens=False)["input_ids"]
    seq_ids = input_ids.tolist()
    
    span_len = len(span_ids)
    start_idx = -1
    # Scanning sequence backwards to avoid pad token space matches
    for i in range(len(seq_ids) - span_len + 1):
        if seq_ids[i : i + span_len] == span_ids:
            start_idx = i
            break
            
    if start_idx == -1:
        raise ValueError("Span not found.")
        
    span_hidden = hidden_sequence[start_idx : start_idx + span_len]
    return F.normalize(span_hidden.mean(dim=0), p=2, dim=-1)

def batch_evaluate_all_edges(candidate_edges, data, model, tokenizer, batch_size=32, is_relation=False, horizon=3):
    """
    Stitches all counterfactual candidate evaluations together into single 
    forward-pass blocks instead of performing individual element evaluations.
    """
    task_queue = []
    edge_results = defaultdict(list)
    
    if not candidate_edges:
        return edge_results

    # --- Step 1: Pre-build lookup dictionaries to remove Pandas O(N) overhead ---
    if is_relation:
        rel_to_triples = defaultdict(list)
        for _, row in data.iterrows():
            rel_to_triples[row["predicate"]].append(row.to_dict())
    else:
        ent_to_triples = defaultdict(list)
        for _, row in data.iterrows():
            row_dict = row.to_dict()
            if row["subject"]: ent_to_triples[row["subject"]].append(row_dict)
            if row["object"]: ent_to_triples[row["object"]].append(row_dict)

    # Helper definitions matching your original pipeline logic context rules
    def get_rel_walks(rel):
        triples = rel_to_triples[rel]
        n = len(triples)
        return [([triples[(i-k-1)%n] for k in range(min(horizon-1, n-1))][::-1], triples[i]) for i in range(n)]

    def get_ent_walks(ent):
        triples = ent_to_triples[ent]
        n = len(triples)
        return [([triples[(i-k-1)%n] for k in range(min(horizon-1, n-1))][::-1], triples[i]) for i in range(n)]

    # --- Step 2: Flatten Structural String Processing (CPU Tasks) ---
    for (item_a, item_b) in candidate_edges:
        if is_relation:
            walks_a = get_rel_walks(item_a)
            walks_b = get_rel_walks(item_b)
            
            # Sub A into B's Neighborhood
            for hist, new in walks_a:
                orig_hist = " ".join([f"{r['subject']} {r['predicate']} {r['object']}." for r in hist]) + " " if hist else ""
                sub_hist = " ".join([f"{r['subject']} {item_b if r['predicate'] == item_a else r['predicate']} {r['object']}." for r in hist]) + " " if hist else ""
                task_queue.append({
                    "edge": (item_a, item_b),
                    "orig": f"{orig_hist}{new['subject']} {new['predicate']} {new['object']}.",
                    "sub": f"{sub_hist}{new['subject']} {item_b} {new['object']}.",
                    "span": str(new["object"])
                })
            # Sub B into A's Neighborhood
            for hist, new in walks_b:
                orig_hist = " ".join([f"{r['subject']} {r['predicate']} {r['object']}." for r in hist]) + " " if hist else ""
                sub_hist = " ".join([f"{r['subject']} {item_a if r['predicate'] == item_b else r['predicate']} {r['object']}." for r in hist]) + " " if hist else ""
                task_queue.append({
                    "edge": (item_a, item_b),
                    "orig": f"{orig_hist}{new['subject']} {new['predicate']} {new['object']}.",
                    "sub": f"{sub_hist}{new['subject']} {item_a} {new['object']}.",
                    "span": str(new["object"])
                })
        else:
            walks_a = get_ent_walks(item_a)
            walks_b = get_ent_walks(item_b)
            
            # Entity Scenario A into B
            for hist, new in walks_a:
                orig_hist = " ".join([f"{r['subject']} {r['predicate']} {r['object']}." for r in hist]) + " " if hist else ""
                sub_hist = " ".join([f"{item_b if r['subject'] == item_a else r['subject']} {r['predicate']} {item_b if r['object'] == item_a else r['object']}." for r in hist]) + " " if hist else ""
                
                if new["object"] == item_a:
                    t_span = f"relation {new['predicate']} with {new['subject']}"
                    orig_ctx = f"{orig_hist}{new['object']} is the target of the {t_span}."
                    sub_ctx = f"{sub_hist}{item_b} is the target of the {t_span}."
                else:
                    t_span = f"{new['predicate']} {new['object']}"
                    s_sub = item_b if new['subject'] == item_a else new['subject']
                    orig_ctx = f"{orig_hist}{new['subject']} {t_span}."
                    sub_ctx = f"{sub_hist}{s_sub} {t_span}."
                task_queue.append({"edge": (item_a, item_b), "orig": orig_ctx, "sub": sub_ctx, "span": t_span})

            # Entity Scenario B into A
            for hist, new in walks_b:
                orig_hist = " ".join([f"{r['subject']} {r['predicate']} {r['object']}." for r in hist]) + " " if hist else ""
                sub_hist = " ".join([f"{item_a if r['subject'] == item_b else r['subject']} {r['predicate']} {item_a if r['object'] == item_b else r['object']}." for r in hist]) + " " if hist else ""
                
                if new["object"] == item_b:
                    t_span = f"relation {new['predicate']} with {new['subject']}"
                    orig_ctx = f"{orig_hist}{new['object']} is the target of the {t_span}."
                    sub_ctx = f"{sub_hist}{item_a} is the target of the {t_span}."
                else:
                    t_span = f"{new['predicate']} {new['object']}"
                    s_sub = item_a if new['subject'] == item_b else new['subject']
                    orig_ctx = f"{orig_hist}{new['subject']} {t_span}."
                    sub_ctx = f"{sub_hist}{s_sub} {t_span}."
                task_queue.append({"edge": (item_a, item_b), "orig": orig_ctx, "sub": sub_ctx, "span": t_span})

    if not task_queue:
        return edge_results

    # --- Step 3: High-Velocity Vectorized Batch Inference Loop ---
    for idx in range(0, len(task_queue), batch_size):
        batch = task_queue[idx : idx + batch_size]
        orig_texts = [t["orig"] for t in batch]
        sub_texts = [t["sub"] for t in batch]
        
        inputs_orig = tokenizer(orig_texts, return_tensors="pt", padding=True).to(device)
        inputs_sub = tokenizer(sub_texts, return_tensors="pt", padding=True).to(device)
        
        with torch.no_grad():
            out_orig = model(**inputs_orig, output_hidden_states=True).hidden_states[-1]
            out_sub = model(**inputs_sub, output_hidden_states=True).hidden_states[-1]
            
        for b_i, task in enumerate(batch):
            try:
                emb_o = get_span_from_padded_hidden(out_orig[b_i], inputs_orig["input_ids"][b_i], task["span"], tokenizer)
                emb_s = get_span_from_padded_hidden(out_sub[b_i], inputs_sub["input_ids"][b_i], task["span"], tokenizer)
                sim = torch.dot(emb_o, emb_s).item()
                edge_results[task["edge"]].append(sim)
            except ValueError:
                continue
                
    return edge_results

# --- Candidate Generation ---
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

def summarize_scores(scores, confidence=0.95):
    if not scores:
        return {"mean": None, "std": 0.0, "ci_lower": None, "n": 0}
    if len(scores) < 2:
        return {
            "mean": scores[0],
            "std": 0.0,
            "ci_lower": scores[0],
            "n": len(scores)
        }
    
    n = len(scores)
    mean = np.mean(scores)
    std = np.std(scores, ddof=1)
    ci_lower = stats.t.interval(confidence, df=n-1, loc=mean, scale=stats.sem(scores))[0]
    
    return {
        "mean": mean,
        "std": std,
        "ci_lower": ci_lower,
        "n": n
    }

# --- Canonical Core Output Compilers ---
def build_canonical_structures(uf, initial_counts):
    cluster_groups = defaultdict(list)
    for original_node in uf.parent.keys():
        root = uf.find(original_node)
        cluster_groups[root].append(original_node)
        
    merged_with_dict = {}
    canonical_lookup = {}
    
    for root, members in cluster_groups.items():
        canonical_choice = max(members, key=lambda x: initial_counts.get(x, 0))
        for member in members:
            merged_with_dict[member] = members
            canonical_lookup[member] = canonical_choice
            
    return merged_with_dict, canonical_lookup

# --- Main Convergence Pipeline Loop ---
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

        # --- 1. Evaluate Relations ---
        _, rel_lookup = build_canonical_structures(rel_uf, initial_rel_counts)
        unique_relations = list(set(rel_lookup.values()))
        logging.info(f"Evaluating {len(unique_relations)} unique schema relations...")
        
        rel_candidate_edges = get_candidate_edges(unique_relations, unique_relations)
        active_rel_edges = [edge for edge in rel_candidate_edges if rel_uf.find(edge[0]) != rel_uf.find(edge[1])]
        total_rel_edges = len(active_rel_edges)
        logging.info(f"Found {total_rel_edges} unmerged active relation pairs to score.")

        if total_rel_edges > 0:
            rel_start_time = time.time()
            # Batch call triggers everything instantly across the full candidate corpus
            rel_batch_scores = batch_evaluate_all_edges(active_rel_edges, df, model, tokenizer, batch_size=32, is_relation=True)
            
            for (rel_a, rel_b), scores in rel_batch_scores.items():
                res = summarize_scores(scores)
                if res and res["ci_lower"] is not None and res["ci_lower"] > 0.9:
                    logging.info(f"[MERGE RELATION] '{rel_a}' <---> '{rel_b}' (Score: {res['ci_lower']:.4f})")
                    rel_uf.union(rel_a, rel_b)
                    any_changes = True
            
            elapsed = time.time() - rel_start_time
            items_per_min = (total_rel_edges / elapsed) * 60 if elapsed > 0 else 0
            logging.info(f"-> [Finished] Relations Sweep | Execution Rate: {items_per_min:.2f} pairs/min")

        _, rel_lookup = build_canonical_structures(rel_uf, initial_rel_counts)

        # --- 2. Evaluate Entities ---
        _, ent_lookup = build_canonical_structures(ent_uf, initial_ent_counts)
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
        active_ent_edges = [edge for edge in ent_candidate_edges if ent_uf.find(edge[0]) != ent_uf.find(edge[1])]
        total_ent_edges = len(active_ent_edges)
        logging.info(f"Found {total_ent_edges} unmerged active entity pairs to score via counterfactual substitution.")

        if total_ent_edges > 0:
            ent_start_time = time.time()
            ent_batch_scores = batch_evaluate_all_edges(active_ent_edges, df, model, tokenizer, batch_size=32, is_relation=False)
            
            for (ent_a, ent_b), scores in ent_batch_scores.items():
                res = summarize_scores(scores)
                if res and res["ci_lower"] is not None and res["ci_lower"] > 0.9:
                    logging.info(f"[MERGE ENTITY] '{ent_a}' <---> '{ent_b}' (Score: {res['ci_lower']:.4f})")
                    ent_uf.union(ent_a, ent_b)
                    any_changes = True
                    
            elapsed = time.time() - ent_start_time
            items_per_min = (total_ent_edges / elapsed) * 60 if elapsed > 0 else 0
            logging.info(f"-> [Finished] Entities Sweep | Execution Rate: {items_per_min:.2f} pairs/min")

        if not any_changes:
            logging.info(f"Fixed-point reached successfully after {iteration} execution intervals.")
            break

    final_rel_merged, final_rel_canonical = build_canonical_structures(rel_uf, initial_rel_counts)
    final_ent_merged, final_ent_canonical = build_canonical_structures(ent_uf, initial_ent_counts)

    output_payload = {
        "relations": {"canonical_lookup": final_rel_canonical, "merged_groups": final_rel_merged},
        "entities": {"canonical_lookup": final_ent_canonical, "merged_groups": final_ent_merged}
    }

    with open("canonicalization_mappings.json", "w", encoding="utf-8") as f:
        json.dump(output_payload, f, indent=4, ensure_ascii=False)
        
    logging.info("Processing complete. Final results saved to canonicalization_mappings.json")

if __name__ == "__main__":
    run_pipeline("cleaned_triples.jsonl")