"""
03_build_semantic.py
Phase 1.3: Generate/load document-level embeddings, project entity positions,
build GPU-accelerated k-NN Semantic Graph, and extract Leiden community structure.
Consumes: doc_contexts.json
"""

import os
import json
import torch
import numpy as np
import pandas as pd
from tqdm import tqdm
from sentence_transformers import SentenceTransformer
import igraph as ig
import leidenalg

OUTPUT_DIR = "./entity_extraction_output"
EMBEDDING_MODEL = "BAAI/bge-large-en-v1.5"
K_NEIGHBORS = 15
GPU_BATCH_SIZE = 1_000  # Safe batch size for 8GB VRAM (RTX 3070)

def main():
    doc_json_path = os.path.join(OUTPUT_DIR, "doc_contexts.json")
    embed_npy_path = os.path.join(OUTPUT_DIR, "doc_embeddings.npy")
    
    if not os.path.exists(doc_json_path):
        raise FileNotFoundError(f"Run script 01_extract_entities.py first! Missing {doc_json_path}")
    
    with open(doc_json_path, "r") as f:
        doc_contexts = json.load(f)

    # 1. Embed documents OR load cached embeddings from disk
    if os.path.exists(embed_npy_path):
        print(f"[+] Found cached embeddings at {embed_npy_path}! Loading from disk...")
        doc_embeddings = np.load(embed_npy_path)
    else:
        device = "cuda" if torch.cuda.is_available() else "cpu"
        print(f"[+] Using device: {device}")
        print(f"[+] Loading Embedding Model: {EMBEDDING_MODEL}")
        model = SentenceTransformer(EMBEDDING_MODEL, device=device)

        texts = [doc["text"] for doc in doc_contexts]
        print(f"[+] Computing embeddings for {len(texts)} documents...")
        doc_embeddings = model.encode(texts, batch_size=64, show_progress_bar=True, normalize_embeddings=True)
        
        np.save(embed_npy_path, doc_embeddings)
        print(f"[✓] Cached document embeddings to {embed_npy_path}")

    # Index mapping for fast slicing
    doc_id_to_idx = {doc["doc_id"]: idx for idx, doc in enumerate(doc_contexts)}

    # 2. Build Entity to Document Index Mapping
    print("[+] Mapping entities to document indices...")
    entity_to_doc_indices = {}
    for doc in doc_contexts:
        did = doc["doc_id"]
        d_idx = doc_id_to_idx[did]
        for ent in doc["unique_entities"]:
            if ent not in entity_to_doc_indices:
                entity_to_doc_indices[ent] = []
            entity_to_doc_indices[ent].append(d_idx)

    unique_entities = list(entity_to_doc_indices.keys())
    num_entities = len(unique_entities)
    embed_dim = doc_embeddings.shape[1]
    
    print(f"[+] Computing centroid embeddings for {num_entities} unique entities...")
    
    # Vectorized centroid calculation using NumPy slicing
    entity_embeddings = np.zeros((num_entities, embed_dim), dtype=np.float32)
    for idx, ent in enumerate(tqdm(unique_entities, desc="[+] Aggregating Centroids")):
        assoc_indices = entity_to_doc_indices[ent]
        embeds = doc_embeddings[assoc_indices]
        centroid = np.mean(embeds, axis=0)
        norm = np.linalg.norm(centroid)
        entity_embeddings[idx] = centroid / norm if norm > 0 else centroid

    # 3. Memory-Efficient GPU k-NN Graph Search
    print(f"[+] Building {K_NEIGHBORS}-NN Semantic Graph on GPU (Batch Size: {GPU_BATCH_SIZE})...")
    
    cpu_embeddings = torch.from_numpy(entity_embeddings).float()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    # Transpose target matrix on GPU once
    gpu_targets = cpu_embeddings.to(device).T

    edges = []
    weights = []

    for start_idx in tqdm(range(0, num_entities, GPU_BATCH_SIZE), desc="[+] GPU k-NN Search"):
        end_idx = min(start_idx + GPU_BATCH_SIZE, num_entities)
        
        batch = cpu_embeddings[start_idx:end_idx].to(device)
        sim_matrix = torch.matmul(batch, gpu_targets)
        
        top_sims, top_indices = torch.topk(sim_matrix, k=K_NEIGHBORS + 1, dim=-1)
        
        top_sims = top_sims.cpu().numpy()
        top_indices = top_indices.cpu().numpy()
        
        for row_idx in range(end_idx - start_idx):
            global_i = start_idx + row_idx
            for k in range(1, K_NEIGHBORS + 1):  # Skip self-loop at k=0
                global_j = int(top_indices[row_idx, k])
                sim_val = float(top_sims[row_idx, k])
                
                if sim_val > 0:
                    edges.append((global_i, global_j))
                    weights.append(sim_val)

    del gpu_targets
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    # 4. Leiden Community Detection
    print("[+] Running Leiden Algorithm on Semantic Graph...")
    g_ig = ig.Graph(n=num_entities, edges=edges, edge_attrs={'weight': weights}, directed=False)
    g_ig = g_ig.simplify(combine_edges=max)

    partition = leidenalg.find_partition(
        g_ig,
        leidenalg.ModularityVertexPartition,
        weights='weight'
    )

    node_community_map = {unique_entities[idx]: community for idx, community in enumerate(partition.membership)}

    # Save Output
    semantic_graph_data = {
        "nodes": unique_entities,
        "edges": [{"source": unique_entities[u], "target": unique_entities[v], "weight": w} 
                  for (u, v), w in zip(edges, weights)],
        "communities": node_community_map,
        "num_components": len(g_ig.connected_components())
    }

    out_file = os.path.join(OUTPUT_DIR, "semantic_knn_graph.json")
    with open(out_file, "w") as f:
        json.dump(semantic_graph_data, f)

    print(f"[✓] Semantic Graph built successfully.")
    print(f"    - Unique Entity Nodes: {len(unique_entities)}")
    print(f"    - Connected Components: {semantic_graph_data['num_components']}")
    print(f"    - Leiden Communities:   {len(set(partition.membership))}")
    print(f"    - Saved Output to:      {out_file}")

if __name__ == "__main__":
    main()