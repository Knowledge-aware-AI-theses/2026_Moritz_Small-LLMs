import os
import json
import gc
import torch
import numpy as np
from tqdm import tqdm
from transformers import AutoTokenizer, AutoModelForMaskedLM
import igraph as ig
import leidenalg

OUTPUT_DIR = "./entity_extraction_output"
MODEL_NAME = "BabyLM-community/babylm-baseline-100m-gpt-bert-mixed"
K_NEIGHBORS = 15
GPU_BATCH_SIZE = 5000   # Raised: 768-dim easily allows 8k batch size on 8GB VRAM
ENCODE_BATCH_SIZE = 128  
MAX_SEQ_LENGTH = 512
POOLING = "mean"         # "mean" or "cls"


def mean_pooling(last_hidden_state, attention_mask):
    """Performs mean pooling over token dimension (dim=1)."""
    input_mask_expanded = attention_mask.unsqueeze(-1).expand(last_hidden_state.size()).float()
    sum_embeddings = torch.sum(last_hidden_state * input_mask_expanded, dim=1)
    sum_mask = torch.clamp(input_mask_expanded.sum(dim=1), min=1e-9)
    return sum_embeddings / sum_mask


def get_backbone(model):
    for attr in ("model", "bert", "roberta"):
        if hasattr(model, attr):
            return getattr(model, attr)
    return model


@torch.inference_mode()
def compute_document_embeddings(texts, tokenizer, model, device, pooling_mode="mean"):
    embeddings_list = []
    encoder = get_backbone(model)
    hidden_size = model.config.hidden_size

    for i in tqdm(range(0, len(texts), ENCODE_BATCH_SIZE), desc=f"[+] Encoding ({pooling_mode})"):
        batch_texts = texts[i: i + ENCODE_BATCH_SIZE]

        encoded = tokenizer(
            batch_texts,
            padding=True,
            truncation=True,
            max_length=MAX_SEQ_LENGTH,
            return_tensors="pt"
        ).to(device)

        with torch.amp.autocast("cuda"):
            outputs = encoder(**encoded)

            if hasattr(outputs, "last_hidden_state"):
                last_hidden_state = outputs.last_hidden_state
            elif isinstance(outputs, (tuple, list)):
                last_hidden_state = outputs[0]
            else:
                last_hidden_state = outputs

            # Compute ONLY the requested pooling strategy to save compute/memory
            if pooling_mode == "mean":
                pooled = mean_pooling(last_hidden_state, encoded['attention_mask'])
            else:
                pooled = last_hidden_state[:, 0, :]

            pooled = torch.nn.functional.normalize(pooled, p=2, dim=1)

        embeddings_list.append(pooled.float().cpu().numpy())

    return np.vstack(embeddings_list)


def main():
    doc_json_path = os.path.join(OUTPUT_DIR, "doc_contexts.json")
    embed_path = os.path.join(OUTPUT_DIR, f"doc_embeddings_babylm_bert_{POOLING}.npy")

    if not os.path.exists(doc_json_path):
        raise FileNotFoundError(f"Run script 01_extract_entities.py first! Missing {doc_json_path}")

    with open(doc_json_path, "r") as f:
        doc_contexts = json.load(f)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[+] Using device: {device}")

    print(f"[+] Loading Transformer Model & Tokenizer: {MODEL_NAME}")
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME, trust_remote_code=True)
    model = AutoModelForMaskedLM.from_pretrained(
        MODEL_NAME,
        trust_remote_code=True
    ).to(device)
    model.eval()
    hidden_size = model.config.hidden_size
    print(f"[+] Confirmed hidden_size={hidden_size} (backbone: {type(get_backbone(model)).__name__})")

    # 1. Embed documents OR load cached embeddings from disk
    doc_embeddings = None

    if os.path.exists(embed_path):
        print(f"[+] Found cached BabyLM-BERT ({POOLING}) embeddings! Loading from disk...")
        doc_embeddings = np.load(embed_path)

        if doc_embeddings.shape[1] != hidden_size:
            print(f"[!] Warning: cached embeddings have invalid dim {doc_embeddings.shape[1]}. Recomputing...")
            os.remove(embed_path)
            doc_embeddings = None

    if doc_embeddings is None:
        texts = [doc["text"] for doc in doc_contexts]
        print(f"[+] Computing embeddings for {len(texts)} documents...")
        doc_embeddings = compute_document_embeddings(texts, tokenizer, model, device, pooling_mode=POOLING)

        np.save(embed_path, doc_embeddings)
        print(f"[✓] Cached {POOLING}-pooled embeddings to {embed_path}")

    del model, tokenizer
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    gc.collect()

    print(f"[+] Document Embeddings Matrix Shape: {doc_embeddings.shape}")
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

    print(f"[+] Computing centroid embeddings for {num_entities} unique entities (Dim: {embed_dim})...")

    entity_embeddings = np.zeros((num_entities, embed_dim), dtype=np.float32)
    for idx, ent in enumerate(tqdm(unique_entities, desc="[+] Aggregating Centroids")):
        assoc_indices = entity_to_doc_indices[ent]
        embeds = doc_embeddings[assoc_indices]
        centroid = np.mean(embeds, axis=0)
        norm = np.linalg.norm(centroid)
        entity_embeddings[idx] = centroid / norm if norm > 0 else centroid

    del doc_embeddings, entity_to_doc_indices
    gc.collect()

    # 3. Memory-Efficient GPU k-NN Graph Search
    print(f"[+] Building {K_NEIGHBORS}-NN Semantic Graph on GPU (Batch Size: {GPU_BATCH_SIZE})...")

    cpu_embeddings = torch.from_numpy(entity_embeddings).float()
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
            for k in range(1, K_NEIGHBORS + 1):
                global_j = int(top_indices[row_idx, k])
                sim_val = float(top_sims[row_idx, k])

                if sim_val > 0:
                    edges.append((global_i, global_j))
                    weights.append(sim_val)

    del gpu_targets, cpu_embeddings, entity_embeddings
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    gc.collect()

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

    semantic_graph_data = {
        "pooling": POOLING,
        "nodes": unique_entities,
        "edges": [{"source": unique_entities[u], "target": unique_entities[v], "weight": w}
                  for (u, v), w in zip(edges, weights)],
        "communities": node_community_map,
        "num_components": len(g_ig.connected_components())
    }

    out_file = os.path.join(OUTPUT_DIR, f"semantic_knn_graph_babylm_bert_{POOLING}.json")
    with open(out_file, "w") as f:
        json.dump(semantic_graph_data, f)

    print(f"[✓] BabyLM-BERT Semantic Graph built successfully.")
    print(f"    - Pooling:              {POOLING}")
    print(f"    - Unique Entity Nodes:  {len(unique_entities)}")
    print(f"    - Connected Components: {semantic_graph_data['num_components']}")
    print(f"    - Leiden Communities:   {len(set(partition.membership))}")
    print(f"    - Graph Saved To:       {out_file}")


if __name__ == "__main__":
    main()