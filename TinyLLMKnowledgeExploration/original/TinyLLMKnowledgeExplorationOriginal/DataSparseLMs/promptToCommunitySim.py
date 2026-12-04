import os
import re
import json
import torch
import numpy as np
import pandas as pd
from scipy import stats
from tqdm import tqdm

OUTPUT_DIR = "./entity_extraction_output"

CLOZE_EVAL_PATH = os.path.join(OUTPUT_DIR, "cloze_evaluation_pll_entities.parquet")
DOC_CONTEXTS_PATH = os.path.join(OUTPUT_DIR, "doc_contexts.json")

CONFIGS = {
    "semantic_bge": {
        "graph": os.path.join(OUTPUT_DIR, "semantic_knn_graph.json"),
        "embeddings": os.path.join(OUTPUT_DIR, "doc_embeddings.npy")
    },
    "semantic_babylm": {
        "graph": os.path.join(OUTPUT_DIR, "semantic_knn_graph_babylm_bert_mean.json"),
        "embeddings": os.path.join(OUTPUT_DIR, "doc_embeddings_babylm_bert_mean.npy")
    }
}

def clean_entity(text: str) -> str:
    if not isinstance(text, str):
        return ""
    return re.sub(r'[^a-z0-9]', '', text.lower())


def process_cosine_matching():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[+] Running on compute device: {device}")

    if not os.path.exists(CLOZE_EVAL_PATH) or not os.path.exists(DOC_CONTEXTS_PATH):
        raise FileNotFoundError("Missing cloze evaluation parquet or doc_contexts.json file.")

    df_eval = pd.read_parquet(CLOZE_EVAL_PATH)

    with open(DOC_CONTEXTS_PATH, "r") as f:
        doc_contexts = json.load(f)

    print("[+] Building inverted entity-to-document index...")
    entity_to_doc_idx = {}
    for doc_idx, doc in enumerate(tqdm(doc_contexts, desc="Indexing Documents")):
        for e in doc.get("unique_entities", []):
            cleaned = clean_entity(e)
            if cleaned:
                entity_to_doc_idx.setdefault(cleaned, set()).add(doc_idx)

    # Resolution priority: doc_id -> doc_idx -> probe_id regex.
    # doc_id -> doc_contexts index is the only *correct* mapping (doc_id is
    # the actual join key extract_entities.py used to build doc_contexts).
    # doc_idx (if some other stage already wrote a resolved index) is trusted
    # as-is. The probe_id regex is a last-resort fallback only -- probe_id is
    # f"{doc_id}_{sent_id}_{idx}" and doc_id itself is frequently a
    # source-tagged string containing digits of its own, so the first digit
    # group the regex finds is NOT reliably the doc_contexts position.
    if "doc_id" in df_eval.columns:
        print("[+] Resolving doc_idx via doc_id -> doc_contexts mapping (reliable path).")
        doc_id_to_idx = {doc["doc_id"]: idx for idx, doc in enumerate(doc_contexts)}
        df_eval["doc_idx"] = df_eval["doc_id"].map(doc_id_to_idx)
    elif "doc_idx" in df_eval.columns:
        print("[+] Using pre-existing doc_idx column as-is.")
        df_eval["doc_idx"] = df_eval["doc_idx"].astype(int)
    elif "probe_id" in df_eval.columns:
        print("[!] No doc_id column found -- falling back to parsing doc index out of "
              "probe_id via regex. This is NOT guaranteed correct if doc_id contains "
              "digits of its own; re-run eval_cloze_prompts_bert.py to regenerate a "
              "parquet with a doc_id column instead.")
        df_eval["doc_idx"] = (df_eval["probe_id"].astype(str).str.extract(r'(?:doc[_-])?(\d+)', expand=False))
        df_eval["doc_idx"] = pd.to_numeric(df_eval["doc_idx"], errors="coerce")
    else:
        raise KeyError(f"Could not find document reference column. Available: {list(df_eval.columns)}")

    df_valid_eval = df_eval.dropna(subset=["doc_idx"]).copy()
    df_valid_eval["doc_idx"] = df_valid_eval["doc_idx"].astype(int)

    for config_name, paths in CONFIGS.items():
        graph_path = paths["graph"]
        embed_path = paths["embeddings"]

        if not os.path.exists(graph_path) or not os.path.exists(embed_path):
            print(f"[!] Skipping {config_name}: Missing graph or embedding file.")
            continue

        print(f"\n[+] Processing GPU Cosine Matching for: {config_name}")
        
        with open(graph_path, "r") as f:
            graph_data = json.load(f)
            
        doc_embeds_cpu = np.load(embed_path)
        num_embeddings = doc_embeds_cpu.shape[0]
        print(f"[+] Loaded {num_embeddings} document embeddings.")

        df_config_eval = df_valid_eval[(df_valid_eval["doc_idx"] >= 0) & (df_valid_eval["doc_idx"] < num_embeddings)].copy()
        
        dropped_probes = len(df_valid_eval) - len(df_config_eval)
        if dropped_probes > 0:
            print(f"[!] Dropped {dropped_probes} probes with doc_idx out of bounds [0, {num_embeddings - 1}].")

        doc_embeddings = torch.tensor(doc_embeds_cpu, dtype=torch.float32, device=device)
        doc_embeddings = torch.nn.functional.normalize(doc_embeddings, p=2, dim=1)
        
        raw_communities = graph_data.get("communities", {})
        
        comm_to_doc_indices = {}
        for raw_node, comm_id in raw_communities.items():
            cleaned_node = clean_entity(raw_node)
            if cleaned_node in entity_to_doc_idx:
                valid_indices = {idx for idx in entity_to_doc_idx[cleaned_node] if 0 <= idx < num_embeddings}
                if valid_indices:
                    comm_to_doc_indices.setdefault(comm_id, set()).update(valid_indices)

        unique_comm_ids = sorted(list(comm_to_doc_indices.keys()))
        comm_centroids = []
        valid_comm_ids = []

        for comm_id in tqdm(unique_comm_ids, desc=f"Computing Centroids ({config_name})"):
            indices = list(comm_to_doc_indices[comm_id])
            if indices:
                idx_tensor = torch.tensor(indices, dtype=torch.long, device=device)
                centroid = torch.mean(doc_embeddings[idx_tensor], dim=0)
                centroid = torch.nn.functional.normalize(centroid, p=2, dim=0)
                comm_centroids.append(centroid)
                valid_comm_ids.append(comm_id)

        n_dropped_communities = len(unique_comm_ids) - len(valid_comm_ids)
        if n_dropped_communities > 0:
            print(f"[!] {n_dropped_communities}/{len(unique_comm_ids)} communities had no "
                  f"member entity resolvable to a document embedding and were dropped "
                  f"before centroid matching (no rows to build a centroid from).")

        if not comm_centroids:
            print(f"[!] No valid communities constructed for {config_name}. Skipping.")
            continue

        comm_centroids_gpu = torch.stack(comm_centroids, dim=1)
        
        probe_doc_indices = torch.tensor(df_config_eval["doc_idx"].values, dtype=torch.long, device=device)
        batch_size = 10000
        
        max_sim_indices_list = []
        max_sim_values_list = []

        with torch.no_grad():
            for i in tqdm(range(0, len(probe_doc_indices), batch_size), desc=f"Matching Batches ({config_name})"):
                batch_indices = probe_doc_indices[i : i + batch_size]
                batch_embeds = doc_embeddings[batch_indices]
                
                sim_matrix_batch = torch.mm(batch_embeds, comm_centroids_gpu)
                max_vals, max_idxs = torch.max(sim_matrix_batch, dim=1)
                
                max_sim_values_list.append(max_vals.cpu())
                max_sim_indices_list.append(max_idxs.cpu())

        max_sim_values = torch.cat(max_sim_values_list).numpy()
        max_sim_indices = torch.cat(max_sim_indices_list).numpy()

        df_matched = df_config_eval.copy()
        df_matched["matched_comm_id"] = [valid_comm_ids[idx] for idx in max_sim_indices]
        df_matched["cosine_similarity"] = max_sim_values

        correlations = {}

        metrics = [
            "mrr", "mean_rank", "median_rank", "pll_score", "n_tokens_scored"
        ]
        
        for metric in metrics:
            if metric not in df_matched.columns:
                continue
            x = df_matched["cosine_similarity"]
            y = df_matched[metric]
            
            p_corr, p_val = stats.pearsonr(x, y)
            s_corr, s_val = stats.spearmanr(x, y)
            
            correlations[metric] = {
                "pearson_r": float(p_corr),
                "pearson_pvalue": float(p_val),
                "spearman_r": float(s_corr),
                "spearman_pvalue": float(s_val)
            }

        comm_group_stats = []
        grouped = df_matched.groupby("matched_comm_id")

        for comm_id, group in grouped:
            # Dynamically aggregate all available precision/recall/f1 metrics
            comm_stat = {
                "community_index": int(comm_id),
                "matched_probe_count": int(len(group)),
                "avg_cosine_similarity": float(group["cosine_similarity"].mean()),
                "representatives": group["target_text"].value_counts().head(5).index.tolist() if "target_text" in group.columns else []
            }

            comm_group_stats.append(comm_stat)

        comm_group_stats = sorted(comm_group_stats, key=lambda x: x["avg_cosine_similarity"], reverse=True)

        output_data = {
            "metadata": {
                "total_probes_evaluated": len(df_matched),
                "total_communities_matched": len(comm_group_stats)
            },
            "correlations_metric_vs_cosine_sim": correlations,
            "best_matching_communities": comm_group_stats
        }

        out_file = os.path.join(OUTPUT_DIR, f"cosine_matched_community_correlations_{config_name}.json")
        with open(out_file, "w") as f:
            json.dump(output_data, f, indent=2)
            
        print(f"[✓] Saved Cosine Similarity Correlation JSON to: {out_file}")

if __name__ == "__main__":
    process_cosine_matching()