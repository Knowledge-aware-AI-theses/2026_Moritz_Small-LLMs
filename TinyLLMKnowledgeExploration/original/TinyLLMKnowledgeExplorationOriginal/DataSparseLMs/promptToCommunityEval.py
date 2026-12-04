import os
import re
import json
import pandas as pd
import numpy as np
from scipy import stats

OUTPUT_DIR = "./entity_extraction_output"

# 1. Paths configuration
CLOZE_EVAL_PATH = os.path.join(OUTPUT_DIR, "cloze_evaluation_pll_entities.parquet")
COMMUNITY_FILES = {
    "semantic_bge": os.path.join(OUTPUT_DIR, "semantic_knn_graph.json"),
    "semantic_babylm": os.path.join(OUTPUT_DIR, "semantic_knn_graph_babylm_bert_mean.json"),
    "syntactic_colloc": os.path.join(OUTPUT_DIR, "collocation_graph.json")
}

def clean_entity(text: str) -> str:
    """Lowercase and strip non-alphanumeric characters."""
    if not isinstance(text, str):
        return ""
    text = text.lower()
    return re.sub(r'[^a-z0-9]', '', text)

def load_community_file(file_path: str):
    """Loads a graph JSON file and extracts community sizes and node mappings."""
    if not os.path.exists(file_path):
        print(f"[!] Warning: File {file_path} not found. Skipping.")
        return None, None
    
    with open(file_path, "r") as f:
        data = json.load(f)
        
    raw_communities = data.get("communities", {})
    
    # Map cleaned entities to community IDs
    cleaned_comm_map = {}
    comm_sizes = {}
    
    for raw_node, comm_id in raw_communities.items():
        c_node = clean_entity(raw_node)
        if c_node:
            cleaned_comm_map[c_node] = comm_id
            comm_sizes[comm_id] = comm_sizes.get(comm_id, 0) + 1
            
    return cleaned_comm_map, comm_sizes

def calculate_f1(precision, recall):
    """Calculates vectorised F1 score safely avoiding division by zero."""
    denom = precision + recall
    return np.where(denom > 0, 2 * (precision * recall) / denom, 0.0)

def calculate_correlations(df_comm_stats):
    """Calculates Pearson and Spearman correlations between accuracy and community metrics."""
    metrics = [
        "mrr", "mean_rank", "median_rank", "pll_score", "n_tokens_scored"
    ]
    # Added community_size as a correlation target
    targets = ["community_size", "match_count", "normalized_matches"]
    
    correlations = {}
    for metric in metrics:
        if metric not in df_comm_stats.columns:
            continue
        correlations[metric] = {}
        for target in targets:
            x = df_comm_stats[target]
            y = df_comm_stats[metric]
            
            p_corr, p_val = stats.pearsonr(x, y) if len(x) > 1 else (0.0, 1.0)
            s_corr, s_val = stats.spearmanr(x, y) if len(x) > 1 else (0.0, 1.0)
            
            correlations[metric][target] = {
                "pearson_r": float(p_corr),
                "pearson_pvalue": float(p_val),
                "spearman_r": float(s_corr),
                "spearman_pvalue": float(s_val)
            }
    return correlations

def process_mapping():
    print(f"[+] Loading Cloze Evaluation Results from {CLOZE_EVAL_PATH}...")
    df_eval = pd.read_parquet(CLOZE_EVAL_PATH)

    # Compute F1 scores per probe row before aggregation
    for k in [1, 5, 10]:
        prec_col = f"precision_top_{k}"
        rec_col = f"recall_top_{k}"
        if prec_col in df_eval.columns and rec_col in df_eval.columns:
            df_eval[f"f1_top_{k}"] = calculate_f1(df_eval[prec_col], df_eval[rec_col])
    
    # Clean probe target entities
    df_eval["clean_target"] = df_eval["target_text"].apply(clean_entity)
    
    all_outputs = {}
    
    for comm_name, file_path in COMMUNITY_FILES.items():
        print(f"\n[+] Processing Community File: {comm_name} ({file_path})")
        comm_map, comm_sizes = load_community_file(file_path)
        
        if comm_map is None:
            continue
            
        # Match entities
        df_matched = df_eval.copy()
        df_matched["community_id"] = df_matched["clean_target"].map(comm_map)
        
        # Filter for matched entities
        matched_df = df_matched.dropna(subset=["community_id"]).copy()
        matched_df["community_id"] = matched_df["community_id"].astype(int)
        unmatched_df = df_matched[df_matched["community_id"].isna()].copy()
        
        total_probes = len(df_eval)
        total_matched = len(matched_df)
        total_unmatched = len(unmatched_df)
        print(f"    - Total Probes: {total_probes}")
        print(f"    - Matched Probes: {total_matched} ({total_matched/total_probes*100:.2f}%)")
        print(f"    - Unmatched Probes: {total_unmatched} ({total_unmatched/total_probes*100:.2f}%)")

        # Bias check: do unmatched (graph-excluded) entities skew rarer than
        # matched ones? Graphs are built from co-occurrence/kNN structure, so
        # low-frequency entities are disproportionately likely to fall below
        # whatever connectivity threshold got them into the graph at all --
        # if so, any community-vs-score correlation below is implicitly only
        # measured over the more frequent end of the entity distribution.
        bias_check = {"matched_mean_target_frequency": None, "unmatched_mean_target_frequency": None,
                      "mannwhitney_pvalue": None, "note": None}
        target_freq = df_eval["target_text"].value_counts()  # probe-count-in-corpus as a frequency proxy
        if total_unmatched > 0 and total_matched > 0:
            matched_freq = matched_df["target_text"].map(target_freq).values
            unmatched_freq = unmatched_df["target_text"].map(target_freq).values
            mean_matched = float(np.mean(matched_freq))
            mean_unmatched = float(np.mean(unmatched_freq))
            _, mw_pval = stats.mannwhitneyu(matched_freq, unmatched_freq, alternative="two-sided")
            bias_check.update({
                "matched_mean_target_frequency": mean_matched,
                "unmatched_mean_target_frequency": mean_unmatched,
                "mannwhitney_pvalue": float(mw_pval)
            })
            direction = "rarer" if mean_unmatched < mean_matched else "more frequent"
            print(f"    - Mean target frequency: matched={mean_matched:.2f}, "
                  f"unmatched={mean_unmatched:.2f} (unmatched entities are {direction}; "
                  f"Mann-Whitney p={mw_pval:.4g})")
        else:
            bias_check["note"] = "Not enough matched/unmatched probes to run the comparison."
        
        # Compute per-community aggregates
        comm_groups = matched_df.groupby("community_id")
        
        comm_stats = []
        for comm_id, group in comm_groups:
            size = comm_sizes.get(comm_id, 0)
            match_count = len(group)
            normalized_matches = match_count / size if size > 0 else 0.0
            
            # Extract top 5 representative entities based on evaluation match frequency
            representatives = group["target_text"].value_counts().head(5).index.tolist()
            
            stats_dict = {
                "community_index": int(comm_id),
                "community_size": int(size),
                "match_count": int(match_count),
                "normalized_matches": float(normalized_matches),
                "representatives": representatives,
                "avg_logprob_per_token": float(group["avg_logprob_per_token"].mean()),
                "mrr": float(group["mrr"].mean()),
                "mean_rank": float(group["mean_rank"].mean()),
                "median_rank": float(group["median_rank"].mean()),
                "pll_score_mean": float(group["pll_score"].mean()) if "pll_score" in group else 0.0
            }
            comm_stats.append(stats_dict)
            
        df_comm_stats = pd.DataFrame(comm_stats)
        
        # Compute correlations
        correlations = calculate_correlations(df_comm_stats)
        
        # Sort ranking by match_count descending
        df_comm_stats_sorted = df_comm_stats.sort_values(by="match_count", ascending=False)
        rankings = df_comm_stats_sorted.to_dict(orient="records")
        
        all_outputs[comm_name] = {
            "metadata": {
                "total_probes": total_probes,
                "matched_probes": total_matched,
                "unmatched_probes": total_unmatched,
                "total_communities": len(comm_sizes),
                "matched_communities": len(df_comm_stats),
                "unmatched_entity_frequency_bias_check": bias_check
            },
            "correlations": correlations,
            "community_rankings": rankings
        }
        
        # Save per-community JSON output
        out_json = os.path.join(OUTPUT_DIR, f"cloze_community_correlations_{comm_name}.json")
        with open(out_json, "w") as f:
            json.dump(all_outputs[comm_name], f, indent=2)
        print(f"[✓] Output saved to: {out_json}")

if __name__ == "__main__":
    process_mapping()