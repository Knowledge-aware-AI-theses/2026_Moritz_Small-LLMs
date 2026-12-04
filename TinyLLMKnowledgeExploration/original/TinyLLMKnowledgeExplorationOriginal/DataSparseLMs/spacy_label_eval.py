import os
import json
import numpy as np
import pandas as pd
from scipy import stats

OUTPUT_DIR = "./entity_extraction_output"

CLOZE_EVAL_PATH = os.path.join(OUTPUT_DIR, "cloze_evaluation_pll_entities.parquet")
SENTENCE_ENTITIES_PATH = os.path.join(OUTPUT_DIR, "sentence_entities.parquet")

def calculate_f1(precision, recall):
    """Calculates vectorized F1 score safely avoiding division by zero."""
    denom = precision + recall
    return np.where(denom > 0, 2 * (precision * recall) / denom, 0.0)

def main():
    print(f"[+] Loading Evaluation Results from {CLOZE_EVAL_PATH}...")
    df_eval = pd.read_parquet(CLOZE_EVAL_PATH)
    
    print(f"[+] Loading Sentence Entities from {SENTENCE_ENTITIES_PATH}...")
    df_sentences = pd.read_parquet(SENTENCE_ENTITIES_PATH)

    # Explode entity details to extract target entity -> spaCy label mapping
    exploded_entities = df_sentences.explode("entity_details").dropna(subset=["entity_details"])
    
    # Extract string entity and spaCy label
    entity_df = pd.json_normalize(exploded_entities["entity_details"])
    entity_df = entity_df.drop_duplicates(subset=["entity"])
    
    entity_label_map = dict(zip(entity_df["entity"], entity_df["label"]))

    # Clean eval targets and map spaCy labels
    df_eval["clean_target"] = df_eval["target_text"].astype(str).str.strip().str.lower()
    df_eval["spacy_label"] = df_eval["clean_target"].map(entity_label_map).fillna("UNKNOWN")

    metrics = [
        "mrr", "mean_rank", "median_rank", "pll_score", "n_tokens_scored"
    ]

    # 1. Group-wise Mean, Std, and SEM Aggregation
    print("[+] Computing group-wise statistics per spaCy label...")
    
    agg_dict = {m: ["mean", "std", stats.sem] for m in metrics if m in df_eval.columns}
    agg_dict["clean_target"] = ["count"]  # Track total probe count per label
    
    label_grouped = df_eval.groupby("spacy_label").agg(agg_dict)
    
    # Flatten MultiIndex columns into string format (e.g., "precision_top_1_mean")
    label_grouped.columns = [
        "_".join(col).strip("_").replace("<lambda_0>", "sem").replace("clean_target_count", "probe_count")
        for col in label_grouped.columns.values
    ]
    
    # Sort by probe_count descending
    label_summary_df = label_grouped.reset_index().sort_values(by="probe_count", ascending=False)
    label_summary = label_summary_df.to_dict(orient="records")

    # 2. Perform One-Way ANOVA and Kruskal-Wallis across groups
    print("[+] Running ANOVA and Kruskal-Wallis variance tests across spaCy labels...")
    variance_tests = {}
    
    for metric in metrics:
        if metric not in df_eval.columns:
            continue
            
        group_data = [
            group[metric].dropna().values 
            for _, group in df_eval.groupby("spacy_label") 
            if len(group[metric].dropna()) > 0
        ]
        
        if len(group_data) > 1:
            f_stat, f_pval = stats.f_oneway(*group_data)
            h_stat, h_pval = stats.kruskal(*group_data)
        else:
            f_stat, f_pval, h_stat, h_pval = 0.0, 1.0, 0.0, 1.0

        variance_tests[metric] = {
            "anova_f_stat": float(f_stat),
            "anova_pvalue": float(f_pval),
            "kruskal_h_stat": float(h_stat),
            "kruskal_pvalue": float(h_pval)
        }

    output_payload = {
        "metadata": {
            "total_evaluated_probes": len(df_eval),
            "unique_spacy_labels": df_eval["spacy_label"].nunique()
        },
        "spacy_label_group_statistics": label_summary,
        "spacy_label_variance_tests": variance_tests
    }

    out_json = os.path.join(OUTPUT_DIR, "spacy_label_group_summary.json")
    with open(out_json, "w") as f:
        json.dump(output_payload, f, indent=2)

    print(f"[✓] spaCy entity-label group summary saved to: {out_json}")

if __name__ == "__main__":
    main()