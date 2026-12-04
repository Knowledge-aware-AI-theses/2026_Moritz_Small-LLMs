import os
import json
import numpy as np
import pandas as pd

OUTPUT_DIR = "./entity_extraction_output"
CLOZE_EVAL_PATH = os.path.join(OUTPUT_DIR, "cloze_evaluation_pll_entities.parquet")
SENTENCE_ENTITIES_PATH = os.path.join(OUTPUT_DIR, "sentence_entities.parquet")

PERCENTILE_THRESHOLD = 0.99  # Top 1% performing probes
MAX_DOC_SENTENCE_SPAN = 500  # Cap search space per document to manage memory
QUALITATIVE_SAMPLE_SIZE = 100  # Number of representative sentence pairs to export


def compute_sentence_proximity_metrics():
    print("[+] Loading Cloze Evaluation and Pre-extracted Sentence Entities...")
    df_eval = pd.read_parquet(CLOZE_EVAL_PATH)
    df_sents = pd.read_parquet(SENTENCE_ENTITIES_PATH)

    # 1. Identify high-scoring probes
    score_priority = ["precision_top_1", "f1_top_10", "recall_top_1", "pll_score"]
    score_col = next((col for col in score_priority if col in df_eval.columns), None)
    if not score_col:
        score_col = df_eval.select_dtypes(include=[np.number]).columns[0]

    print(f"[+] Filtering top {(1-PERCENTILE_THRESHOLD)*100:.1f}% evaluation probes via '{score_col}'...")
    threshold_val = df_eval[score_col].quantile(PERCENTILE_THRESHOLD)
    df_top_eval = df_eval[df_eval[score_col] >= threshold_val].copy()

    # Extract target entities from top-scoring probes
    df_top_eval["target_entity"] = df_top_eval["target_text"].astype(str).str.strip().str.lower()
    
    # Map entity to its top evaluation score for qualitative selection
    entity_to_top_score = df_top_eval.groupby("target_entity")[score_col].max().to_dict()
    top_entities = set(entity_to_top_score.keys())
    print(f"[+] Extracted {len(top_entities)} unique target entities from top probes.")

    # 2. Match sentences containing high-scoring target entities
    print("[+] Filtering sentence corpus for sentences matching top target entities...")
    df_sents_exploded = df_sents.explode("entities").copy()
    df_sents_exploded["entities"] = df_sents_exploded["entities"].astype(str).str.strip().str.lower()
    
    # Filter to matching sentences and drop duplicate matches within the same sentence
    df_top_sents = (
        df_sents_exploded[df_sents_exploded["entities"].isin(top_entities)]
        [["doc_id", "sent_id", "sentence_text", "entities", "category", "data_source"]]
        .drop_duplicates(subset=["doc_id", "sent_id"])
        .sort_values(by=["doc_id", "sent_id"])
    )

    print(f"[✓] Found {len(df_top_sents)} distinct sentences containing high-scoring target entities.")

    # 3. Calculate pairwise sentence distances and capture qualitative examples
    print("[+] Computing pairwise sentence distances and capturing pairs...")
    
    doc_counts = df_top_sents["doc_id"].value_counts()
    multi_hit_docs = doc_counts[doc_counts > 1].index
    df_multi = df_top_sents[df_top_sents["doc_id"].isin(multi_hit_docs)]

    if df_multi.empty:
        print("[!] No documents contained multiple high-scoring entity sentences.")
        return

    raw_observations = []
    qualitative_pairs = []

    for doc_id, group in df_multi.groupby("doc_id"):
        sent_ids = group["sent_id"].values
        sent_texts = group["sentence_text"].values
        entities_list = group["entities"].values
        categories = group["category"].values
        data_sources = group["data_source"].values

        if len(sent_ids) > MAX_DOC_SENTENCE_SPAN:
            sent_ids = sent_ids[:MAX_DOC_SENTENCE_SPAN]
            sent_texts = sent_texts[:MAX_DOC_SENTENCE_SPAN]
            entities_list = entities_list[:MAX_DOC_SENTENCE_SPAN]
            categories = categories[:MAX_DOC_SENTENCE_SPAN]
            data_sources = data_sources[:MAX_DOC_SENTENCE_SPAN]
            
        # Distance matrix
        diff_matrix = np.abs(sent_ids[:, None] - sent_ids[None, :]).astype(np.float64)
        np.fill_diagonal(diff_matrix, np.inf)
        
        # Closest neighbor indices
        nearest_indices = np.argmin(diff_matrix, axis=1)
        min_dists = np.min(diff_matrix, axis=1)

        for idx, (dist, n_idx) in enumerate(zip(min_dists, nearest_indices)):
            if not np.isfinite(dist):
                continue

            dist_val = int(dist)
            entity = entities_list[idx]
            top_score = entity_to_top_score.get(entity, 0.0)

            # Record raw observation for plotting
            raw_observations.append({
                "doc_id": doc_id,
                "sent_id": int(sent_ids[idx]),
                "nearest_sent_id": int(sent_ids[n_idx]),
                "distance": dist_val,
                "target_entity": entity,
                "eval_score": top_score
            })

            # Collect close-proximity pairs (distance <= 3) for qualitative study
            if dist_val <= 3:
                qualitative_pairs.append({
                    "doc_id": doc_id,
                    "distance": dist_val,
                    "target_entity": entity,
                    "eval_score": float(top_score),
                    "category": str(categories[idx]),
                    "data_source": str(data_sources[idx]),
                    "sentence_A": {
                        "sent_id": int(sent_ids[idx]),
                        "text": str(sent_texts[idx])
                    },
                    "sentence_B": {
                        "sent_id": int(sent_ids[n_idx]),
                        "text": str(sent_texts[n_idx])
                    }
                })

    df_raw = pd.DataFrame(raw_observations)

    if df_raw.empty:
        print("[!] Could not compute proximity metrics.")
        return

    # 4. Save Raw Observations for Plotting
    raw_parquet_path = os.path.join(OUTPUT_DIR, "top_scoring_sentence_proximity_raw.parquet")
    df_raw.to_parquet(raw_parquet_path, index=False)
    print(f"[✓] Saved raw distance observations for plotting to: {raw_parquet_path}")

    # 5. Save Qualitative Analysis Sample (sorted by probe eval score)
    qualitative_pairs = sorted(qualitative_pairs, key=lambda x: x["eval_score"], reverse=True)
    sample_qualitative = qualitative_pairs[:QUALITATIVE_SAMPLE_SIZE]
    
    qualitative_path = os.path.join(OUTPUT_DIR, "top_scoring_sentence_pairs_qualitative.json")
    with open(qualitative_path, "w", encoding="utf-8") as f:
        json.dump(sample_qualitative, f, indent=2, ensure_ascii=False)
    print(f"[✓] Saved top {len(sample_qualitative)} qualitative sentence pairs to: {qualitative_path}")

    # 6. Compute and Save Summary Statistics
    distances = df_raw["distance"].values
    quantiles = [0.10, 0.25, 0.50, 0.75, 0.90, 0.95, 0.99]
    quantile_vals = np.quantile(distances, quantiles)
    
    histogram_counts, bin_edges = np.histogram(
        distances, 
        bins=[1, 2, 3, 5, 10, 20, 50, 100, 500]
    )

    metrics_output = {
        "evaluation_metric_used": score_col,
        "percentile_threshold": PERCENTILE_THRESHOLD,
        "total_top_entities": len(top_entities),
        "sentences_with_top_entities": len(df_top_sents),
        "multi_hit_documents_count": len(multi_hit_docs),
        "total_pairwise_observations": len(distances),
        "proximity_statistics": {
            "min_sentence_distance": int(np.min(distances)),
            "max_sentence_distance": int(np.max(distances)),
            "mean_sentence_distance": float(np.mean(distances)),
            "median_sentence_distance": float(np.median(distances)),
            "std_sentence_distance": float(np.std(distances)),
            "quantiles": {f"p{int(q*100)}": float(val) for q, val in zip(quantiles, quantile_vals)}
        },
        "distance_histogram": {
            f"range_{int(bin_edges[i])}_to_{int(bin_edges[i+1])}_sents": int(histogram_counts[i])
            for i in range(len(histogram_counts))
        }
    }

    summary_path = os.path.join(OUTPUT_DIR, "top_scoring_sentence_proximity_metrics.json")
    with open(summary_path, "w") as f:
        json.dump(metrics_output, f, indent=2)

    print(f"[✓] Summary file updated at: {summary_path}")


if __name__ == "__main__":
    compute_sentence_proximity_metrics()