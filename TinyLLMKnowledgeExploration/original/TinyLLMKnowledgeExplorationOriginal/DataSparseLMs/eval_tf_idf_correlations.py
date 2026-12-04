import os
import json
import joblib
import numpy as np
import pandas as pd
from scipy import stats

OUTPUT_DIR = "./entity_extraction_output"
CLOZE_EVAL_PATH = os.path.join(OUTPUT_DIR, "cloze_evaluation_pll_entities.parquet")
PROBES_PATH = os.path.join(OUTPUT_DIR, "cloze_probes.parquet")

TFIDF_MODEL_PATH = os.path.join(OUTPUT_DIR, "tfidf_vectorizer.joblib")
COUNT_MODEL_PATH = os.path.join(OUTPUT_DIR, "count_vectorizer.joblib")

def calculate_f1(precision, recall):
    denom = precision + recall
    return np.where(denom > 0, 2 * (precision * recall) / denom, 0.0)

def extract_vector_metrics_batch(count_vec, tfidf_vec, sentences, target_texts, batch_size=50_000):
    """Computes target term metrics (TF, IDF, TF-IDF) and sentence sum metrics."""
    tf_vocab = count_vec.vocabulary_
    tfidf_vocab = tfidf_vec.vocabulary_
    idf_weights = tfidf_vec.idf_

    target_tf = []
    target_idf = []
    target_tfidf = []
    
    sentence_tf_sum = []
    sentence_idf_sum = []
    sentence_tfidf_sum = []

    print(f"[+] Processing vector weights in batches of {batch_size:,}...")
    for start_idx in range(0, len(sentences), batch_size):
        end_idx = min(start_idx + batch_size, len(sentences))
        batch_sents = sentences[start_idx:end_idx]
        batch_targets = target_texts[start_idx:end_idx]

        tf_matrix = count_vec.transform(batch_sents)
        tfidf_matrix = tfidf_vec.transform(batch_sents)

        for row_i, target in enumerate(batch_targets):
            tf_row = tf_matrix[row_i]
            tfidf_row = tfidf_matrix[row_i]

            # 1. Target Token Metrics
            tokens = target.lower().split()
            t_tfs, t_idfs, t_tfidfs = [], [], []

            for t in tokens:
                if t in tf_vocab:
                    t_idx = tf_vocab[t]
                    t_tfs.append(tf_row[0, t_idx])
                if t in tfidf_vocab:
                    tfidf_idx = tfidf_vocab[t]
                    t_idfs.append(idf_weights[tfidf_idx])
                    t_tfidfs.append(tfidf_row[0, tfidf_idx])

            target_tf.append(float(np.mean(t_tfs)) if t_tfs else 0.0)
            target_idf.append(float(np.mean(t_idfs)) if t_idfs else 0.0)
            target_tfidf.append(float(np.mean(t_tfidfs)) if t_tfidfs else 0.0)

            # 2. Sentence-level Sum Metrics
            sentence_tf_sum.append(float(tf_row.sum()))
            sentence_tfidf_sum.append(float(tfidf_row.sum()))
            
            # Sentence IDF sum: sum of IDFs for non-zero tokens present in sentence
            nonzero_indices = tfidf_row.indices
            sentence_idf_sum.append(float(np.sum(idf_weights[nonzero_indices])) if len(nonzero_indices) > 0 else 0.0)

    return {
        "target_tf": target_tf,
        "target_idf": target_idf,
        "target_tfidf": target_tfidf,
        "sentence_tf_sum": sentence_tf_sum,
        "sentence_idf_sum": sentence_idf_sum,
        "sentence_tfidf_sum": sentence_tfidf_sum
    }

def main():
    if not os.path.exists(COUNT_MODEL_PATH) or not os.path.exists(TFIDF_MODEL_PATH):
        raise FileNotFoundError("Missing TF/TF-IDF models! Run build_tfidf_index.py first.")

    print(f"[+] Loading Cloze Evaluation Results from {CLOZE_EVAL_PATH}...")
    df_eval = pd.read_parquet(CLOZE_EVAL_PATH)
    df_probes = pd.read_parquet(PROBES_PATH)

    probe_map = df_probes[["probe_id", "original_sentence"]].drop_duplicates("probe_id")
    df_merged = df_eval.merge(probe_map, on="probe_id", how="inner")

    sentences = df_merged["original_sentence"].tolist()
    target_texts = df_merged["target_text"].tolist()

    print("[+] Loading pre-built TF and TF-IDF Index models...")
    count_vec = joblib.load(COUNT_MODEL_PATH)
    tfidf_vec = joblib.load(TFIDF_MODEL_PATH)

    print("[+] Extracting target and sentence-level TF, IDF, and TF-IDF metrics...")
    vector_metrics = extract_vector_metrics_batch(count_vec, tfidf_vec, sentences, target_texts)
    
    for key, val in vector_metrics.items():
        df_merged[key] = val

    # Compute F1 metrics across top-1, top-5, top-10
    for k in [1, 5, 10]:
        if f"precision_top_{k}" in df_merged.columns and f"recall_top_{k}" in df_merged.columns:
            df_merged[f"f1_top_{k}"] = calculate_f1(
                df_merged[f"precision_top_{k}"], 
                df_merged[f"recall_top_{k}"]
            )

    # Statistical Correlations
    metrics = [
        "mrr", "mean_rank", "median_rank", "pll_score", "n_tokens_scored"
    ]
    
    targets = [
        "target_tf", "target_idf", "target_tfidf",
        "sentence_tf_sum", "sentence_idf_sum", "sentence_tfidf_sum"
    ]
    
    correlations = {}

    for metric in metrics:
        if metric not in df_merged.columns:
            continue
        correlations[metric] = {}
        for target in targets:
            x = df_merged[target]
            y = df_merged[metric]

            p_corr, p_val = stats.pearsonr(x, y) if len(x) > 1 else (0.0, 1.0)
            s_corr, s_val = stats.spearmanr(x, y) if len(x) > 1 else (0.0, 1.0)

            correlations[metric][target] = {
                "pearson_r": float(p_corr),
                "pearson_pvalue": float(p_val),
                "spearman_r": float(s_corr),
                "spearman_pvalue": float(s_val)
            }

    out_json = os.path.join(OUTPUT_DIR, "tfidf_match_correlations.json")
    with open(out_json, "w") as f:
        json.dump(correlations, f, indent=2)

    print(f"[✓] Extended Evaluation Correlations saved to: {out_json}")

if __name__ == "__main__":
    main()