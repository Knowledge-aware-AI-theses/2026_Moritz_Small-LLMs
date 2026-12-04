import os
import json
import pandas as pd
from scipy import stats

OUTPUT_DIR = "./entity_extraction_output"
CLOZE_EVAL_PATH = os.path.join(OUTPUT_DIR, "cloze_evaluation_pll_entities.parquet")
PROBES_PATH = os.path.join(OUTPUT_DIR, "cloze_probes.parquet")

def compute_target_position_correlations():
    df_eval = pd.read_parquet(CLOZE_EVAL_PATH)

    # 1. Join sentence text to eval probes via probe_id (the only reliable
    # shared key -- df_eval is one row per aggregated entity-probe, while
    # sentence_entities.parquet is one row per corpus sentence, so the two
    # frames have no meaningful shared row order to merge on positionally).
    df_probes = pd.read_parquet(PROBES_PATH)
    probe_map = df_probes[["probe_id", "original_sentence"]].drop_duplicates("probe_id")
    df_eval = df_eval.merge(probe_map, on="probe_id", how="left")
    df_eval = df_eval.rename(columns={"original_sentence": "sentence_text"})

    # 2. Compute normalized target position (0.0 = start, 1.0 = end)
    def get_relative_position(row):
        sent = str(row.get("sentence_text", ""))
        target = str(row.get("target_text", "")).strip()
        if not sent or not target or len(sent) == 0:
            return None
        
        char_idx = sent.lower().find(target.lower())
        if char_idx == -1:
            return None
        return char_idx / float(len(sent))

    df_eval["relative_target_pos"] = df_eval.apply(get_relative_position, axis=1)
    df_valid = df_eval.dropna(subset=["relative_target_pos"]).copy()

    # 3. Compute Pearson and Spearman Correlations
    metrics = [
        "mrr", "mean_rank", "median_rank", "pll_score", "n_tokens_scored"
    ]

    position_correlations = {}
    for metric in metrics:
        if metric not in df_valid.columns:
            continue
        
        x = df_valid["relative_target_pos"]
        y = df_valid[metric]
        
        p_corr, p_val = stats.pearsonr(x, y)
        s_corr, s_val = stats.spearmanr(x, y)
        
        position_correlations[metric] = {
            "pearson_r": float(p_corr),
            "pearson_pvalue": float(p_val),
            "spearman_r": float(s_corr),
            "spearman_pvalue": float(s_val)
        }

    output_payload = {
        "metadata": {
            "total_probes_analyzed": len(df_valid),
            "mean_relative_position": float(df_valid["relative_target_pos"].mean()),
            "std_relative_position": float(df_valid["relative_target_pos"].std())
        },
        "correlations_metric_vs_relative_target_position": position_correlations
    }

    out_json = os.path.join(OUTPUT_DIR, "target_position_correlations.json")
    with open(out_json, "w") as f:
        json.dump(output_payload, f, indent=2)

    print(f"[✓] Saved target position correlations to: {out_json}")

if __name__ == "__main__":
    compute_target_position_correlations()