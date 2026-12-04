import os
import pandas as pd
from tqdm import tqdm

INPUT_PARQUET = "./entity_extraction_output/sentence_entities.parquet"
OUTPUT_PARQUET = "./entity_extraction_output/cloze_probes.parquet"

# NOTE: this used to re-run spaCy NER on every sentence just to recover
# character offsets, even though extract_entities.py already ran NER once.
# extract_entities.py now stores sentence-local start_char/end_char (and the
# raw, original-cased entity text) directly in entity_details, so we just
# read those off instead of doing a second, potentially-divergent NER pass.


def build_probes_for_row(row):
    """Builds one cloze probe per detected entity in a sentence record."""
    sent_text = row["sentence_text"]
    entity_details = row["entities_detail"] if "entities_detail" in row else row["entity_details"]

    # entity_details may come through as a numpy array of dicts (parquet
    # round-trip) or a plain list; normalize to a list.
    targets = list(entity_details) if entity_details is not None else []

    # Sort by sentence-local start offset so probe_id suffixes are stable
    # and read left-to-right through the sentence.
    targets = sorted(targets, key=lambda t: t["start_char"])

    probes = []
    for idx, target in enumerate(targets):
        start_char = target["start_char"]
        end_char = target["end_char"]
        target_text = target.get("text", sent_text[start_char:end_char])

        probes.append({
            "doc_id": row["doc_id"],
            "sent_id": row["sent_id"],
            "probe_id": f"{row['doc_id']}_{row['sent_id']}_{idx}",
            "original_sentence": sent_text,
            "prefix_text": sent_text[:start_char],
            "target_text": target_text,
            "suffix_text": sent_text[end_char:],
            "target_label": target["label"],
            "category": row["category"],
            "data_source": row["data_source"]
        })
    return probes


def main():
    if not os.path.exists(INPUT_PARQUET):
        raise FileNotFoundError(f"Missing input parquet file: {INPUT_PARQUET}")

    print("[+] Loading sentence parquet...")
    df_sentences = pd.read_parquet(INPUT_PARQUET)
    total_sentences = len(df_sentences)
    print(f"[✓] Loaded {total_sentences:,} sentences.")

    if "entity_details" not in df_sentences.columns:
        raise KeyError(
            "sentence_entities.parquet is missing 'entity_details' "
            "(start_char/end_char per entity). Re-run the updated "
            "extract_entities.py to regenerate it."
        )

    print("[+] Building cloze probes directly from stored entity spans "
          "(no second NER pass required)...")

    all_probes = []
    skipped_rows = 0
    for row in tqdm(df_sentences.to_dict("records"), desc="[+] Building Probes"):
        try:
            all_probes.extend(build_probes_for_row(row))
        except (KeyError, TypeError):
            skipped_rows += 1
            continue

    if skipped_rows:
        print(f"[!] Skipped {skipped_rows} sentence rows with malformed/missing entity spans.")

    print("[+] Formatting results into DataFrame...")
    df_probes = pd.DataFrame(all_probes)

    print("[+] Saving generated probes to disk...")
    os.makedirs(os.path.dirname(OUTPUT_PARQUET), exist_ok=True)
    df_probes.to_parquet(OUTPUT_PARQUET, index=False)

    print(f"[✓] Execution finished successfully.")
    print(f"    - Processed Sentences: {total_sentences:,}")
    print(f"    - Generated Probes:    {len(df_probes):,}")
    print(f"    - Output Parquet Path: {OUTPUT_PARQUET}")


if __name__ == "__main__":
    main()