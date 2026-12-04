"""
Phase 1.1: Multi-core CPU NER & Sentencization over BabyLM corpus using spaCy (Windows Compatible).
Outputs:
  - sentence_entities.parquet: Sentence-level granularity with metadata.
  - doc_contexts.json: Document-level granularity with metadata.
"""

import os
import json
import multiprocessing as mp
import pandas as pd
import torch
import spacy
from tqdm import tqdm
from datasets import load_dataset

# Configuration
DATASET_NAME = "BabyLM-community/babylm-eng"
SPACY_MODEL = "en_core_web_lg"
OUTPUT_DIR = "./entity_extraction_output"

# Safe worker count: set to available cores (or cap at 8-12 to avoid RAM exhaustion)
NUM_WORKERS = 8
MAX_CHUNK_CHARS = 30_000

# Global variable for worker process
global_nlp = None

def init_worker(model_name):
    """Loads spaCy once inside each process worker memory space."""
    global global_nlp
    global_nlp = spacy.load(model_name, disable=["lemmatizer", "textcat"])
    if "sentencizer" not in global_nlp.pipe_names and "senter" not in global_nlp.pipe_names:
        global_nlp.add_pipe("sentencizer", first=True)

def process_text_chunk(task_tuple):
    """Worker task function processing a single string chunk."""
    orig_doc_idx, chunk_text = task_tuple
    doc = global_nlp(chunk_text)
    
    extracted_sents = []
    for sent in doc.sents:
        sent_text_raw = sent.text
        sent_text = sent_text_raw.strip()
        if not sent_text:
            continue

        # sent.text.strip() can drop leading whitespace that ent.start_char (a
        # doc-level offset) doesn't account for, so we correct for that shift
        # to get offsets that are valid indices into `sent_text` itself.
        lstrip_shift = len(sent_text_raw) - len(sent_text_raw.lstrip())

        sent_entities = []
        for ent in sent.ents:
            canonical_form = ent.text.strip().lower()
            if len(canonical_form) <= 1:
                continue

            local_start = (ent.start_char - sent.start_char) - lstrip_shift
            local_end = (ent.end_char - sent.start_char) - lstrip_shift
            if local_start < 0 or local_end > len(sent_text) or local_start >= local_end:
                # Defensive skip: shouldn't happen since ent is confined to
                # sent, but avoids ever emitting an out-of-bounds span.
                continue

            sent_entities.append({
                "entity": canonical_form,
                "text": ent.text,          # original casing/spacing, for cloze target_text
                "label": ent.label_,
                "start_char": local_start,  # offsets into sent_text (post-strip)
                "end_char": local_end
            })
            
        extracted_sents.append({
            "sent_text": sent_text,
            "entities": sent_entities
        })
        
    return orig_doc_idx, extracted_sents

def chunk_text_by_length(text, max_chars=MAX_CHUNK_CHARS):
    """Splits oversized documents into smaller sub-chunks at word/line boundaries."""
    if len(text) <= max_chars:
        return [text]
    
    chunks = []
    start = 0
    text_len = len(text)
    
    while start < text_len:
        end = min(start + max_chars, text_len)
        if end < text_len:
            space_pos = text.rfind('\n', start, end)
            if space_pos == -1 or space_pos < start + (max_chars // 2):
                space_pos = text.rfind(' ', start, end)
            if space_pos != -1 and space_pos > start:
                end = space_pos
        
        chunk = text[start:end].strip()
        if chunk:
            chunks.append(chunk)
        start = end
        
    return chunks

def main():
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    
    print(f"[+] Loading dataset: {DATASET_NAME}")
    dataset = load_dataset(DATASET_NAME, split="train")
    records = list(dataset)

    # Flatten chunks while preserving parent document indexing
    chunked_tasks = []
    for orig_doc_idx, item in enumerate(records):
        doc_chunks = chunk_text_by_length(item["text"])
        for chunk in doc_chunks:
            chunked_tasks.append((orig_doc_idx, chunk))

    print(f"[+] Initializing Pool with {NUM_WORKERS} workers (loading '{SPACY_MODEL}' per worker)...")

    sentence_records = []
    doc_entities_map = {idx: set() for idx in range(len(records))}
    doc_sent_counters = {}

    # Standard multiprocessing Pool with isolated per-worker model initialisation
    with mp.Pool(processes=NUM_WORKERS, initializer=init_worker, initargs=(SPACY_MODEL,)) as pool:
        # imap_unordered reduces RAM footprint and streams results as workers finish
        results = tqdm(
            pool.imap_unordered(process_text_chunk, chunked_tasks, chunksize=14),
            total=len(chunked_tasks),
            desc="[+] Extracting Entities"
        )
        
        for orig_doc_idx, sents_data in results:
            raw_item = records[orig_doc_idx]
            doc_id = raw_item.get("doc-id", orig_doc_idx)
            category = raw_item.get("category", "unknown")
            data_source = raw_item.get("data-source", "unknown")

            if orig_doc_idx not in doc_sent_counters:
                doc_sent_counters[orig_doc_idx] = 0

            for sent_info in sents_data:
                entities = sent_info["entities"]
                for e in entities:
                    doc_entities_map[orig_doc_idx].add(e["entity"])

                sentence_records.append({
                    "doc_id": doc_id,
                    "sent_id": doc_sent_counters[orig_doc_idx],
                    "sentence_text": sent_info["sent_text"],
                    "category": category,
                    "data_source": data_source,
                    "entities": [e["entity"] for e in entities],
                    "entity_details": entities
                })
                doc_sent_counters[orig_doc_idx] += 1

    # Format document-level context array
    doc_contexts = []
    for orig_doc_idx, raw_item in enumerate(records):
        doc_id = raw_item.get("doc-id", orig_doc_idx)
        category = raw_item.get("category", "unknown")
        data_source = raw_item.get("data-source", "unknown")
        
        doc_contexts.append({
            "doc_id": doc_id,
            "text": raw_item["text"],
            "category": category,
            "data_source": data_source,
            "age_estimate": raw_item.get("age-estimate", None),
            "num_tokens": raw_item.get("num-tokens", None),
            "unique_entities": list(doc_entities_map[orig_doc_idx])
        })

    print("[+] Saving extracted deliverables...")
    
    df_sentences = pd.DataFrame(sentence_records)
    sentence_parquet_path = os.path.join(OUTPUT_DIR, "sentence_entities.parquet")
    df_sentences.to_parquet(sentence_parquet_path, index=False)
    
    doc_json_path = os.path.join(OUTPUT_DIR, "doc_contexts.json")
    with open(doc_json_path, "w") as f:
        json.dump(doc_contexts, f, indent=2)

    print(f"[✓] Execution Completed.")
    print(f"    - Processed Documents: {len(doc_contexts)}")
    print(f"    - Extracted Sentences: {len(df_sentences)}")
    print(f"    - Parquet Output: {sentence_parquet_path}")
    print(f"    - JSON Output: {doc_json_path}")

if __name__ == "__main__":
    mp.freeze_support()
    main()