from multiprocessing import Pool, cpu_count
import json
import os
from datasets import load_dataset
from tqdm import tqdm
from rapidfuzz import fuzz

# --- CONFIGURATION ---
# The path to your dataset
dataset_path = "../../olmo-mix-1124"
split = "train"
text_field = "text"

# File paths
input_file = "entities_subdivided.jsonl"
output_file = "entities_matches.jsonl"
checkpoint_file = "checkpoint.json"

# Matching parameters
threshold = 90
BATCH_SIZE = 1000  


def process_core(args):
    """
    Worker function to check for a partial match between a core term and text.
    
    Args:
        args (tuple): (core_term, document_text, metadata)
    
    Returns:
        dict or None: A dictionary containing match details if score >= threshold, otherwise None.
    """
    core, text, metadata = args
    # Ensure text is treated as a string, important for rapidfuzz
    text = str(text) 
    score = fuzz.partial_ratio(core, text)
    if score >= threshold:
        # Return a copy of metadata combined with match details
        return {**metadata, "core": core, "score": score}
    return None


def load_checkpoint():
    """Return the last processed index (start of the next batch) or 0."""
    if not os.path.exists(checkpoint_file):
        return 0
    try:
        with open(checkpoint_file, "r") as f:
            return json.load(f).get("last_index", 0)
    except json.JSONDecodeError:
        print(f"Warning: Could not decode checkpoint file {checkpoint_file}. Starting from index 0.")
        return 0


def save_checkpoint(idx):
    """Save the index of the last processed document (or the start of the next batch)."""
    with open(checkpoint_file, "w") as f:
        json.dump({"last_index": idx}, f)


if __name__ == "__main__":
    
    # Load entity data once
    with open(input_file, "r") as f:
        entity_data = [json.loads(line) for line in f]

    print("Loading dataset...")
    # Using the 'train' split and 'wiki' name as in the original script
    ds = load_dataset(dataset_path, split="train", name="wiki")
    dataset_len = len(ds)
    print("Loading complete. Total samples:", dataset_len)

    start_idx = load_checkpoint()
    print(f"Resuming from index: {start_idx}")

    pool = Pool(cpu_count())
    print("Using ", cpu_count(), "CPU cores for processing.")
    print(f"Processing documents in batches of {BATCH_SIZE}.")

    with open(output_file, "a") as out:
        

        for batch_start in tqdm(
            range(start_idx, dataset_len, BATCH_SIZE), 
            initial=start_idx // BATCH_SIZE, 
            total=(dataset_len + BATCH_SIZE - 1) // BATCH_SIZE
        ):
            batch_end = min(batch_start + BATCH_SIZE, dataset_len)
            

            current_batch = ds[batch_start:batch_end] 
            
            jobs = []
            
            for i in range(len(current_batch[text_field])):
                text = current_batch[text_field][i]
                
                page_id = current_batch.get("id", [None])[i]
                page_doc = current_batch.get("doc", [None])[i]
                page_metadata = current_batch.get("metadata", [None])[i]
                
                for entry in entity_data:
                    meta = {
                        "topic": entry["topic"],
                        "popularity": entry["popularity"],
                        "entity": entry["entity"],
                        "doc": page_doc,
                        "id": page_id,
                        "metadata": page_metadata,
                    }
                    for core in entry["cores"]:
                        jobs.append((core, text, meta))

            results = pool.map(process_core, jobs)

            for match in results:
                if match is not None:
                    out.write(json.dumps(match) + "\n")

            next_start_idx = batch_end
            save_checkpoint(next_start_idx)
            
    pool.close()
    pool.join()
    print("Done processing all batches.")